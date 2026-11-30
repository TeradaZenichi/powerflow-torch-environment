"""Batched fixed-point AC power flow with explicit nodal residuals."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from ..backend import ComplexLinear, tensor_pairs


@dataclass(frozen=True)
class PowerFlowResult:
    """Batch voltages and feeder injection. Complex quantities use [..., 2]."""

    voltage_pu: torch.Tensor
    source_power_kva: torch.Tensor
    residual_pu: torch.Tensor
    converged: torch.Tensor
    iterations: torch.Tensor

    @property
    def magnitude_pu(self):
        return torch.linalg.vector_norm(self.voltage_pu, dim=-1)

    @property
    def angle_deg(self):
        return torch.rad2deg(torch.atan2(self.voltage_pu[..., 1], self.voltage_pu[..., 0]))


class ZBusSolver:
    """Compile fixed matrices once and solve batches on one device.

    Input power is kW/kvar per PQ leg, positive for injection. Provide a
    preceding result's voltage_pu for a warm start. A fixed iteration schedule
    (check_every=None) avoids synchronization to check for early exit.
    """

    def __init__(self, network, connections=(), *, device="cpu", dtype=torch.float64,
                 representation="split", max_iterations=100, check_every=4,
                 voltage_tolerance=None, residual_tolerance=None, voltage_floor_pu=1e-6):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Power flow requires float32 or float64")
        if representation not in {"split", "complex"}:
            raise ValueError("representation must be split or complex")
        if max_iterations < 1 or (check_every is not None and check_every < 1):
            raise ValueError("Iteration limits must be positive")
        self.voltage_tolerance = (2e-13 if dtype == torch.float64 else 2e-7
                                  ) if voltage_tolerance is None else voltage_tolerance
        self.residual_tolerance = (1e-8 if dtype == torch.float64 else 2e-4
                                   ) if residual_tolerance is None else residual_tolerance
        if any(not math.isfinite(value) or value <= 0 for value in
               (self.voltage_tolerance, self.residual_tolerance, voltage_floor_pu)):
            raise ValueError("Tolerances and voltage floor must be finite and positive")
        self.network = network
        self.max_iterations, self.check_every = max_iterations, check_every
        self.voltage_floor_squared = voltage_floor_pu ** 2

        slack = np.asarray(network.slack_indices, dtype=np.int64)
        load = np.setdiff1d(np.arange(len(network.nodes)), slack)
        base_volts = network.base_volts
        y_pu = network.admittance * base_volts[:, None] * base_volts / (1000 * network.base_kva)
        reduced = y_pu[np.ix_(load, load)]
        if load.size and np.linalg.matrix_rank(reduced) != len(load):
            raise ValueError("Singular reduced admittance. Check islands and ground references.")
        z_pu = np.linalg.solve(reduced, np.eye(len(load)))
        source = network.slack_volts / base_volts[slack]
        no_load = -z_pu @ y_pu[np.ix_(load, slack)] @ source
        self._z = ComplexLinear(z_pu, device=device, dtype=dtype, representation=representation)
        self._y = ComplexLinear(y_pu, device=device, dtype=dtype, representation=representation)
        self._source = tensor_pairs(source, device=device, dtype=dtype)
        self._no_load = tensor_pairs(no_load, device=device, dtype=dtype)
        self.device, self.dtype = self._source.device, dtype
        self.load = torch.as_tensor(load, device=device)
        self.slack = torch.as_tensor(slack, device=device)
        self.base_volts = torch.as_tensor(base_volts.copy(), dtype=dtype, device=device)
        legs = network.connection_indices(connections)
        self.positive = torch.as_tensor(legs[:, 0].copy(), device=device)
        self.negative = torch.as_tensor(legs[:, 1].copy(), device=device)
        padded = np.append(base_volts, 0.0)
        self._negative_base = torch.as_tensor(
            padded[legs[:, 1]] / base_volts[legs[:, 0]], dtype=dtype, device=device
        )[:, None]

    def _assemble(self, load_voltage):
        batch = load_voltage.shape[0]
        voltage = load_voltage.new_zeros((batch, len(self.network.nodes) + 1, 2))
        voltage[:, self.slack] = self._source
        voltage[:, self.load] = load_voltage
        return voltage

    def _current(self, voltage, power):
        leg = self.leg_voltages(voltage)
        r, i = leg.unbind(dim=-1)
        p, q = power.unbind(dim=-1)
        squared = r.square() + i.square()
        safe = torch.isfinite(squared) & (squared >= self.voltage_floor_squared)
        valid = (safe | ((p == 0) & (q == 0))).all(dim=-1)
        r, i = torch.where(safe, r, 0), torch.where(safe, i, 0)
        denominator = torch.where(safe, squared, 1.0)
        current = torch.stack(((p * r + q * i) / denominator, (p * i - q * r) / denominator), dim=-1)
        injection = torch.zeros_like(voltage)
        injection.index_add_(1, self.positive, current)
        injection.index_add_(1, self.negative, -current * self._negative_base)
        return injection[:, :-1], valid

    def leg_voltages(self, padded_voltage):
        """Voltage across each leg on the positive node base; last node is ground."""
        return (padded_voltage[:, self.positive]
                - padded_voltage[:, self.negative] * self._negative_base)

    def solve(self, power_kva, *, initial_voltage_pu=None):
        batch_size = power_kva.shape[0] if power_kva.ndim == 3 else 0
        if batch_size == 0 or power_kva.shape[1:] != (self.positive.numel(), 2):
            raise ValueError("power_kva must have shape (nonempty_batch, connections, 2)")
        if power_kva.device != self.device or power_kva.dtype != self.dtype:
            raise ValueError("Input power must already be on the solver device and dtype")
        power = power_kva / self.network.base_kva
        if initial_voltage_pu is None:
            load_voltage = self._no_load.expand(batch_size, -1, -1)
        else:
            if (initial_voltage_pu.shape != (batch_size, len(self.network.nodes), 2)
                    or initial_voltage_pu.device != self.device or initial_voltage_pu.dtype != self.dtype):
                raise ValueError("Warm start must match the batch, network, device and dtype")
            load_voltage = initial_voltage_pu[:, self.load]

        valid = torch.isfinite(power).all(dim=(1, 2)) & torch.isfinite(load_voltage).all(dim=(1, 2))
        active = valid & bool(self.load.numel())
        iterations = torch.zeros(batch_size, dtype=torch.int32, device=self.device)
        if self.load.numel():
            for index in range(self.max_iterations):
                injection, leg_valid = self._current(self._assemble(load_voltage), power)
                updated = self._no_load + self._z(injection[:, self.load])
                valid = valid & (~active | (leg_valid & torch.isfinite(updated).all(dim=(1, 2))))
                delta = (updated - load_voltage).abs().amax(dim=(1, 2))
                iterations = iterations + active
                load_voltage = torch.where((active & valid)[:, None, None], updated, load_voltage)
                active = active & valid & (delta > self.voltage_tolerance)
                if self.check_every is not None and (index + 1) % self.check_every == 0 and not active.any():
                    break

        voltage = self._assemble(load_voltage)
        injection, leg_valid = self._current(voltage, power)
        voltage = voltage[:, :-1]
        mismatch = self._y(voltage) - injection
        residual = (torch.linalg.vector_norm(mismatch[:, self.load], dim=-1).amax(dim=-1)
                    if self.load.numel() else voltage.new_zeros(batch_size))
        valid = valid & leg_valid & torch.isfinite(residual)
        residual = torch.where(valid, residual, float("inf"))
        source_vr, source_vi = voltage[:, self.slack].unbind(dim=-1)
        source_ir, source_ii = mismatch[:, self.slack].unbind(dim=-1)
        source_power = self.network.base_kva * torch.stack((
            source_vr * source_ir + source_vi * source_ii,
            source_vi * source_ir - source_vr * source_ii,
        ), dim=-1)
        return PowerFlowResult(voltage, source_power, residual,
                               ~active & (residual <= self.residual_tolerance), iterations)
