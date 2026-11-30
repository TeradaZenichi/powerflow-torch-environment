"""Map dispatch slots to electrical legs and converge inverter droop."""
from dataclasses import dataclass

import torch

from .diagnostics import Diagnostics
from .solvers.zbus import ZBusSolver


@dataclass(frozen=True)
class ElectricalState:
    voltage_pu: torch.Tensor
    source_kva: torch.Tensor
    residual_pu: torch.Tensor
    converged: torch.Tensor


class Simulation:
    def __init__(self, case, pv, *, device, dtype, solver_options):
        self.pv = pv
        self.bess_leg_devices, self.bess_leg_phases = self._indices(
            [(index, phase - 1) for index, device in enumerate(case.bess) for phase in device.phases], device
        )
        self.ev_legs = torch.as_tensor([index for index, item in enumerate(case.evse) for _ in item.legs],
                                       dtype=torch.long, device=device)
        self.ev_fractions = torch.as_tensor([1 / len(item.legs) for item in case.evse for _ in item.legs],
                                            dtype=dtype, device=device)[:, None]
        pv_slots, scaling, delta = [], [], []
        slot = 0
        for item in case.pv:
            count = len(item.legs)
            pv_slots.extend(range(slot, slot + count) if item.per_phase else [slot] * count)
            scaling.extend([1 if item.per_phase else 1 / count] * count)
            delta.extend([leg.negative is not None for leg in item.legs])
            slot += count if item.per_phase else 1
        self.pv_slots = torch.as_tensor(pv_slots, dtype=torch.long, device=device)
        self.pv_fractions = torch.as_tensor(scaling, dtype=dtype, device=device)
        self.delta_voltage_scale = torch.as_tensor([3 ** -0.5 if value else 1 for value in delta],
                                                   dtype=dtype, device=device)
        load_and_bess = (*case.load_legs, *(leg for item in case.bess for leg in item.legs))
        pv_legs = tuple(leg for item in case.pv for leg in item.legs)
        legs = (*load_and_bess, *pv_legs, *(leg for item in case.evse for leg in item.legs))
        self.solver = ZBusSolver(case.network, legs, device=device, dtype=dtype, **solver_options)
        self.leg_scale = torch.as_tensor([3 ** -0.5 if leg.negative is not None else 1 for leg in legs],
                                         dtype=dtype, device=device)
        pv_slice = slice(len(load_and_bess), len(load_and_bess) + len(pv_legs))
        self.pv_positive = self.solver.positive[pv_slice]
        self.pv_negative = self.solver.negative[pv_slice]
        self.diagnostics = Diagnostics(case.network, device=device, dtype=dtype)

    @staticmethod
    def _indices(values, device):
        return torch.as_tensor(values, dtype=torch.long, device=device).reshape(-1, 2).unbind(dim=-1)

    def pv_voltages(self, voltage_pu, slots):
        padded = torch.nn.functional.pad(voltage_pu, (0, 0, 0, 1))
        voltage = padded[:, self.pv_positive] - padded[:, self.pv_negative]
        magnitude = voltage.norm(dim=-1) * self.delta_voltage_scale * self.pv_fractions
        return voltage.new_zeros((voltage.shape[0], slots)).index_add_(1, self.pv_slots, magnitude)

    def _electrical(self, loads, bess, pv_power, evse, initial_voltage):
        bess_power = bess[:, self.bess_leg_devices, self.bess_leg_phases]
        bess_injection = torch.stack((-bess_power[..., 0], bess_power[..., 1]), dim=-1)
        pv_injection = pv_power[:, self.pv_slots] * self.pv_fractions[:, None]
        ev = evse[:, self.ev_legs] * self.ev_fractions
        ev_injection = torch.stack((-ev[..., 0], ev[..., 1]), dim=-1)
        power = torch.cat((loads, bess_injection, pv_injection, ev_injection), dim=1)
        result = self.solver.solve(power, initial_voltage_pu=initial_voltage)
        legs = self.solver.leg_voltages(torch.nn.functional.pad(result.voltage_pu, (0, 0, 0, 1)))
        magnitude = legs.norm(dim=-1) * self.leg_scale
        # The reference can switch away from model-1 PQ at extreme voltage.
        # Exclude that region from this compatibility environment.
        supported = (((magnitude >= 0.5) & (magnitude <= 2)) | (power == 0).all(dim=-1)).all(dim=-1)
        return ElectricalState(result.voltage_pu, result.source_power_kva.sum(dim=1),
                               result.residual_pu, result.converged & supported)

    def solve(self, loads, bess, evse, pv_request, available, initial_voltage, *, initial=False):
        if initial or not self.pv_slots.numel():
            return self._electrical(loads, bess, torch.zeros_like(pv_request), evse, initial_voltage), None
        voltage = (self.pv_voltages(initial_voltage, available.shape[1])
                   if self.pv.has_voltage_control else torch.ones_like(available))

        def operate(voltage_pu):
            return self.pv.operating_point(*pv_request.unbind(dim=-1), available, voltage_pu)

        def power(point):
            return torch.stack((point.net_injection_kw, point.reactive_kvar), dim=-1)

        point = operate(voltage)
        state = self._electrical(loads, bess, power(point), evse, initial_voltage)
        if self.pv.has_voltage_control:
            tolerance = 1e-7 if loads.dtype == torch.float64 else 2e-5
            for _ in range(50):
                proposed = operate(self.pv_voltages(state.voltage_pu, available.shape[1]))
                changed = ((power(proposed) - power(point)).abs().amax(dim=-1) > tolerance)
                changed = changed & state.converged[:, None]
                if not changed.any():
                    return state, point
                point = type(point)(*(torch.where(changed, getattr(proposed, key), getattr(point, key))
                                      for key in point.__dataclass_fields__))
                state = self._electrical(loads, bess, power(point), evse, state.voltage_pu)
            state = ElectricalState(state.voltage_pu, state.source_kva, state.residual_pu,
                                    state.converged & ~changed.any(dim=1))
        return state, point
