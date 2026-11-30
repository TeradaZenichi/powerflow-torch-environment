"""Electrical measurements computed directly from solved voltages."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TerminalMeasurements:
    """Current and power entering each conductor, padded with zero conductors."""

    current_amps: torch.Tensor
    power_kva: torch.Tensor
    losses_kva: torch.Tensor


class Diagnostics:
    def __init__(self, network, *, device, dtype):
        node_count = len(network.nodes)
        elements = network.elements
        width = max((len(item.nodes) for item in elements), default=0)
        indices = np.full((len(elements), width), node_count, dtype=np.int64)
        matrix = np.zeros((len(elements), width, width), dtype=np.complex128)
        for row, element in enumerate(elements):
            length = len(element.nodes)
            indices[row, :length] = [node if node >= 0 else node_count for node in element.nodes]
            matrix[row, :length, :length] = element.y_primitive
        self.indices = torch.as_tensor(indices, device=device)
        self.real = torch.as_tensor(matrix.real.copy(), device=device, dtype=dtype)
        self.imag = torch.as_tensor(matrix.imag.copy(), device=device, dtype=dtype)
        self.base_volts = torch.as_tensor(network.base_volts.copy(), device=device, dtype=dtype)

        node_indices = {name: index for index, name in enumerate(network.nodes)}
        self.three_phase_buses = tuple(
            name[:-2] for name in network.nodes
            if name.endswith(".1") and all(f"{name[:-2]}.{phase}" in node_indices for phase in (2, 3))
        )
        self.phase_indices = torch.as_tensor(
            [[node_indices[f"{bus}.{phase}"] for phase in (1, 2, 3)] for bus in self.three_phase_buses],
            device=device, dtype=torch.int64,
        ).reshape(-1, 3)
        self.buses = tuple(dict.fromkeys(name.rsplit(".", 1)[0] for name in network.nodes))
        bus_index = {name: index for index, name in enumerate(self.buses)}
        endpoints = np.full(indices.shape, len(self.buses), dtype=np.int64)
        ratings = np.full(indices.shape, np.inf)
        for row, element in enumerate(elements):
            for position, node in enumerate(element.nodes):
                if node >= 0 and network.nodes[node].rsplit(".", 1)[1] in {"1", "2", "3"}:
                    terminal = position // element.conductors
                    limit = element.normal_amps[terminal]
                    if element.name.lower().startswith(("line.", "transformer.")):
                        endpoints[row, position] = bus_index[element.buses[terminal].split(".", 1)[0].lower()]
                    if limit is not None:
                        ratings[row, position] = limit
        self._endpoints = endpoints
        self.terminal_bus = torch.as_tensor(endpoints.ravel(), device=device)
        self.ratings = torch.as_tensor(ratings, dtype=dtype, device=device)

    def terminals(self, voltage_pu):
        """Return SI conductor currents and terminal P/Q in kW/kvar."""
        return self._terminals(voltage_pu, self.indices, self.real, self.imag)

    def terminal_view(self, elements):
        indices, real, imag = self.indices[elements], self.real[elements], self.imag[elements]
        return lambda voltage: self._terminals(voltage, indices, real, imag)

    def bus_import_view(self, buses):
        elements = np.flatnonzero(np.isin(self._endpoints, buses).any(axis=1)).tolist()
        if not elements:
            return lambda voltage: voltage.new_zeros((len(voltage), len(self.buses), 2))
        measure = self.terminal_view(elements)
        endpoints = torch.as_tensor(self._endpoints[elements].ravel(), device=self.indices.device)
        return lambda voltage: self.bus_import_kva(measure(voltage), endpoints)

    def _terminals(self, voltage_pu, indices, real, imag):
        voltage = voltage_pu * self.base_volts[:, None]
        padded = torch.nn.functional.pad(voltage, (0, 0, 0, 1))
        vr, vi = padded[:, indices].unbind(dim=-1)
        ir = torch.einsum("eij,bej->bei", real, vr) - torch.einsum("eij,bej->bei", imag, vi)
        ii = torch.einsum("eij,bej->bei", real, vi) + torch.einsum("eij,bej->bei", imag, vr)
        power = torch.stack((vr * ir + vi * ii, vi * ir - vr * ii), dim=-1) / 1000
        return TerminalMeasurements(torch.stack((ir, ii), dim=-1), power, power.sum(dim=(1, 2)))

    def voltage_unbalance_pct(self, voltage_pu):
        """Compute 100 times the negative-to-positive sequence magnitude ratio."""
        vr, vi = voltage_pu[:, self.phase_indices].unbind(dim=-1)
        real = vr[..., 0] - (vr[..., 1] + vr[..., 2]) / 2
        imag = vi[..., 0] - (vi[..., 1] + vi[..., 2]) / 2
        real_shift = (vi[..., 2] - vi[..., 1]) * (3 ** 0.5 / 2)
        imag_shift = (vr[..., 1] - vr[..., 2]) * (3 ** 0.5 / 2)
        positive = torch.hypot(real + real_shift, imag + imag_shift)
        negative = torch.hypot(real - real_shift, imag - imag_shift)
        return torch.where(positive > 0, 100 * negative / positive, float("nan"))

    def bus_import_kva(self, terminals, endpoints=None):
        power = terminals.power_kva.flatten(1, 2)
        result = power.new_zeros((power.shape[0], len(self.buses) + 1, 2))
        return result.index_add_(1, self.terminal_bus if endpoints is None else endpoints, -power)[:, :-1]

    def loading_fraction(self, terminals):
        return terminals.current_amps.norm(dim=-1) / self.ratings
