"""Passive nodal network and two-terminal constant-power connections."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Connection:
    """One PQ leg. Node labels are `bus.node`, with None denoting ground."""

    positive: str
    negative: str | None = None


@dataclass(frozen=True)
class PassiveElement:
    name: str
    buses: tuple[str, ...]
    conductors: int
    nodes: tuple[int, ...]
    y_primitive: np.ndarray
    normal_amps: tuple[float | None, ...]


@dataclass(frozen=True)
class Network:
    """SI topology. Ground uses index -1 in primitive conductor maps."""

    nodes: tuple[str, ...]
    base_volts: np.ndarray
    base_kva: float
    admittance: np.ndarray
    slack_indices: tuple[int, ...]
    slack_volts: np.ndarray
    elements: tuple[PassiveElement, ...]

    def connection_indices(self, connections):
        by_name = {node: index for index, node in enumerate(self.nodes)}
        ground = len(by_name)
        indices = []
        for leg in connections:
            try:
                positive = by_name[leg.positive.lower()]
                negative = ground if leg.negative is None else by_name[leg.negative.lower()]
            except KeyError as error:
                raise ValueError(f"Unknown PQ connection node {error.args[0]!r}") from error
            if positive == negative:
                raise ValueError(f"A PQ connection requires distinct nodes: {leg}")
            indices.append((positive, negative))
        return np.asarray(indices, dtype=np.int64).reshape(-1, 2)
