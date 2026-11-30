"""Compile a static DSS network without retaining a DSS context."""
import math
from pathlib import Path

import numpy as np

from .network import Network, PassiveElement


class UnsupportedCircuitError(ValueError):
    """The circuit cannot be represented by the fixed-admittance solver."""


def _complex_values(values):
    pairs = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    return pairs[:, 0] + 1j * pairs[:, 1]


def _conductors(element, by_name):
    count = element.NumConductors()
    buses = tuple(bus.split(".", 1)[0].lower() for bus in element.BusNames())
    nodes = element.NodeOrder()
    return tuple(by_name[f"{buses[index // count]}.{node}"] if node else -1
                 for index, node in enumerate(nodes))


def _current_limits(dss):
    element = dss.CktElement
    rating = element.NormalAmps()
    count = element.NumTerminals()
    if rating <= 0:
        return (None,) * count
    if not element.Name().lower().startswith("transformer."):
        return (rating,) * count
    transformer = dss.Transformers
    transformer.Name(element.Name().split(".", 1)[1])
    ratios = []
    for terminal in range(1, count + 1):
        transformer.Wdg(terminal)
        ratios.append(transformer.kVA() / transformer.kV())
    return tuple(rating * ratio / ratios[0] for ratio in ratios)


def compile_dss(master, *, base_kva, single_phase_base_kv=None):
    """Compile the reference snapshot model with a single grounded ideal source.

    DSS line and fixed transformer primitives retain phase coupling, shunts,
    winding connections and taps. Supply variable devices as separate PQ legs.
    `single_phase_base_kv` overrides the bus bases for a single-phase equivalent.
    """
    from opendssdirect import NewContext

    if not math.isfinite(base_kva) or base_kva <= 0:
        raise ValueError("base_kva must be finite and positive")
    if single_phase_base_kv is not None and (
        not math.isfinite(single_phase_base_kv) or single_phase_base_kv <= 0
    ):
        raise ValueError("single_phase_base_kv must be finite and positive")
    master = Path(master).expanduser().resolve(strict=True)
    dss = NewContext()
    dss.Basic.AllowChangeDir(False)
    dss.Text.Command(f'compile "{master.as_posix()}"')
    circuit, element = dss.Circuit, dss.CktElement
    passive = []
    sources = []
    for name in circuit.AllElementNames():
        circuit.SetActiveElement(name)
        if not element.Enabled():
            continue
        kind = name.split(".", 1)[0].lower()
        if kind == "vsource":
            sources.append(name)
        elif kind in {"line", "transformer", "capacitor"}:
            passive.append(name)
        else:
            raise UnsupportedCircuitError(f"Unsupported enabled DSS element {name}")
    if len(sources) != 1:
        raise UnsupportedCircuitError("Expected exactly one enabled voltage source")

    source = sources[0]
    dss.Text.Command(f"Edit {source} model=ideal")
    dss.Text.Command("Set mode=snapshot controlmode=off tolerance=1e-10 maxiterations=100")
    dss.Solution.Solve()
    if not dss.Solution.Converged():
        raise UnsupportedCircuitError("DSS could not initialize the passive circuit")

    nodes = tuple(name.lower() for name in circuit.YNodeOrder())
    by_name = {name: index for index, name in enumerate(nodes)}
    circuit.SetActiveElement(source)
    source_nodes = _conductors(element, by_name)
    phases = element.NumPhases()
    if (
        phases not in (1, 3) or len(source_nodes) != 2 * phases
        or -1 in source_nodes[:phases]
        or len(set(source_nodes[:phases])) != phases
        or any(node != -1 for node in source_nodes[phases:])
        or any(element.IsOpen(terminal, conductor)
               for terminal in (1, 2) for conductor in range(1, phases + 1))
    ):
        raise UnsupportedCircuitError("Expected a closed single-phase or three-phase grounded source")
    if single_phase_base_kv is not None and phases != 1:
        raise ValueError("single_phase_base_kv requires a single-phase source")

    # Recover the ideal EMF from DSS's internal source model. Even in ideal
    # mode DSS has a small series impedance, so terminal voltage alone is biased.
    source_y = _complex_values(element.YPrim()).reshape(2 * phases, 2 * phases)
    slack = _complex_values(element.Voltages())[:phases] - np.linalg.solve(
        source_y[:phases, :phases], _complex_values(element.Currents())[:phases]
    )
    base_by_bus = {}
    for bus in circuit.AllBusNames():
        circuit.SetActiveBus(bus)
        kv = single_phase_base_kv if single_phase_base_kv is not None else dss.Bus.kVBase()
        if not math.isfinite(kv) or kv <= 0:
            raise UnsupportedCircuitError(f"Bus {bus!r} has no positive voltage base")
        base_by_bus[bus.lower()] = 1000 * kv

    admittance = np.zeros((len(nodes), len(nodes)), dtype=np.complex128)
    elements = []
    for name in passive:
        circuit.SetActiveElement(name)
        count = element.NumConductors()
        if any(element.IsOpen(terminal, conductor)
               for terminal in range(1, element.NumTerminals() + 1)
               for conductor in range(1, count + 1)):
            raise UnsupportedCircuitError(f"Open conductors are unsupported in {name}")
        indices = _conductors(element, by_name)
        primitive = _complex_values(element.YPrim()).reshape(len(indices), len(indices))
        if not np.isfinite(primitive).all():
            raise UnsupportedCircuitError(f"Non-finite admittance in {name}")
        present = np.asarray(indices) >= 0
        active = np.asarray(indices)[present]
        np.add.at(admittance, (active[:, None], active), primitive[np.ix_(present, present)])
        elements.append(PassiveElement(
            name, tuple(element.BusNames()), count, indices, primitive, _current_limits(dss)
        ))
    bases = np.array([base_by_bus[name.rsplit(".", 1)[0]] for name in nodes])
    return Network(nodes, bases, float(base_kva), admittance, source_nodes[:phases],
                   slack, tuple(elements))
