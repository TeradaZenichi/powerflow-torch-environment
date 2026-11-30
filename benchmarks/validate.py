"""Compare paired Torch and OpenDSS snapshots on the repository cases."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from opendssdirect import NewContext
import torch

from powerflow_torch_environment import Connection, ZBusSolver, compile_dss
from powerflow_torch_environment.diagnostics import Diagnostics


# Absolute tolerances account for the finite series impedance in DSS ideal mode
# and for the numerical floor of lightly loaded phases.
LIMITS = {
    "voltage_pu": 1e-4, "angle_deg": 0.006, "terminal_kw": 0.1,
    "terminal_kvar": 0.1, "current_a": 0.04, "loss_kw": 0.05,
    "loss_kvar": 0.05, "source_kw": 0.1, "source_kvar": 0.1,
    "vuf_pct_points": 0.006,
}


@dataclass
class Snapshot:
    volts: np.ndarray
    powers: np.ndarray
    currents: np.ndarray
    losses: np.ndarray
    source: np.ndarray


def _complex(values):
    values = np.asarray(values).reshape(-1, 2)
    return values[:, 0] + 1j * values[:, 1]


def _pairs(values):
    values = np.asarray(values)
    return np.stack((values.real, values.imag), axis=-1)


def _snapshot(dss, network):
    if not dss.Solution.Converged():
        raise RuntimeError("OpenDSS snapshot did not converge")
    voltages = dict(zip((name.lower() for name in dss.Circuit.YNodeOrder()),
                        _complex(dss.Circuit.YNodeVArray())))
    volts = np.array([voltages[label] for label in network.nodes])
    powers = []
    currents = []
    for branch in network.elements:
        dss.Circuit.SetActiveElement(branch.name)
        # Include neutral conductors where present, matching YPrim ordering.
        powers.extend(_complex(dss.CktElement.Powers()))
        currents.extend(_complex(dss.CktElement.Currents()))
    source = -_complex(dss.Circuit.TotalPower())[0]
    return Snapshot(volts, np.asarray(powers), np.asarray(currents), sum(powers), source)


def _compare(network, connections, scenarios, snapshots, *, dtype, device, representation):
    solver = ZBusSolver(network, connections, dtype=dtype, device=device, representation=representation)
    diagnostics = Diagnostics(network, dtype=dtype, device=device)
    result = solver.solve(torch.as_tensor(_pairs(scenarios), dtype=dtype, device=device))
    terminals = diagnostics.terminals(result.voltage_pu)
    rows, columns = zip(*[(row, col) for row, element in enumerate(network.elements)
                          for col in range(len(element.nodes))])
    actual_v = result.voltage_pu.cpu().numpy().astype(np.float64).view(np.complex128)[..., 0]
    expected_v = np.array([item.volts for item in snapshots]) / network.base_volts
    expected_vuf = []
    phases = diagnostics.phase_indices.cpu().numpy()
    a = np.exp(2j * np.pi / 3)
    for voltage in expected_v:
        va, vb, vc = voltage[phases].T
        expected_vuf.append(100 * abs(va + a**2 * vb + a * vc) / abs(va + a * vb + a**2 * vc))
    power_difference = terminals.power_kva[:, rows, columns].cpu().numpy() - _pairs(
        [item.powers for item in snapshots]
    )
    expected_current = abs(np.array([item.currents for item in snapshots]))
    actual_current = terminals.current_amps[:, rows, columns].norm(dim=-1).cpu().numpy()
    loss_difference = terminals.losses_kva.cpu().numpy() - _pairs([item.losses for item in snapshots])
    source_difference = result.source_power_kva.sum(dim=1).cpu().numpy() - _pairs(
        [item.source for item in snapshots]
    )
    errors = {
        "voltage_pu": float(np.abs(abs(actual_v) - abs(expected_v)).max()),
        "angle_deg": float(np.abs(np.angle(actual_v * expected_v.conj(), deg=True)).max()),
        "terminal_kw": float(np.abs(power_difference[..., 0]).max()),
        "terminal_kvar": float(np.abs(power_difference[..., 1]).max()),
        "current_a": float(np.abs(actual_current - expected_current).max()),
        "loss_kw": float(np.abs(loss_difference[..., 0]).max()),
        "loss_kvar": float(np.abs(loss_difference[..., 1]).max()),
        "source_kw": float(np.abs(source_difference[..., 0]).max()),
        "source_kvar": float(np.abs(source_difference[..., 1]).max()),
        "vuf_pct_points": float(np.abs(diagnostics.voltage_unbalance_pct(result.voltage_pu)
                                       .cpu().numpy() - expected_vuf).max(initial=0.0)),
    }
    return {
        "passed": bool(result.converged.all()) and all(errors[key] <= limit for key, limit in LIMITS.items()),
        "converged": int(result.converged.sum()),
        "scenarios": len(snapshots),
        "max_residual_pu": result.residual_pu.max().item(),
        "max_iterations": result.iterations.max().item(),
        "max_errors": errors,
    }


def _synthetic_snapshots(master, network):
    dss = NewContext()
    dss.Basic.AllowChangeDir(False)
    dss.Text.Command(f'compile "{master.as_posix()}"')
    dss.Text.Command("Edit Vsource.source model=ideal")
    dss.Text.Command("Set mode=snapshot controlmode=off tolerance=1e-11 maxiterations=100")

    by_bus = {}
    slack = set(network.slack_indices)
    for index, name in enumerate(network.nodes):
        if index not in slack:
            by_bus.setdefault(name.rsplit(".", 1)[0], []).append(name)
    buses = list(by_bus.values())
    # Spread injections across the feeder and include single-phase branches
    # whenever available. Scale the stress by normalized driving impedance.
    selected = [buses[index] for index in sorted({0, len(buses) // 2, len(buses) - 1})]
    connections = [Connection(node) for phases in selected for node in sorted(phases)]
    delta_buses = [sorted(phases) for phases in selected if len(phases) == 3]
    connections.extend(Connection(nodes[0], nodes[1]) for nodes in delta_buses)
    node_index = {node: index for index, node in enumerate(network.nodes)}
    load_indices = sorted(set(node_index.values()) - slack)
    inverse = np.linalg.inv(network.admittance[np.ix_(load_indices, load_indices)])
    by_node = {network.nodes[index]: abs(inverse[pos, pos]) * 1000 / network.base_volts[index]**2
               for pos, index in enumerate(load_indices)}
    # A 0.02-pu individual linearized drop allows higher loading while keeping
    # the paired reference away from the low-voltage load-model transition.
    ratings = np.array([min(0.02 / by_node[leg.positive], 0.1 * network.base_kva)
                        for leg in connections])
    wye = np.array([leg.negative is None for leg in connections])
    imbalance = np.resize([0.2, 1.0, 0.5], len(connections))
    scenarios = [
        np.zeros(len(connections), dtype=np.complex128),
        wye * ratings * (-0.3 - 0.12j),
        -ratings * imbalance * (0.5 + 0.27j),
        -ratings * (1 + 0.35j),
        ratings * np.where(np.arange(len(ratings)) % 2 == 0, 0.8 + 0.35j, -0.3 - 0.2j),
        ratings * (0.65 - 0.18j),
    ]
    for index, leg in enumerate(connections):
        base = network.base_volts[node_index[leg.positive]] / 1000
        bus = leg.positive if leg.negative is None else (
            f"{leg.positive}.{leg.negative.rsplit('.', 1)[1]}"
        )
        connection = "wye" if leg.negative is None else "delta"
        kv = base if connection == "wye" else base * 3 ** 0.5
        dss.Text.Command(f"New Load.pq{index} bus1={bus} phases=1 conn={connection} "
                         f"kv={kv} kw=0 kvar=0 model=1 vminpu=0 vmaxpu=2")
    snapshots = []
    for power in scenarios:
        for index, value in enumerate(power):
            dss.Text.Command(f"Edit Load.pq{index} kw={-value.real} kvar={-value.imag}")
        dss.Solution.Solve()
        snapshots.append(_snapshot(dss, network))
    return connections, scenarios, snapshots


def _runtime_snapshots(case, network):
    from opendss_environment import EnvironmentConfig, MicrogridEnv
    from opendss_environment.data import load_data

    data = load_data(case)
    env = MicrogridEnv(EnvironmentConfig(case, 4), data=data)
    connections = []
    scenarios, snapshots = [], []

    def record():
        dss = env.dss._dss
        legs, powers = [], []
        for element in dss.Circuit.AllElementNames():
            kind, name = element.lower().split(".", 1)
            if kind not in {"load", "generator"}:
                continue
            api = dss.Loads if kind == "load" else dss.Generators
            api.Name(name)
            sign = -1 if kind == "load" else 1
            power = sign * complex(api.kW(), api.kvar())
            delta = api.IsDelta()
            dss.Circuit.SetActiveElement(element)
            active = dss.CktElement
            count = active.NumPhases()
            bus = active.BusNames()[0].split(".", 1)[0].lower()
            nodes = [f"{bus}.{node}" for node in active.NodeOrder() if node]
            for index in range(count):
                negative = nodes[(index + 1) % len(nodes)] if delta else None
                legs.append(Connection(nodes[index], negative))
                powers.append(power / count)
        if not connections:
            connections.extend(legs)
        if connections != legs:
            raise RuntimeError("Device connection order changed between snapshots")
        scenarios.append(powers)
        snapshots.append(_snapshot(dss, network))

    try:
        # Reset and the last executed interval are both exposed as live DSS
        # states. Selecting a one-step window also avoids reading the next
        # pre-action snapshot in place of the executed snapshot.
        for start in (0, min(100, data["steps"] - 1), min(500, data["steps"] - 1)):
            env.reset(options={"start_step": start, "episode_steps": 1})
            record()
            env.step(None)
            record()
    finally:
        env.close()
    return connections, scenarios, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--representation", choices=("split", "complex"), default="split")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = args.reference_root.resolve()
    configs = [root / f"opendss_environment/examples/case{size}/config.json" for size in (5, 13, 34, 123)]
    configs.append(root / "data/switzerland/5bus/config.json")
    report = {}
    for case in configs:
        config = json.loads(case.read_text(encoding="utf-8"))
        master = case.parent / config["network"]["master"]
        network = compile_dss(master, base_kva=config["base"]["s_base_kva"])
        kinds = {"synthetic": _synthetic_snapshots(master, network),
                 "runtime": _runtime_snapshots(case, network)}
        name = "switzerland_mv_lv" if case == configs[-1] else case.parent.name
        report[name] = {
            label: {
                str(dtype).removeprefix("torch."): _compare(
                    network, *values, device=args.device, dtype=dtype, representation=args.representation
                ) for dtype in (torch.float64, torch.float32)
            } for label, values in kinds.items()
        }
        print(name, json.dumps(report[name]), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if all(part["float64"]["passed"] for case in report.values() for part in case.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
