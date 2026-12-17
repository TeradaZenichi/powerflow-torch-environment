"""Load aligned external case files and compile exogenous profiles once."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .compiler import compile_dss
from .network import Connection, Network
from .tariffs import load_prices, publication_steps


_PHASES = {"a": 1, "b": 2, "c": 3, "1": 1, "2": 2, "3": 3}
_DEMAND = re.compile(r"P(.+)_([abcABC123])")
_SESSION_FIELDS = ("soc0", "soct", "cap_kwh", "eta", "e_kwh", "p_kw")


@dataclass(frozen=True)
class Device:
    config: dict
    legs: tuple[Connection, ...]
    phases: tuple[int, ...]
    per_phase: bool

    @property
    def bus(self):
        return self.config["bus"].lower()

    @property
    def id(self):
        return str(self.config["id"])


@dataclass(frozen=True)
class EVSchedule:
    ids: np.ndarray
    overlap_h: np.ndarray
    connected: np.ndarray
    elapsed_h: np.ndarray
    parameters: np.ndarray
    external_ids: np.ndarray
    departs: np.ndarray
    departure_h: np.ndarray


@dataclass(frozen=True)
class CaseData:
    path: Path
    config: dict
    network: Network
    timestamps: pd.DatetimeIndex
    dt_h: float
    prices: np.ndarray
    feeder_publication: np.ndarray
    local_prices: dict
    load_legs: tuple[Connection, ...]
    loads_kva: np.ndarray
    bess: tuple[Device, ...]
    pv: tuple[Device, ...]
    pv_available_kw: np.ndarray
    evse: tuple[Device, ...]
    ev_schedule: EVSchedule | None


def _timed_csv(path, expected=None):
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    frame = frame.sort_values("timestamp", ignore_index=True)
    if expected is not None and not expected.equals(pd.DatetimeIndex(frame["timestamp"])):
        raise ValueError(f"{path.name} timestamps must align with demand.csv")
    return frame


def _phase_number(phase):
    try:
        return _PHASES[str(phase).lower()]
    except KeyError as error:
        raise ValueError(f"Unknown phase {phase!r}") from error


def _devices(configs, network, kind):
    available = {name for name in network.nodes}
    phase_count = len(network.slack_indices)
    devices = []
    for config in configs:
        phases = tuple(_phase_number(phase) for phase in config.get("phases", ()))
        phases = phases or tuple(range(1, phase_count + 1))
        if len(set(phases)) != len(phases) or max(phases) > phase_count:
            raise ValueError(f"Invalid phases for {config['id']!r}")
        bus = config["bus"].lower()
        labels = tuple(f"{bus}.{phase}" for phase in phases)
        if not set(labels) <= available:
            raise ValueError(f"Missing connected nodes for {config['id']!r}")
        connection = config.get("connection", "wye")
        mode = config.get("dispatch_mode", "aggregate")
        if connection not in {"wye", "delta"} or mode not in {"aggregate", "per_phase"}:
            raise ValueError(f"Invalid connection or dispatch mode for {config['id']!r}")
        if connection == "delta" and set(phases) != {1, 2, 3}:
            raise ValueError("Delta devices must use phases a, b and c")
        if kind == "evse" and (connection != "wye" or mode != "aggregate"
                               or config["control_mode"] not in {"asap", "controlled"}
                               or (config.get("v2g") and config["control_mode"] != "controlled")):
            raise ValueError("EVSE requires aggregate wye dispatch and controlled V2G")
        legs = tuple(Connection(label, labels[index - 1] if connection == "delta" else None)
                     for index, label in enumerate(labels))
        devices.append(Device(config, legs, phases, mode == "per_phase"))
    if len({device.id.lower() for device in devices}) != len(devices):
        raise ValueError(f"Duplicate {kind} IDs")
    return tuple(devices)


def _load_profiles(demand, network, load_map):
    legs, profiles = [], []
    for col in demand:
        if not col.startswith("P"):
            continue
        match = _DEMAND.fullmatch(col)
        original = match[1] if match else col[1:]
        target = load_map.get(original, original)
        shares = target if isinstance(target, dict) else {target: 1.0}  # a column may be split over buses
        phases = (_phase_number(match[2]),) if match else tuple(range(1, len(network.slack_indices) + 1))
        values = demand[[col, "Q" + col[1:]]].to_numpy(dtype=float) / len(phases)
        for bus, share in shares.items():
            for phase in phases:
                legs.append(Connection(f"{bus.lower()}.{phase}"))
                profiles.append(-values * share)  # Loads consume rather than inject.
    network.connection_indices(legs)
    return tuple(legs), (np.stack(profiles, axis=1) if profiles else np.empty((len(demand), 0, 2)))


def _pv_profiles(devices, root, timestamps):
    files = {}

    def read(reference):
        name, field = reference.split(":", 1)
        if name not in files:
            files[name] = _timed_csv(root / name, timestamps)
        return files[name][field].to_numpy(dtype=float)

    profiles = []
    for device in devices:
        total = read(device.config["profile"])
        phases = {_phase_number(key): read(value) for key, value in
                  (device.config.get("phase_profiles") or {}).items()}
        if phases and not np.allclose(sum(phases.values()), total, rtol=0, atol=1e-9):
            raise ValueError(f"PV {device.id!r} phase profiles must sum to its total")
        if device.per_phase and set(phases) != set(device.phases):
            raise ValueError(f"PV {device.id!r} requires a profile for every connected phase")
        profiles.extend([phases[phase] for phase in device.phases] if device.per_phase else [total])
    return np.stack(profiles, axis=1) if profiles else np.empty((len(timestamps), 0))


def _ev_schedule(path, devices, timestamps, dt_h):
    frame = pd.read_csv(path, usecols=["id", "evse", "arr", "dep", *_SESSION_FIELDS], dtype={"evse": str})
    frame = frame[frame["evse"].isin(device.id for device in devices)].copy()
    frame["arr"] = pd.to_datetime(frame["arr"], utc=True, format="mixed")
    frame["dep"] = pd.to_datetime(frame["dep"], utc=True, format="mixed")
    parameters = frame[list(_SESSION_FIELDS)].to_numpy(dtype=float)
    soc, target, capacity, efficiency, energy, power = parameters.T
    if (frame["id"].duplicated().any() or frame[["arr", "dep"]].isna().any().any()
            or (frame["arr"] >= frame["dep"]).any() or not np.isfinite(parameters).all()
            or ((soc < 0) | (target < soc) | (target > 1) | (capacity <= 0)
                | (efficiency <= 0) | (efficiency > 1) | (energy < 0) | (power <= 0)).any()):
        raise ValueError("Invalid EV session data")
    frame["row"] = np.arange(1, len(frame) + 1)
    timeline_ns = timestamps.as_unit("ns").asi8
    ns_per_hour = 3_600_000_000_000
    dt_ns = round(dt_h * ns_per_hour)
    sessions = frame.assign(position=frame["evse"].map({device.id: k for k, device in enumerate(devices)}))
    sessions = sessions.sort_values(["position", "arr"])
    position = sessions["position"].to_numpy()
    arrival, departure = (pd.DatetimeIndex(sessions[name]).as_unit("ns").asi8 for name in ("arr", "dep"))
    if set(position) != set(range(len(devices))) or ((position[1:] == position[:-1]) & (arrival[1:] < departure[:-1])).any():
        raise ValueError("Missing or overlapping EV sessions")
    # One (session, step) pair per step a session touches: from the step holding the arrival to the departure.
    first = np.maximum(timeline_ns.searchsorted(arrival, side="right") - 1, 0)
    counts = np.maximum(timeline_ns.searchsorted(departure) - first, 0)
    session = np.repeat(np.arange(len(sessions)), counts)
    step = first[session] + np.arange(counts.sum()) - np.repeat(counts.cumsum() - counts, counts)
    since, until = timeline_ns[step] - arrival[session], departure[session] - timeline_ns[step]
    hours = (np.minimum(until, dt_ns) - np.maximum(-since, 0)) / ns_per_hour
    session, step, since, hours = (values[hours > 0] for values in (session, step, since, hours))
    column = position[session]
    # Slot: earlier sessions of the same EVSE in the same step (pairs are in arrival order).
    key = step * len(devices) + column
    order = np.argsort(key, kind="stable")
    group = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1]
    slot = np.empty_like(order)
    slot[order] = np.arange(len(key)) - np.repeat(group, np.diff(np.r_[group, len(key)]))
    shape = (len(timestamps), int(slot.max(initial=0)) + 1, len(devices))
    ids, overlap, departs = np.zeros(shape, dtype=np.int32), np.zeros(shape), np.zeros(shape, dtype=bool)
    ids[step, slot, column] = sessions["row"].to_numpy()[session]
    overlap[step, slot, column] = hours
    departs[step, slot, column] = timeline_ns[step] + dt_ns >= departure[session]
    connected, elapsed = np.zeros((len(timestamps), len(devices)), dtype=bool), np.zeros((len(timestamps), len(devices)))
    present = since >= 0  # connected at the start of the step
    connected[step[present], column[present]] = True
    elapsed[step[present], column[present]] = since[present] / ns_per_hour
    departure_h = (pd.DatetimeIndex(frame["dep"]).as_unit("ns").asi8 - timeline_ns[0]) / ns_per_hour
    return EVSchedule(ids, overlap, connected, elapsed, np.vstack(([0, 1, 1, 1, 0, 1], parameters)),
                      np.append(0, frame["id"].to_numpy(dtype=np.int64)), departs, np.append(0, departure_h))


def load_case(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "config.json"
    root = path.parent
    config = json.loads(path.read_text(encoding="utf-8"))
    known = config.get("schema_version", 1)
    if type(known) is not int or known != 1:
        raise ValueError("Unsupported case schema_version")
    files = config.get("files", {})
    demand = _timed_csv(root / files.get("demand", "demand.csv"))
    timeline = pd.DatetimeIndex(demand["timestamp"])
    intervals = np.diff(timeline.to_numpy())
    if len(intervals) == 0 or timeline.hasnans or not (intervals == intervals[0]).all():
        raise ValueError("Demand timestamps need at least two rows and fixed spacing")
    dt_h = (timeline[1] - timeline[0]).total_seconds() / 3600
    if dt_h <= 0:
        raise ValueError("Demand timestamps require positive spacing")
    prices = _timed_csv(root / files.get("prices", "price.csv"), timeline)
    buy = prices["price_per_kwh"].to_numpy(dtype=float)
    sell = prices.get("sell_price_per_kwh", buy * config.get("grid", {}).get("feed_in_tariff_ratio", 1))
    rates = np.column_stack((buy, sell))
    release = publication_steps(prices, timeline, 0 if config.get("grid", {}).get("prices_known_in_advance")
                                else len(timeline))
    local = load_prices(root / files["local_prices"], timeline) if "local_prices" in files else {}
    parameters = config["network"]
    base = config["base"]
    representation = parameters.get("representation")
    master = root / parameters["master"]
    if representation is None:
        match = re.search(r"phases\s*=\s*(\d+)", master.read_text(encoding="utf-8"), re.I)
        if match is not None and match[1] == "1":
            representation = "single_phase_equivalent"
    equivalent = representation == "single_phase_equivalent"
    network = compile_dss(master, base_kva=base["s_base_kva"],
                          single_phase_base_kv=base["v_base_kv"] if equivalent else None)
    if representation is not None and (representation not in {"single_phase_equivalent", "single_phase", "three_phase"}
            or (len(network.slack_indices) == 3) != (representation == "three_phase")):
        raise ValueError("Invalid network representation for the source phase count")
    device_path = root / files.get("devices", "devices.json")
    devices = json.loads(device_path.read_text(encoding="utf-8")) if device_path.is_file() else {}
    bess, pv, evse = (_devices(devices.get(kind, ()), network, kind) for kind in ("bess", "pv", "evse"))
    legs, loads = _load_profiles(demand, network, parameters.get("load_bus_map", {}))
    available = _pv_profiles(pv, root, timeline)
    if not all(np.isfinite(values).all() for values in (rates, loads, available)):
        raise ValueError("Exogenous profiles must be finite")
    schedule = _ev_schedule(root / files["ev_sessions"], evse, timeline, dt_h) if evse else None
    return CaseData(path, config, network, timeline, dt_h, rates, release, local,
                    legs, loads, bess, pv, available, evse, schedule)
