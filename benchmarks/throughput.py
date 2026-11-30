"""Time equivalent OpenDSS and Torch transitions on checked-in case inputs."""
import argparse
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from powerflow_torch_environment import MicrogridEnv, load_case
from powerflow_torch_environment import data


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)


def _rss():
    """Current working set in bytes where provided by the OS."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_working", "working", "peak_paged", "paged",
                                                    "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
            ]

        process = ctypes.WinDLL("kernel32")
        process.GetCurrentProcess.restype = wintypes.HANDLE
        read = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if read(process.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            return counters.working
    if sys.platform.startswith("linux"):
        import os

        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


def _profile(objects, fn, device, repetitions):
    """Run a separate instrumented pass with synchronous component timings."""
    seconds = {}

    def wrap(original, category):
        @wraps(original)
        def run(*args, **kwargs):
            _sync(device)
            started = perf_counter()
            result = original(*args, **kwargs)
            _sync(device)
            seconds[category] = seconds.get(category, 0.0) + perf_counter() - started
            return result

        return run

    with ExitStack() as stack:
        for obj, method, category in objects:
            stack.enter_context(patch.object(obj, method, wrap(getattr(obj, method), category)))
        for _ in range(repetitions):
            fn()
    return {f"{key}_ms": 1000 * value / repetitions for key, value in seconds.items()}


def _reference(case, start, warmup, steps):
    import opendss_environment.microgrid_env as entry
    import opendss_environment.simulation as simulation
    from opendss_environment import EnvironmentConfig, MicrogridEnv as Reference, Reward
    from opendss_environment.data import load_data

    length = warmup + steps + 1
    began = perf_counter()
    data = load_data(case)
    data_seconds = perf_counter() - began
    begin = perf_counter()
    env = Reference(EnvironmentConfig(case, length, start_step=start), data=data)
    try:
        env.reset()
        initialization = perf_counter() - begin
        for _ in range(warmup):
            env.step(full_info=False)
        began = perf_counter()
        for _ in range(steps):
            env.step(full_info=False)
        elapsed = perf_counter() - began
        working_set = _rss()
        env.reset()
        profiled = _profile([
            (simulation, "_solve_snapshot", "electrical"),
            (entry, "_update_snapshot_powers", "device_dispatch"),
            (entry, "build_named_observation", "observation"),
            (Reward, "evaluate", "reward"),
        ], lambda: env.step(full_info=False), torch.device("cpu"), min(steps, 8))
        return {
            "data_seconds": data_seconds, "initialization_seconds": initialization,
            "step_ms": elapsed / steps * 1000, "transitions_per_second": steps / elapsed,
            "process_rss_bytes": working_set, "component_timing": profiled,
        }
    finally:
        env.close()


def _torch(case, args, batch, reference_volts):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    length = args.warmup + args.steps + 1
    accelerator = getattr(torch, device.type) if device.type in {"cuda", "xpu"} else None
    if accelerator is not None:
        accelerator.reset_peak_memory_stats(device)
    started = perf_counter()
    env = MicrogridEnv(case, num_envs=batch, device=device, dtype=dtype,
                       solver_options={"representation": args.representation, "check_every": args.check_every})
    factor_seconds = perf_counter() - started
    started = perf_counter()
    first, _ = env.reset(start_step=args.start, episode_steps=length)
    _sync(device)
    reset_seconds = perf_counter() - started
    if args.compile_devices:
        started = perf_counter()
        env.bess.operate = torch.compile(env.bess.operate, backend=args.compile_backend)
        env.sim.pv.operating_point = torch.compile(env.sim.pv.operating_point, backend=args.compile_backend)
        env.step(full_info=False)
        _sync(device)
        jit_seconds = perf_counter() - started
        env.reset(start_step=args.start, episode_steps=length)
    else:
        jit_seconds = None
    for _ in range(args.warmup):
        env.step(full_info=False)
    _sync(device)
    started = perf_counter()
    transitions_ok = torch.zeros((), dtype=torch.int64, device=device)
    attempted = torch.zeros_like(transitions_ok)
    for _ in range(args.steps):
        attempted = attempted + env.observe().active.sum()
        _, _, _, truncated, _ = env.step(full_info=False)
        transitions_ok = transitions_ok - truncated.sum()
    _sync(device)
    elapsed = perf_counter() - started
    succeeded = int((attempted + transitions_ok).item())
    working_set = _rss()
    memory = accelerator.max_memory_allocated(device) if accelerator is not None else None
    env.reset(start_step=args.start, episode_steps=length)
    components = [(env.sim.solver, "solve", "electrical"), (env.bess, "operate", "device_dispatch"),
                  (env.sim.pv, "operating_point", "device_dispatch"), (env, "_observe", "observation"),
                  (env.reward, "evaluate", "reward")]
    if env.schedule is not None:
        components += [(env.schedule, method, "device_dispatch") for method in ("preview", "dispatch")]
    profiled = _profile(components, lambda: env.step(full_info=False), device, min(args.steps, 8))
    return {
        "batch": batch, "factor_and_device_setup_seconds": factor_seconds, "reset_seconds": reset_seconds,
        "jit_seconds": jit_seconds, "step_ms": elapsed / args.steps * 1000,
        "transitions_per_second": succeeded / elapsed,
        "convergence_fraction": succeeded / (batch * args.steps), "process_rss_bytes": working_set,
        "accelerator_peak_allocated_bytes": memory, "component_timing": profiled,
        "initial_max_voltage_error_pu": (first.voltage_pu[0].norm(dim=-1).cpu() - reference_volts).abs().max().item(),
    }


def _reference_voltage(path, network, start):
    from opendss_environment import EnvironmentConfig, MicrogridEnv as Reference

    env = Reference(EnvironmentConfig(path, 1, start_step=start))
    try:
        env.reset()
        phases = {"1": "a", "2": "b", "3": "c"}
        return torch.tensor([env.current_bus_voltages_pu[bus][phases[phase]]
                             for bus, phase in (node.rsplit(".", 1) for node in network.nodes)], dtype=torch.float64)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["5", "13", "34", "123", "mv_lv"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--representation", choices=("split", "complex"), default="split")
    parser.add_argument("--check-every", type=int, default=4)
    parser.add_argument("--compile-devices", action="store_true")
    parser.add_argument("--compile-backend", default="inductor")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or min(args.batches) < 1:
        parser.error("Positive steps and batches and nonnegative warmup are required")
    torch.set_num_threads(args.threads)
    root = args.reference_root.resolve()
    report = {"torch_version": torch.__version__, "settings": {key: str(value) if isinstance(value, Path) else value
                                                               for key, value in vars(args).items()}, "cases": {}}
    started = perf_counter()
    for name in args.cases:
        path = (root / "data/switzerland/5bus/config.json" if name == "mv_lv"
                else root / f"opendss_environment/examples/case{name}/config.json")
        timing = {}
        original = data.compile_dss

        @wraps(original)
        def compile_timed(*args, **kwargs):
            began = perf_counter()
            result = original(*args, **kwargs)
            timing["dss_topology_compile_seconds"] = perf_counter() - began
            return result

        begin = perf_counter()
        with patch.object(data, "compile_dss", compile_timed):
            case = load_case(path)
        timing["case_load_seconds"] = perf_counter() - begin
        reference_volts = _reference_voltage(path, case.network, args.start)
        entry = timing | {"opendss": _reference(path, args.start, args.warmup, args.steps), "torch": []}
        report["cases"][name] = entry
        for batch in args.batches:
            trial = _torch(case, args, batch, reference_volts)
            entry["torch"].append(trial)
            print(name, batch, f'{trial["transitions_per_second"]:.1f} Torch transitions/s',
                  f'{trial["convergence_fraction"]:.1%} success', flush=True)
    report["wall_seconds"] = perf_counter() - started
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
