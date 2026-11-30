# PowerFlow Torch Environment

This project implements batched, unbalanced AC Z-Bus and chronological
microgrid rollouts in Torch. OpenDSSDirect compiles the fixed network once.
The solver and rollout run without an OpenDSS context.

## Run a case

```text
pip install -e ".[dss,gym]"
python examples/batched_dispatch.py ../data/switzerland/5bus --scenarios 8 --steps 4
```

```python
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

env = MicrogridEnv("path/to/config.json", num_envs=2, device="cpu", dtype=torch.float64)
observation, _ = env.reset(start_step=[100, 350], episode_steps=[96, 52])
command = torch.tensor([[[0.01, 0.0]], [[-0.01, 0.0]]], dtype=env.dtype, device=env.device)
observation, reward, terminated, truncated, info = env.step(TensorAction(bess=command))
```

The example assumes one BESS. `TensorAction` documents the command layouts.
P charges BESS and EVSE and generates for PV. Q is positive for all injections.
Limits, dispatch, executed voltage and reward belong to the executed interval.
The next observation solves against the next interval's load, available solar and
EV presence with the relevant dispatch held. Each lane keeps its own episode
window. Reset selected lanes with `mask`. The observation's `active` mask
marks rows that can accept an action. Failed lanes retain their previous state.
`NamedEnvironment` and the optional `GymAdapter` expose a single-lane
interface for named commands and Python/NumPy consumers.

The case format uses the reference CSV and JSON inputs. `load_case()` also
returns reusable case data for multiple batches. Advanced reward scopes are
configured when the environment is created. Direct mutation of the reference
environment's reward callback and per-step objective dictionary are outside
this interface. Local tariff overrides apply for the current interval only.
Controlled EV windows that start inside a session require known action history
and fail at reset. The named API reports EV departure deficits per interval.

## Use the isolated solver

```python
import torch
from powerflow_torch_environment import Connection, ZBusSolver, compile_dss

network = compile_dss("path/to/Master.dss", base_kva=1000)
solver = ZBusSolver(network, [Connection("bus_002.1")], device="cpu")
power = torch.tensor([[[-25.0, -8.0]], [[10.0, 3.0]]], dtype=torch.float64)
result = solver.solve(power)
print(result.magnitude_pu, result.residual_pu, result.converged)
```

Supply kW and kvar per winding leg, positive for injection. The second node of
a connection defaults to ground. For delta connections, provide the second
phase node explicitly. Phasors use a final real/imaginary axis. Normalized
voltage uses each node's line-to-neutral base. There is one total network kVA
base, with no extra division by the number of phases.

The solver uses real tensors with an explicit real/imaginary axis by default.
The dense native complex representation can also be selected. The device
tests run when CUDA or XPU is available. Use FP64 for case34 and case123.

Run `python -m unittest discover -s tests`. Reference parity tests use the
upstream package and the existing data checkout. See
[solver validation](docs/solver-validation.md) for supported DSS components
and tolerances and [benchmarks](docs/benchmarks.md) for performance results.
