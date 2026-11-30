# Isolated solver validation

The solver partitions the passive nodal admittance into fixed source and
unknown voltage nodes. It precomputes the inverse reduced admittance and the
no-load solution in FP64. The batch fixed-point loop evaluates
`I = conjugate(S / V_leg)`, applies equal and opposite physical currents
at the two ends of each leg, and checks the nodal current mismatch. Per-node
voltage bases allow transformer-connected areas to share one power base.
Convergence and iteration counts are reported per scenario.

The compiler supports enabled fixed lines, transformers and shunt capacitors,
alongside one grounded ideal voltage source. Network wiring is represented
by DSS primitives, including winding phase displacement, fixed taps, shunts
and phase coupling. Explicit PQ legs can connect to ground or another node.
The supported nonlinear law is constant PQ. DSS topology files with native
loads or generators, automatic controls, open conductors or multiple
sources are rejected. Voltage-dependent DSS load fallback outside the
constant-PQ region is outside the model.

OpenDSS retains a small series impedance even in ideal mode. The Torch
boundary fixes its internal EMF, recovered from the compiled source
primitive and no-load terminal measurements. Small source voltage
differences when loaded are therefore expected.

## CPU results

Run from the Torch checkout with its DSS extra and the pinned OpenDSS
reference package installed:

```text
python -m benchmarks.validate --reference-root .. --output results/validation-split.json
```

Reference commit `0a229689685936bcdad491c09c68590068f312ce`. PyTorch
`2.15.0+cpu`, one Torch CPU thread, DSS C-API `0.14.5`. Each case has six
synthetic snapshots (idle, balanced demand where the feeder has all phases,
asymmetric demand, higher P/Q loading, distributed generation, reverse
flow) and six snapshots taken at reset and after executing a reference
step in three short windows. Delta legs appear in the synthetic stress
scenarios. The active MV/LV case uses the checked-in case inputs.

| Case | FP64 converged | Max voltage error (pu) | Max nodal residual (pu) | FP32 converged |
| --- | ---: | ---: | ---: | ---: |
| case5 | 12/12 | 7.73e-6 | 7.56e-15 | 12/12 |
| case13 | 12/12 | 3.84e-7 | 1.10e-15 | 12/12 |
| case34 | 12/12 | 7.63e-6 | 4.80e-11 | 0/12 |
| case123 | 12/12 | 7.77e-6 | 3.72e-11 | 0/12 |
| Switzerland MV/LV | 12/12 | 3.35e-6 | 5.54e-15 | 12/12 |

Across the FP64 run the maximum angle error was below 0.00088 degrees,
terminal power errors were below 0.0016 kW and 0.0010 kvar, current magnitude
error was below 0.0014 A, feeder exchange errors were below 0.00022 kW
and 0.00066 kvar, and VUF error was below 0.00033 percentage points.
Loss errors were below 0.00022 kW and 0.00066 kvar. The validation
script sets absolute limits for small flows, including tolerances for the
source model difference. It retains the 0.0001 pu requirement on voltage.

FP32 on case34 and case123 loses significant digits when evaluating
currents from nearly equal voltages across high-admittance short
sections. This affects KCL and branch measurements despite small voltage
magnitude errors. Use FP64 for these cases. Convergence and terminal
limits remain independent of the magnitude test.

CUDA and XPU were unavailable on the development installation.
