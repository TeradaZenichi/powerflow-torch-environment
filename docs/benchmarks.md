# CPU benchmark

Run from the Torch checkout with the reference package installed.

```text
python -m benchmarks.throughput --reference-root .. --output results/throughput-split.json
python -m benchmarks.throughput --reference-root .. --cases mv_lv --start 15988 --warmup 16 --steps 96 --batches 1 8 64 256 1024 --output results/throughput-mv-lv-2023.json
python -m benchmarks.linear_maps --reference-root ..
```

The comparison uses PyTorch 2.15.0+cpu, FP64 and one Torch CPU thread.
Each Torch batch replicates the same chronological window and default
dispatch. OpenDSS runs one instance in-process. Both time compact full
environment transitions with pre-action and post-action power flows.
Actor inference, replay, learner updates, validation and GPU transfers
are outside this measurement. Setup and warm-up are excluded. The JSON
records topology compilation, data loading, factor setup, reset time,
per-step and per-component times, convergence, process working set,
accelerator peak allocated memory where available, and the initial
voltage difference. Component timings are collected in a separate
instrumented pass and do not sum to the uninstrumented step time.

## Short window

Sixteen steps after four warm-up steps. Values are transitions per second
except where noted. Nine batch sizes were exercised, from 1 through 1,024.

| Case | OpenDSS 1 | Torch 1 | Torch 64 | Torch 1,024 | Process MiB at 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| case5 | 1,422 | 192 | 7,848 | 17,475 | 297 |
| case13 | 815 | 145 | 5,642 | 10,960 | 325 |
| case34 | 150 | 76 | 1,448 | 2,141 | 364 |
| case123 | 27 | 28 | 819 | 825 | 489 |
| Switzerland MV/LV | 112 | 48 | 1,762 | 7,128 | 551 |

All timed Torch lanes completed each window. The short case123 run
peaked at 1,131 transitions/s at batch 256, illustrating that a larger
batch can reduce throughput. These short measurements vary with host
load and are not capacity bounds.

## Switzerland MV/LV, 96 measured steps

This 2023 window begins at absolute interval 15988. OpenDSS measured
181 transitions/s. Torch measured 50, 425, 1,962, 3,583 and 4,085
transitions/s at batches 1, 8, 64, 256 and 1,024, respectively. All
timed transitions converged. The initial voltage difference was
1.05e-6 pu. At batch 64 the mean batch latency was 32.6 ms and the
process working set was 486 MiB. The reported working set includes the
reference package, case data and both backends' setup, so it is not
Torch-only memory. The package also ran a short SAC integration test
with controlled P/Q and a node-cost reward. The throughput table above
does not estimate that end-to-end training speed.

## Representations and compilation

The dense split and native complex paths both passed the FP64 snapshot
gate. CSR had no consistent advantage in the isolated matrix test.
For case123 the reduced Y was 2.43% nonzero, while Z was effectively
dense. At batch 1,024, the median isolated matrix times were 45.8 ms
for split real, 39.3 ms for native complex and 240.1 ms for CSR in that
run. Smaller cases had different rankings. Split real is the default
because it avoids an accelerator dependency on native complex kernels.

The eager runtime requires no compiler. The optional Inductor test
could not run because MSVC `cl` was unavailable on the Windows host.
An `aot_eager` smoke run on eight case5 lanes completed, with 6.61 s
for the initial graph capture and 100% convergence over four timed
steps. This confirms the device functions can be captured. It does
not establish an optimization benefit.
The device timing and VRAM comparison remains open until a CUDA or XPU
installation is available.
