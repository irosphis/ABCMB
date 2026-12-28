# Timing the perturbation hierarchy and its four tangents

[Measurements](evolution-t4.json) | [Runner](evolution.py) |
[Source revision](https://github.com/irosphis/ABCMB/commit/f989e20309a22fead257225b44469606b1504ca4) |
[Thread layout](../operator/device/THREAD.md) | [Method details](../operator/device/README.md)

For two simultaneous skies the fastest forward kernel took **0.386 s**.
The fastest differentiated kernel took **2.166 s** and used a different
integrator. The choice matters because our corrected HMC evaluates one
direct forward solve per proposed endpoint and builds the proposal force
separately.

## Matched measurements

The Tesla T4 had 15,360 MiB and driver 580.82.07. The process used JAX
0.8.1 with FP64 enabled. Every row reuses the same background and
transfer projection for each input. Each pair contains 400 trajectories
of 103 states, with 25 moments retained at each of 500 times. Each
timing is the median of four warm pairs after a separate first pair.
The first call includes compilation. These times cover the perturbation
kernel only. Differentiated calls also advance four physical directions.
Amplitude and tilt enter the subsequent angular spectra. The process
reported 4,824 MiB peak JAX allocation before the trajectory layout tests.

| Method | Forward first / warm (s) | Differentiated first / warm (s) | Max absolute Planck shift | Centered RMS against CLASS |
| --- | ---: | ---: | ---: | ---: |
| Kvaerno5 | 2.74 / 0.878 | 4.63 / 2.754 | 0 | 0.222 |
| + descending order | 1.77 / 0.810 | 4.22 / 2.520 | 0 | 0.222 |
| + aligned events | 1.79 / 0.706 | 5.16 / 2.202 | 0.00687 | 0.218 |
| + lane-local factors | 5.57 / 0.648 | 9.62 / 2.166 | 0.00687 | 0.218 |
| Rodas5P, descending | 2.31 / 0.544 | 12.19 / 5.572 | 0.15319 | 0.271 |
| + aligned events | 2.53 / 0.488 | 12.48 / 4.992 | 0.15369 | 0.271 |
| + lane-local factors | 3.15 / 0.463 | 9.82 / 3.644 | 0.15369 | 0.271 |
| + early phase ceiling | 2.51 / 0.386 | 9.29 / 3.104 | 0.15395 | 0.271 |
| Aligned local Rodas5P, mixed PCR | 2.50 / 0.434 | 9.01 / 3.584 | 0.15358 | 0.271 |
| Aligned local Rodas5P, FP32 PCR | 2.29 / 0.414 | 8.30 / 3.524 | 0.15304 | 0.271 |

The last two rows use the ordinary step ceiling. The shifts use full
Plik TTTEEE, Commander TT and discrete SimAll EE without reconstruction,
relative to the first row. No SimAll value changed at these ten positions.
The CLASS column removes one constant log likelihood offset. It uses the
same ten inputs and foregrounds. The individual positions are correlated.
A smaller centered error on this sample can also arise from cancellation
between perturbation errors and errors elsewhere in the pipeline.

## Separating layout, numerical method and differentiation

Reordering preserved all saved histories and status words. Moving the
PCR factors and low-rank corrections to lane-local storage preserved
them for both event-aligned methods in both passes. Changing the
integrator or step control can change the likelihood. In particular
the aligned Rodas controller took 1,045,238 trials, including 5.70%
rejections. The phase-dependent ceiling reduced this to 878,177
trials with 7.62% rejections. The maximum additional likelihood shift
was 0.00138 relative to the same Rodas5P kernel without the limiter.

For the aligned lane-local Rodas5P control, barriers and clock64
readings apportioned the aggregate block cycles as follows. The
instrumented and plain kernels agreed with XLA on the saved histories
and status words. The metered to plain median time ratios were
1.002 and 0.987.

| Work inside the block | Forward | Differentiated |
| --- | ---: | ---: |
| Initial assembly | 16.1% | 5.4% |
| Factorization | 12.0% | 1.7% |
| Partial time derivative | 5.5% | 13.7% |
| Stage assembly and state updates | 39.6% | 22.0% |
| Primal field and solves | 19.0% | 2.5% |
| Tangent fields | 0 | 48.0% |
| Tangent solves | 0 | 4.6% |
| Controller and dense output | 7.8% | 2.0% |

The meter partitions cycles spent in resident blocks. Concurrent blocks
can overlap. These shares cannot be interpreted as wall-clock savings.
The plain kernel needed 160 registers per thread and 16,264 shared bytes
per block. Four tangents raised that to 253 registers and 31,840 bytes.
This reduces the room for concurrent blocks.

Rodas5P reuses one implicit factorization, but differentiating an
internal stage requires both the field derivative at the stage time
and the response of the original implicit matrix to a parameter change.
An eight-stage step uses fifteen such directional field evaluations
per parameter in addition to the mixed time derivative. Thus changing
the solve precision alone addresses a small part of tangent time.

## Gradient check and reproduction

At the first sky the largest absolute discrepancy between the six
scaled smooth derivatives and central differences at the smallest
radius (0.04 scale units) was 0.00685 for baseline Kvaerno5, 0.000427
after event alignment, 0.000465 for aligned Rodas5P and 0.000419 with
the phase ceiling. Each displaced point selected its own integration
mesh. All three radii, individual errors, scales and discrete lowE
jumps are recorded in the measurements. A plateau in these differences
can include discretization and the derivative convention of the
adaptive mesh. The same comparison cannot certify lowE smoothness.

Follow [WORKLOAD.md](WORKLOAD.md) for the raw run and CPU evaluation.
The following command joins timings to scores and checks their identity.

```bash
python hmc/forward/timing_report.py results/evolution results/evolution.json \
  --out results/evolution-t4.json
```

For a separate time-resolution comparison pass `--refine` to
`evolution.py`. It adds the aligned methods at refinement levels
1 and 2. The sampler accepts `--ode-refinement` with the same levels.
Each level halves the ceiling starting at 0.03, divides the existing
absolute and relative tolerances by five, and doubles the trial budget.
The first trial is capped too. This experiment keeps the same equations,
events, background interpolation table, initial conditions and saved times.
It cannot measure convergence of the other grids.
