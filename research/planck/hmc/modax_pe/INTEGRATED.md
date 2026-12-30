# A single device call for a physical score

The inputs are eight complete Planck positions, the packed CPU background
and recombination histories, and the existing shared projection geometry.
The producer can build one more independent group while the device works.
The new boundary in [score_pipeline.py](score_pipeline.py) encloses encoding,
four perturbation phases, the lensed projection and the Planck contraction.
Only angular spectra, mode status, component values, validity and the smooth
27-coordinate score need to cross the return boundary. Internal modax
kernels and dependencies between integration steps remain in place.
A single JAX call does not imply a single hardware kernel.

The value and dual paths are timed separately. The dual path combines
[the three ODE changes](ORDERING.md) with [merged time corrections](MOVING-SAVES.md).
The unmodified value path has no duplicate direction copies. Both paths
use the shared mixed-precision projection for this diagnostic. They are
distinct from the FP64 acceptance evaluator used in the production chains.

## Measurement

Use the locked CUDA environment in `cu13.txt` plus `disco-cu13.txt`. Run
in a fresh directory. Set `HMC` to this checkout's `research/planck/hmc`
directory, `BASE` to the extracted [paired control](DISCO.md),
`POSITIONS` to the same 384-row input file, `DATA` to the baseline R3 data
root and `UPSTREAM` to the clean ABCMB source for the suite. Keep the
usual device telemetry running for both workers.

```bash
export PYTHONPATH="$HMC/../../..:$HMC/..:$HMC"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.disco_inputs \
    "$BASE/out/forcesdouble" paired
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" pipeline "$POSITIONS" \
    4 0 6 single off off off off off bessel bounded panels response off float32 selected reduce integrated
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" disco paired
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.compare_pipeline \
    out "$BASE/out" comparison.json --modes single
```

The first physical call in each layout is recorded separately. The staged
and integrated ABCMB passes use the same parameters, CPU worker, grids and
arithmetic options. The comparison includes six synchronized warm groups
and startup and drain of the CPU queue. Arrays are persisted after the
timed section. The report checks every group against its saved reference,
including changes to the SimAll bin values and scaled gradient differences.
The non-smooth table contributes to the returned log density. Its optional
finite-bin kick is excluded from the smooth gradient timings.

The separate DISCO process runs on its native grid with unmodified modax.
It reads the original FP64 reionization midpoints and derivatives for
the same rows, on the same GPU allocation. Its timing excludes their
construction. For consistency with the earlier control, the first two
calls per path are excluded there. The time ratios measure throughput of
these specified workloads. They do not compare sampling efficiency,
identical physical models or identical error tolerances.

## Same-board result

[Numeric record](integrated-t4.json) · [Saved calls, input rows and checks](https://drive.google.com/file/d/15yfFTE3F0OknJ8KD2pr_5bkbsDCy8Bi3/view) ·
[Evaluated revision](https://github.com/irosphis/ABCMB/tree/ef4e6fe14c69e5cf5bfab562ee2e81da96511960)

One T4 executed both jobs in separate processes. For the mean of calls
three through six, the unit is **seconds per eight positions**. The
staged interval includes any CPU input wait. The integrated call keeps
the same host producer and gives a single return barrier for the device.
These 48 physical rows are identical across implementations.

| Work | Staged ABCMB | Integrated ABCMB | Conditional DISCO-EB | Best ABCMB / DISCO-EB |
| --- | ---: | ---: | ---: | ---: |
| Value | 0.44392 | 0.51848 | 0.11543 | 3.85 |
| Value and smooth gradient | 2.35100 | 2.30929 | 1.02753 | 2.25 |

The joint time fell by 1.77% in this run. The value interval rose by
16.8%. Mean input wait for the value case grew from 0.07 to 33.84 ms,
and device time rose from 443.85 to 484.64 ms. With queue fill and drain
included over six groups, the staged and integrated elapsed times were
2.899 and 3.236 s for values and 15.191 and 14.535 s for gradients.
One run with four steady intervals cannot establish a durable speedup.

### What accounts for the time gap?

| Stage | ABCMB value | DISCO value | ABCMB joint | DISCO joint |
| --- | ---: | ---: | ---: | ---: |
| Perturbation evolution | 0.19739 | 0.08449 | 1.57345 | 0.86188 |
| Lensed projection | 0.20824 | 0.01191 | 0.66995 | 0.11957 |
| Score | 0.02030 | 0.01880 | 0.03941 | 0.04583 |

The staged joint gap of 1.3235 s includes 0.7116 s of extra evolution,
0.5504 s of extra projection and 0.0679 s of transfers and remaining
work. The ABCMB score takes 0.0064 s less. In the value case projection
accounts for 0.1963 s of the 0.3285 s difference. This motivates
[phase-specific evolution](FOLLOWERS.md) and
[a fused lensing integral](../projection/LIMBER-SWEEP.md).
The native DISCO run uses 164 modes and 600 times. The ABCMB run uses
200 modes and 500 times. Different discretizations, thermal physics,
line-of-sight and lensing operators contribute to these measured gaps.

The first integrated calls cost 31.14 and 123.25 s after the corresponding
staged executions. ABCMB built the two sets of modax images in advance
(152.72 and 306.04 s). DISCO's first calls cost 28.34 and 1,131.01 s.
These figures have different cache states and are excluded from the
steady intervals. The board monitor peaked at 9,177 MiB during the
ABCMB process. It samples the whole device periodically.

### Numerical effects

Integrating the device calls left all lensed spectra, adaptive counters
and SimAll scores unchanged. The maximum component difference was
4.55e-13. The largest relative change in the scaled smooth cosmological
gradient was 3.83e-13. CPU Cobaya/clipy rescoring of all 288 rows agreed
within 5.46e-12 for each component.

Comparing mixed joint ABCMB against the moving FP64 ABCMB reference
instead gives a centered log-likelihood RMS of 0.0420 and median relative
smooth force difference of 0.0480. Against conditional DISCO the centered
RMS reaches 0.9785 and the SimAll score changes on 43 of 48 rows. The
production acceptance calculation stays on the independent FP64 ABCMB
path. None of these timings represents a Markov transition or an
effective sample.
