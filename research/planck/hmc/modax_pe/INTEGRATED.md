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
