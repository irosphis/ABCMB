# Choose perturbation precision at a physical event

[Dispatch](phase_precision.py) · [Evolution](evolution.py) · [Worker](regime_endpoints.py) · [Attribution](regime_report.py) · [Checks](test_phase_precision.py)

With [compact radial storage](../projection/COMMON-GRID.md), evolution
takes about 63% of the measured time for one sky calculation including
Planck. A single precision flag for the whole solver confounds numerical
sensitivity in very different systems. The experiment here binds a
kernel separately at each existing physical boundary while keeping
thermal histories and the output map fixed.

## Partition

The four chronological intervals are start to UFA, UFA to the massive
neutrino fluid switch, fluid to RSA, and RSA to today. As in the original
ABI, the first two use the same compiled early system. Their right-hand
sides remain distinct through the physical phase input. Late switches
that never occur on a wave have zero-length intervals. The original
sampled first-hit RSA rule and continuous UFA and fluid coordinates are
unchanged.

Three letters select the arithmetic of the early, fluid and streaming
kernels, respectively. **d** binds the independently compiled FP64
modax image. **s** selects the [single-precision solver](FP32.md)
including FP32 factors and safe quotient evaluation. In the sds case
both early intervals and the final streaming interval use FP32. The
middle fluid interval uses FP64. All eight combinations carry states,
event coordinates, saved sources and background tables across intervals
in FP64. A cast to FP64 preserves the rounded endpoint of a single
interval. It cannot recover the low bits already lost there.

This uses the static branches of the existing four-interval JAX scan.
The dispatch does not select a precision based on intermediate
solutions. Each physical history is computed once per arithmetic
variant. There is no sharing of perturbations between variants or
between different cosmologies. A compiler process builds the FP64
images while the main process prepares the model with modax in
single-precision mode. The host retains ownership of both sets of
CUDA modules. The nominal step ceiling, tolerances, 200 wave modes and
500 output times are unchanged.

## Matched measurement

Load 48 groups of 16 archived physical positions from
[the wide run](WIDE-ENDPOINTS.md). The three-family grid, compact
radial table, two FP32 radial products, native long waves, FP64
lensing, likelihood and priors are the same for every case. Use
the [common replay](../projection/COMMON-GRID.md) to check whether ddd
reproduces the isolated FP64 control with compact tables. The original
SimAll table enters every score. A failure in the ODE or any saved
observable stops the worker and cannot be counted as a fast result.

The eight configurations follow a balanced Latin square. In each
complete cycle every configuration has each launch rank once and
precedes any other configuration four times. Discard the first eight
groups from timing to leave five complete cycles. Numerical comparisons
use every position. The report checks all 500 saves for every wave and
records accepted and rejected attempts by interval, synchronized kernel
times, projection with score, board memory, and differences in spectra,
likelihoods and paired reweighted posterior means. Effects on samples
are separate from these frozen-input comparisons.

For each subset $S$ of the three systems let $f(S)$ be the time or the
log likelihood when precisely these systems use single precision. Compute

$$
  D(S) = f(S) - \sum_{T\subsetneq S} D(T), \quad D(\varnothing)=f(\varnothing).
$$

For instance, $D(\{1,2\})=f(\{1,2\})-f(\{1\})-f(\{2\})+f(\varnothing)$.
A nonzero interaction can arise because a later solver adapts its
steps to a differently rounded starting state, or because the
likelihood is nonlinear. The decomposition is exact pointwise. RMS
values of its separate terms need not add. Small timing interactions
can also reflect device variation.

## Reproduction

Use the [physical environment](RUN.md) and the matched source positions.
Set BASE and TIGHT to the reference directories and GRID to the unpacked
common replay containing its out directory. Use a fresh working directory
and the usual board monitor.

~~~bash
export XLA_CLIENT_MEM_FRACTION=0.90
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" regimes "$POSITIONS"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.regime_report \
  out "$BASE/paired" "$TIGHT/tight" "$GRID/out" comparison.json
~~~

The default HMC presets keep their original integration precision.
An alternate value calculation changes the discretized Metropolis
target. Successful compilation alone cannot validate it for sampling.
