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

## T4 result

[Measured JSON](regimes-t4.json) · [Code at 3274165](https://github.com/irosphis/ABCMB/tree/3274165fed192a2379e161267ef3d6f4ac5dd778/research/planck/hmc/modax_pe)

The same T4 ran all eight combinations on 768 matched positions. Each
timing is a mean over 40 warm groups of 16. The second timing adds
projection, lensing and the Planck score. The separate CPU thermal
work averaged 0.774 s per group, which can overlap the GPU. Neither
timing includes HMC, startup, output or foreground sampling. Total
worker time including cold groups was 1,176.7 s with 9,225 MiB sampled
peak across all eight programs.

The last three columns compare each policy with ddd on all 768 rows.
RMS is the standard deviation of the change in log likelihood. The
lowE column counts changed SimAll scores. The last column gives the
largest absolute shift among the six reweighted means with its sign
and estimated Monte Carlo error in units of a posterior standard
deviation. This paired sensitivity test probes the visited region.

| ODE | ODE s | ODE + sky + score s | RMS | lowE | Largest shift |
|---|---:|---:|---:|---:|---|
| ddd | 0.9755 | 1.5500 | 0 | 0 | baseline |
| dds | 0.8667 | 1.4444 | 0.0000073 | 0 | log amplitude −0.0000018 ± 0.0000003 |
| dsd | 0.8005 | 1.3764 | 0.0010786 | 1 | τ +0.0000885 ± 0.0000356 |
| dss | 0.6896 | 1.2661 | 0.0010788 | 1 | τ +0.0000868 ± 0.0000356 |
| sdd | 0.6170 | 1.1926 | 0.0242959 | 10 | ωc −0.005514 ± 0.000884 |
| sds | 0.5093 | 1.0882 | 0.0242956 | 10 | ωc −0.005515 ± 0.000884 |
| ssd | 0.4413 | 1.0204 | 0.0240029 | 11 | ωc −0.005582 ± 0.000875 |
| sss | 0.3301 | 0.9053 | 0.0240028 | 11 | ωc −0.005584 ± 0.000875 |

Changing just the early system saves 0.3585 s, compared with 0.1750 s
for the fluid system and 0.1088 s for streaming. The magnitude of each
timing interaction is below 0.0022 s. The early state feeds every later
regime. Rounding it accounts for most of the observed change in scores.
Keeping that part in FP64 recovers most of the numerical agreement at
a cost of 0.361 s per group compared with sss.

A separate CPU process rescored 6,144 saved skies with Cobaya. The
maximum component disagreement was 6.83e−12 or less. This checks the
interface to shared likelihood code. It does not provide a second
implementation of clik. The ddd score also differs slightly from the
preceding compact-table replay in a separate process (centered RMS
7.35e−5, maximum 2.56e−4, zero SimAll changes). The cause remains open.
Use the within-run reference to isolate precision. Reweighting toward
the tighter CLASS control moves h by −0.0673 SD from ddd and by
−0.0694 SD from sss. That larger residual persists across precision
choices.

## Optional HMC trials

With the [frozen linear pilot](LINEAR-RESPONSE.md) and the
[common grid](COMMON-VALUE.md), add the following flags to the
response preset. Remove the last flag and its argument for the
double ODE control. Choose sss in place of dss for the faster trial.

~~~text
--chains 32 --blocks 48 --seed 728391 --wide-endpoint --pipeline-rounds apply
--linear-response --endpoint-sky ordered-combined --common-grid --single-tables
--phase-precision dss
~~~

Both trials evaluate a fresh physical spectrum for every orbital
candidate, with a fixed numerical policy for the entire chain. Each
uses the nominal value kernel in place of the derivative build. The
sss case skips the second compiler process. The analysis checks the
source digest, double image where required, group width and arithmetic
record. Each trial has a distinct source label and a diagnostic
watermark. The Metropolis decision corrects for the proposal at the
selected numerical target. It cannot correct a finite-precision
spectrum back to the moving FP64 target. Keep their draws separate.

Raw precision replay archives in the project Drive, with access
controlled by the owner

[Part 1 of 5](https://drive.google.com/file/d/1PIdsQegJPJdUjovFjsgERmlAdlTNB_M_/view) ·
[Part 2 of 5](https://drive.google.com/file/d/1lD0jFA58KB5xbzom1T4wiItxVPwhDfgM/view) ·
[Part 3 of 5](https://drive.google.com/file/d/1xyW9OEgpvEdSbB8AwdfvrK3KbX51rBFe/view) ·
[Part 4 of 5](https://drive.google.com/file/d/1eLLKcvN1RCNVLmrSra9DS1ck5udZisnE/view) ·
[Part 5 of 5](https://drive.google.com/file/d/1yVjZGU9g76PDDuLNwuD1M1_e77nbnP3q/view)
