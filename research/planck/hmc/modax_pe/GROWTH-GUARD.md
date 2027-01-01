# Early integration and direct five-field observations

[Physical error budget](EVOLUTION-BUDGET.md) · [Interval rule](growth_guard.py) · [Paired experiment](growth_replay.py) · [Observation algebra](PHYSICAL-SAVES.md)

The source-weighted 164-mode grid attempts about 248 steps in the
first interval, out of 456 total. At the two-by-two replay settings,
the unrestricted prefix experiment changed the total log likelihood
by as much as 10.8 when combined with the source metric. One reason
to limit early steps is the small amplitude of the growing mode.
An absolute error test may accept relatively large errors that then
propagate to the last-scattering surface.

## Growth and free streaming

Let $x=\log a$. In the regular adiabatic initial conditions, several
low moments grow approximately as $a^b$. For the scalar equation
$y'=b y$ with a prime denoting $d/dx$, the transformed Rodas5P stages
at $z=b h$ satisfy

$$
 k_i=\frac{z u_i+\sum_{j<i} C_{ij}k_j}{1/\gamma-z}.
$$

Start at $u_1=1$, use $u_i=1+\sum_{j<i}A_{ij}k_j$ through stage
six and add the final three increments successively. This gives
the numerical amplification $R(z)$. Over an illustrative 14 e-folds,
$14|\log R(bh)-bh|/h$ at $h=0.12$ is $7.3\times10^{-8}$,
$1.45\times10^{-6}$ and $1.26\times10^{-5}$ for $b=2,3,4$.
This scalar calculation motivates a finite cap. It provides no
error bound on the coupled stiff hierarchy, its event switches,
single-precision arithmetic or the likelihood.

Free streaming supplies a second scale. At early times,
$d\tau/da \leq 1/H_r$ in the standard radiation and matter
background. Choose $H_r=2.0\times10^{-6}\ {\rm Mpc}^{-1}$ as
a conservative numerical scale for the fixed radiation content.
For a positive trial step the extra phase satisfies
$k\Delta\tau \leq k a(\exp(h)-1)/H_r$.
For an interval with first clipped save at $x_1$ use

$$
 h_{\rm cap}=\max\left(0.03,\min\left(0.12,\ x_1-x,\
 \frac{0.24H_r}{a k}\right)\right).
$$

Any enlarged step has $k\Delta\tau \leq
0.24(\exp(0.12)-1)/0.12 < 0.256$. The solver takes the smaller of
this cap and its own proposed step and still checks local error.
Only the two pre-fluid intervals can use the enlarged cap. When the
first physical observation is already in the past the first clipped
save coincides with the interval start. Then the usual 0.03 cap
applies. This construction is tied to the current background and
choice of independent variable.

## A second independent change

The dense-output observer evaluates $(A,B,C,P,\delta_m)$ in
the CUDA interval kernel. The 34 background coefficients per
observation time are shared across modes. Their computation and
packing count toward ODE time. At 16 positions, 164 modes and
500 physical observations, each FP64 history at the solver boundary
occupies 262.4 MB for 25 fields or 52.48 MB for five. FP32 in a
stage and FP64 on the boundary have different rounding behavior.
Changing generated code may also change the adaptive path. The
full spectrum, score and counters are retained for every arm.

Run `suite.sh` in a new output directory with the same inputs as
the [fixed-position comparisons](RUN.md#compact-projection-profiles)
and `--growth-replay`. This generates a local reversible overlay
of the pinned modax kernel and runs four arms in balanced order.
Do not load cached CUDA images from an unmodified kernel.

| Arm | Step ceiling | Saved fields |
|---|---|---:|
| weighted164 | ordinary | 25 |
| guarded164 | growth and phase | 25 |
| direct164 | ordinary | 5 |
| combined164 | growth and phase | 5 |

The experiment uses the same Planck data, original SimAll bins,
ABCMB KSets, source weights, initial conditions and optical
quadrature for all four arms. It only tests forward values.


## Reproducing the first compiler failure

On T4, revision `ecb53301f808340d8794ed25e57d0bf746929128`
completed the first weighted control group. Compilation of the
first guarded system then stopped in the Numba CUDA MLIR backend.
The experiment produced no timing comparison. Running with
`NUMBA_CUDA_MLIR_ICE_FULL_TB=1` while targeting SM75 reproduced
an unsupported built-in minimum with three FP32 arguments in
`mlir_lowering.py`. Lowering the same finite-input minimum as two
binary minimum instructions avoids that signature. The regression
test checks the generated source. Only the early reader receives a
guard specialization, so the other two compiled systems can be
shared by both ceiling choices.


## Fixed-position result on T4

[Four-arm record](growth-t4.json) · [Audit code](optics_record.py) ·
[Launch a chain](RUN.md#selectable-32-chain-settings)

At commit `17011da1801919ff5f0f1af561de01a97b9aba9d`, all four
arms ran on the same Tesla T4 with JAX 0.8.1. We evaluated all
1,152 previously sampled positions at each setting. Each warm
timing covers a group of 16 positions after discarding 12 of 72
groups. Each arm appeared 15 times in each launch position over
the last 60 groups. Times are synchronized means. The last column
is the standard deviation of the total log likelihood difference
to the [tighter CLASS calculation](PRIMARY-REPLAY.md), including
the original lowE table. Score comparisons include the first
12 groups.

| Setting | ODE (ms) | Projection and score (ms) | Sum (ms) | Centered RMS to CLASS |
|---|---:|---:|---:|---:|
| weighted164 | 253.24 | 90.03 | 343.28 | 0.05213 |
| guarded164 | 196.34 | 91.85 | 288.19 | 0.07135 |
| direct164 | 229.05 | 74.51 | 303.56 | 0.05213 |
| combined164 | 173.06 | 73.83 | 246.89 | 0.07135 |

The combined path won 60 of 60 paired groups. Its throughput
increased 39.0% and elapsed device time decreased 28.1%.
The early cap reduced the first interval from 248.48 to 154.84
trials per mode. Total attempts fell from 455.61 to 361.97.
The observer alone preserved the aggregate trial and rejection
counts at each cap. It reduced the history written per batch by
209.92 MB, and reduced elapsed time both inside the ODE stage and
in the consumer.

The [conditional DISCO-CMB run](DISCO.md) on a different T4 used
110.62 ms for the ODE and 46.88 ms for projection and score. The
ratio for the sum decreased from 2.18 to 1.57. The remaining
89.39 ms comprises 62.44 ms of ODE work and 26.95 ms of projection
and scoring. DISCO received the ABCMB reionization midpoint.
The models and quadratures differ. These numbers omit the shared
ABCMB host producer (warm median 379.83 ms), data transfer, sampler
operations and cold setup. The host was overlapped with four
device variants in this measurement. It may limit a single-arm
sampler.

### Size of the numerical change

Relative to weighted164, the new score changed by +0.00910 on
average, with centered RMS 0.02439 and maximum absolute difference
0.09999. Four of 1,152 rows changed their SimAll value. With the
cap alone the centered RMS was 0.02439. With the observer alone
it was 0.000144. The cap accounts for nearly all the change in
this comparison. The largest absolute changes in lensed TT, TE
and EE $D_\ell$ were 0.1120, 0.01143 and 0.00251 $\mu K^2$.
Absolute TE differences remain interpretable near a sign change.

| Parameter | weighted164 to combined164 | combined164 to tighter CLASS |
|---|---:|---:|
| $\omega_b$ | +0.00367 ± 0.00072 | −0.00211 ± 0.00205 |
| $\omega_c$ | +0.00225 ± 0.00080 | −0.00026 ± 0.00241 |
| $h$ | +0.00081 ± 0.00079 | −0.00319 ± 0.00237 |
| $\tau$ | +0.00047 ± 0.00071 | −0.00795 ± 0.00228 |
| $\ln(10^{10} A_s)$ | +0.00029 ± 0.00072 | −0.00303 ± 0.00215 |
| $n_s$ | −0.00147 ± 0.00076 | +0.00112 ± 0.00229 |

Entries estimate the destination minus source mean in posterior
standard deviations by paired reweighting. Errors reflect finite
chains. The result is conditional on this ensemble and only tests
the region it covers. The tighter CLASS target differs most in
optical depth. Its largest absolute log likelihood difference to
combined164 is 0.31142. An independent tightened posterior would
provide a stronger test. A separate CPU Cobaya process rescored all
4,608 rows, with largest absolute component error below
$7.8 \times 10^{-12}$. This interface check also uses clipy.

### Setup and provenance

The job ran for 539.08 s. Model, thermal and radial setup took
10.39, 64.93 and 52.45 s. The sampled board peak was 4,849 MiB
and the JAX high-water mark was 2,946,716,928 bytes. CPU cross
compilation of the eight SM75 images took a summed 1,123.48 s
outside the T4 program. Six images were reused. The two guarded
early specializations were recompiled on the T4. The first combined
ODE and projection calls took 104.47 and 18.54 s inside the job.
The cold-cache cost and setup differ for a single setting.

### Reproduction files

[Part 1](https://drive.google.com/file/d/15nh1mHNY320f4wz70BppCUybQVAa7FVr/view) · [Part 2](https://drive.google.com/file/d/1NkB7INhxJAmpiUbqvmmIzBg-frv-9TZi/view) · [Part 3](https://drive.google.com/file/d/1bDQaO8-2e-DwB5TZZU87UTl1JQ-XP_lb/view) · [Part 4](https://drive.google.com/file/d/1fAOqjIsIlbpuTrILk2OV4je83a16-8NN/view)

The owner's Drive access is required. Extract all four parts into
one directory, then run `sha256sum -c MANIFEST.sha256`. From the
analysis checkout, with `research/planck/hmc` on `PYTHONPATH`,
run the following to verify the summary. The data files contain
physical rows and outputs. Download the ESA likelihood separately.

~~~bash
python -m modax_pe.optics_record local.json "$EXTRACTED"
cmp local.json "$HMC/modax_pe/growth-t4.json"
~~~
