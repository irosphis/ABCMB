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
