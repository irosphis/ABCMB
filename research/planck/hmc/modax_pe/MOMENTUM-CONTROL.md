# Estimating posterior means with the HMC random draws

[Reducer](momentum_control.py) · [Analytic check](test_momentum_control.py) ·
[Physical pilot kicks](PILOT-RESPONSE.md) · [Transition replay](replay_direct.py)

Each physical endpoint costs an ABCMB solve, including the rejected
ones. Each one-step pilot orbit also produces two random draws with
known conditional means. They can reduce the sampling error of a
posterior mean without changing the kernel, the likelihood or the
physical spectra. The estimator is a statistic of the trajectory.
Keep the original posterior draws for intervals, correlations, contours,
rank diagnostics and ESS.

## Construction

Let $X$ be the six physical coordinates before an orbit, $Y$ the
endpoint and $p$ the fresh independent standard normal momentum.
Given the current state and $p$, the exact Metropolis probability is
$a=\min(1,\exp(-\Delta H))$. Its Hamiltonian includes the original
SimAll score and all prior and sampling Jacobian terms. With the
independent acceptance key, $A$ is Bernoulli with mean $a$. The
conditional foreground move leaves the six coordinates unchanged, so
$X'=X+A(Y-X)$.

The one-step [rotation](pilot_kicks.py) has an additive
$\sin(t)p$ contribution in the active whitened position. Let $L$ be
the frozen lower triangular pilot map and $S$ the diagonal physical
scales. The amplitude shear has zero derivative at the fixed transform
center. Define $B=\sin(t)S_{1:6}L_{1:6,1:6}$, keeping only the first
six rows and columns of each matrix. The numerical estimator is

$$
 U = X + a(Y-X) - Bp_{1:6}.
$$

The linearization determines a **fixed control coefficient**. The
identity does not require linear dynamics or a Gaussian posterior.
The two subtractions from $X'$ are $D_A=(A-a)(Y-X)$ and
$D_p=Bp_{1:6}$. Conditioning first on the initial state and momentum
gives $E[D_A\mid X_{\rm full},p]=0$. Conditioning on the initial
state gives $E[D_p\mid X_{\rm full}]=0$. Consequently the expectation
matches the ordinary HMC estimate even for a discontinuous likelihood.
An initialization bias in the ordinary estimate would remain.

The two control terms are orthogonal at the same step and their sum
forms a martingale difference over steps. The covariance of the change
in an average of $N$ transitions can be estimated from

$$
 \widehat V_{\rm change} =
 \frac{1}{N^2}\sum_{t=1}^N
 \left[ BB^\top + a_t(1-a_t)(Y_t-X_t)(Y_t-X_t)^\top\right].
$$

This estimates uncertainty in the paired change. The variance of
$\overline U$ itself includes serial correlations. Estimate its MCSE
by the standard deviation across independent retained chain means,
divided by the square root of the chain count. Initial states and the
pilot are held fixed. A short chain, a shared random stream, a
position-dependent post-hoc coefficient or a momentum-dependent
selection of draws would compromise this interpretation.

## What to measure

Use the same burn-in as the raw analysis and **all** remaining
transitions. Report the ratio of raw to controlled chain-mean variance,
a paired percentile interval from 4,096 resamples of complete chain
IDs, and sensitivity to disjoint batches of 16, 32 and 96 transitions.
The interval is exploratory with 16 or 32 independent trajectories.
Adjacent batches can remain correlated. A ratio of four corresponds
to half the estimated standard error for this mean. There is no
general guarantee of a gain. The number of physical solutions, the
elapsed sampling time and the conventional ESS do not change.

The [analytic test](test_momentum_control.py) uses BlackJAX decisions
on a normal density with a factor of three above zero. It checks
the known mean $\sqrt{2/\pi}/2$ in that direction and zero in five
others. The proposal uses a quarter turn under the smooth reference.
The true target jump still enters the acceptance ratio. With an
exact Gaussian reference, unit acceptance and an affine observation,
the quarter-turn control recovers the mean on every step.

## Reproduce

The normal stream analysis writes mean-inputs.npz and mean-control.json
for a pilot-kick run. Existing audited trajectories can be processed
with the same command. The second invocation only needs NumPy and
the compact analysis files, including direct.json and direct.npz.

~~~bash
python -m modax_pe.momentum_control analysis --stream out/stream
python -m modax_pe.momentum_control analysis
~~~

The compact file saves the first pre-transition position after the
cut, the proposal coordinates, the first six unrotated momenta, the
fixed factor, and the logged acceptance information. Replay checks
each retained coordinate and each probability, including rejections.
The original stream audit checks the keys and Hamiltonians.

## Exploratory comparison and held-out check

The previous 16-chain runs motivated the construction. On the moving
FP64 affine pilot run (seed 453112), the chain-mean variance ratios
in input order were 2.26, 4.33, 4.20, 2.86, 2.03 and 3.42. The
32-round batch estimates were 3.58, 3.33, 3.42, 2.40, 2.13 and 3.20.
The two estimates need not agree with sixteen chains. For example,
the paired 95% interval for the log-amplitude ratio spans 0.71 to
5.43. The fixed and affine runs with this seed share randomness.

Keep the formula above unchanged for the 32-chain moving FP64 run
with seed 728391. Use this run as a check on new momenta and decisions.
The pilot and the CLASS inputs are reused. All 32-chain alternate
numerical targets with that seed share the same random draws and
cannot supply independent replications. Report all six parameters,
including any degradation. No controlled value enters the constraints
or posterior plots.
