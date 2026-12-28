# Joint optical depth and amplitude coordinates

[Coordinate map](dynamics.py) · [Force](tangent.py) · [Driver](run_tangent.py) · [Checks](check_amplitude.py) · [Paired experiment](compare_amplitude.py)

## Why change the coordinates?

At high multipoles, much of the primary power scales as
$A_s\exp(-2\tau)$. A useful direction therefore has
$d\alpha \simeq 2d\tau$ for $\alpha=\ln(10^{10}A_s)$.
This is a statement about local geometry. Reionization, lensing and
the full likelihood still break the degeneracy. A fixed covariance
matrix can follow a straight direction near the reference point.
Independent logits bend that direction as $\tau$ moves into a tail.

## A reversible shear

The existing fixed matrix first maps $z$ to $q=Rz$.
For a bounded coordinate let $F_i(q_i)$ be the standard logistic
decode with reference value $c_i$ and local slope $s_i$,

$$
 F_i(q_i)=l_i+(u_i-l_i)\sigma(b_i+m_i q_i), \qquad
 F_i(0)=c_i,\qquad F'_i(0)=s_i.
$$

With --amplitude, set $v_i=q_i$ for every coordinate except the
log amplitude and take

$$
 v_\alpha=q_\alpha-\frac{2s_\tau}{s_\alpha}q_\tau
           +F_\alpha^{-1}\big[c_\alpha+2(F_\tau(q_\tau)-c_\tau)\big].
$$

Then decode $x_i=F_i(v_i)$ using the existing affine maps for normal
priors. The code checks that the argument of the inverse stays inside
the amplitude bounds for the whole optical-depth interval. Holding
$q_\alpha-2s_\tau q_\tau/s_\alpha=0$ follows a line of constant
$\alpha-2\tau$. The extra shift and its first derivative vanish at
the pilot. The pilot factorization can therefore be reused.

The map from $q$ to $v$ is triangular with ones on its diagonal.
Subtract the same shift to invert it. The transformed log density
keeps the original physical priors and adds $\sum_i\log F'_i(v_i)$
with the fixed $R$ term omitted. The force uses the vector-Jacobian
product of the coupled decode and the log determinant. Only the
proposal uses local spectra and SimAll secants. Each HMC endpoint
uses its own direct Boltzmann solve and the original SimAll lookup.
The optional conditional foreground update holds both coordinates
fixed. The independent CPU replay inverts the two logits using a
separate NumPy expression.

## Checks and matched endpoints

From research/planck with the HMC environment active, set PYTHONPATH
to include this directory, hmc and the project root. Use FP64.

~~~sh
python hmc/check_amplitude.py
JAX_PLATFORMS=cpu python hmc/compare_amplitude.py prepare chain \
  --data "$PLANCK_DATA" --out draws.npz
JAX_PLATFORMS=cuda,cpu python hmc/compare_amplitude.py direct draws.npz \
  --data "$PLANCK_DATA" --out endpoints.npz
python hmc/compare_amplitude.py report draws.npz \
  --results endpoints.npz --out paired.json
~~~

The first command checks the inverse, the full Jacobian, the high-ell
direction and the pullback against both automatic differentiation and
central differences. A CPU pilot using isolated CLASS and Cobaya
workers also tested checkpoint continuation after round four, reaching
six rounds with two chains. The [replay](reference/amplitude-replay.json)
reconstructed all 12 HMC decisions, all 12 foreground decisions and
14 sets of spectra. Both updates accepted 11 times. Dropping the
original lowE term at fixed endpoints changed two HMC decisions.
This exercise checks implementation and reversibility only.

The paired experiment samples rows with replacement from the first
512 rounds of the original four-chain run. The random seed is 145512.
Each of 64 trials uses four groups in order, namely $\tau<0.039$,
$0.048<\tau<0.059$, $\tau>0.070$ and an unrestricted sample.
For each row and fresh Gaussian momentum it generates both proposals
with the same five steps of length 0.285. All chain indices and
momenta are recorded. The jump statistic is
$\operatorname{mean}[\min(1,\exp(\Delta))((x'_i-x_i)/s_i)^2]$
where $\Delta$ includes the change in kinetic energy and coordinate
Jacobian. The optical depth scale is 0.0024.

The prepare step prints the statistic using only pilot spectra at
the start and end. The direct step recomputes the start and both
candidates with identical FP64 Kvaerno5 and moving radial settings.
Only the latter measures the actual acceptance probabilities.
These are conditional jumps from selected starts. The diagnostic
for posterior efficiency remains effective samples per wall second
over independent chains.
