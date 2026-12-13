# Planck HMC with direct differentiation

[Run instructions](README.md) · [Numerical results](RESULTS.md)

## Target and parameters

This experiment uses the [block solver on the research branch](../schur/RESULTS.md) and the [shared priors and likelihoods](../target.py). The six inputs to flat ΛCDM are $\omega_b,\omega_c,h,\tau,\ln(10^{10}A_s),n_s$. We fix $T_{\rm CMB}=2.7255$ K, $N_{\rm eff}=3.046$, one massive neutrino of 0.06 eV, $T_\nu/T_{\rm CMB}=0.71611$, and $Y_{\rm He}=0.2454006$. HyRex computes the recombination history. LINX is inactive. The power-law primordial spectrum has a pivot wavenumber of 0.05 Mpc⁻¹. RSA and CMB lensing are on, and nonlinear corrections are off. We retain ABCMB's original radial functions and analytic JVPs and restore the parameter derivative of the start of the uniform time grid.

Each solve covers 601 wavenumbers in six groups of 101, discarding the final five padding entries. The maximum multipole is 2508. We pass clipy lensed $C_\ell$ in μK² in TT, EE, BB, TE order with padding from ℓ = 0. The likelihood uses full Planck 2018 Plik TTTEEE, Commander TT, and the original SimAll EE without lensing reconstruction. Only `target.py` adds the priors for the 21 nuisance parameters and the shared calibration prior, once each. The reference measurement uses a uniform prior on h. We did not reproduce the posterior from the original Planck chains or an independent clik run.

## Computing the force

Write the physical parameters as $x=(\theta,\eta)$, where $\eta$ denotes the nuisance parameters. Let $C(\theta)$ be the CMB spectra and $S(x,C)$ the sum of the Plik and Commander log likelihoods and the log prior. The force uses

$$
g_{\theta}=\partial_\theta S + (D_\theta C)^\top\partial_C S,\qquad
g_\eta=\partial_\eta S.
$$

[boltzmann.py](boltzmann.py) propagates tangents through each stage with JAX forward mode. In this model the primordial amplitude and tilt do not affect the background or transfer functions. The first two stages therefore propagate only four directions. The spectrum stage restores two zero tangents for the background and perturbations and passes all six parameter tangents to the power spectrum and lensing calculations. The code checks ABCMB's `spectrum_only_params` declaration. Changes to the physical equations require rechecking this assumption.

[score.py](score.py) uses reverse mode with respect to the spectra and 27 explicit inputs. JAX differentiates only the smooth terms and returns every component. A tensor contraction combines the spectrum derivatives with the likelihood gradient. Each HMC position update solves the equations directly, without a neural network. Explicit tangents let us compose these derivatives without reverse mode through the entire Boltzmann solver. Adaptive integration, table interpolation, and the solver's custom derivatives can all introduce discrepancies. Finite differences constrain only the tested points.

## Fixed mass matrix and coordinate transforms

For bounded variables $x_i\in(a_i,b_i)$, we use $x_i=a_i+(b_i-a_i)\,\sigma(c_i+s_i q_i)$. The intercept and slope map $q_i=0$ to the chosen center and set the local derivative equal to the original proposal scale. Parameters with Gaussian priors use affine transforms. At every position we add $J=\sum_i\log|dx_i/dq_i|$ to the log target and include its gradient in the force.

We compute spectra and tangents at two predetermined starts. Only when building the fixed metric, we use a local linear expansion of the spectra on either side of each point and estimate the negative Hessian by finite differences with step 0.002 in q space. We average the two matrices and symmetrize the result. Given the eigendecomposition $U\operatorname{diag}(\lambda_i)U^\top$, we use

$$
R=U\operatorname{diag}\left[(\max(\lambda_i,0)+0.35)^{-1/2}\right]U^\top,\qquad q=Rz.
$$

The regularization parameter 0.35 is fixed for this short experiment. We freeze the mass matrix before sampling, so $\log |\det R|$ cancels as a constant. Both HMC and random walk operate in z space. The random walk uses standard deviation 0.46 and proposes all 27 coordinates jointly. Earlier experiments used separate slow and fast blocks.

## Including discrete lowE in the acceptance probability

Let $B$ denote the original SimAll EE log likelihood. The lookup uses integer EE bins and retains the dependence of the bin choice on calibration. At position $z$, define

$$
\ell(z)=S(x,C)+B(x,C)+J(q),\qquad
G(z)=R^\top\left[\operatorname{diag}(dx/dq)\,g_x+\nabla_q J\right].
$$

[dynamics.py](dynamics.py) uses the generalized splitting integrator, Euclidean momentum update, and velocity Verlet coefficients from BlackJAX 1.3, refreshing the force explicitly with $G$. Initial momenta are independent standard normal draws. Each step applies a half momentum update, moves the position and recomputes the spectra, then completes the momentum update,

$$
p_{1/2}=p+\epsilon G(z)/2,\qquad
z'=z+\epsilon p_{1/2},\qquad
p'=p_{1/2}+\epsilon G(z')/2.
$$

We use two fixed steps of size 0.65. BlackJAX flips the final momentum. The acceptance test uses the full original target,

$$
\log\alpha=\min\{0,\ell(z')-\ell(z)+(\|p\|^2-\|p'\|^2)/2\}.
$$

Momentum translations at fixed position and position translations at fixed momentum preserve volume. The force depends only on position, and the step size and count are fixed. The palindromic composition with momentum reversal is therefore an involution. The full MH test satisfies detailed balance even when the force omits the discontinuous term. This argument requires deterministic evaluation, reversible updates, and a fixed metric. It does not extend automatically to adaptive trajectories or NUTS. Integration errors still affect acceptance, and numerical error in the target still affects inference.

HMC obtains both the forward spectra and force along the path with tangents. Rejection retains the previous value and force. Random walk uses forward solves alone. Each sampler uses its own evaluation path consistently, and we compare both at identical fixed starts. Each stage runs under JIT with two chains on the device. The outer Python loop synchronizes and records substep timings. The outer loop calls these stages separately for each round.

## Control experiments

1. [Kernel tests](check_hmc.py) compare against BlackJAX's built-in Verlet, check momentum reversal and volume preservation, and use a deliberately inexact force for a two-dimensional Gaussian with half-plane weights of 4 to 1. They also check the coordinate Jacobian and its derivative.
2. [Conditional sampling](conditional.py) fixes a cosmology and its full spectra from the preceding L4 run, updating only the 21 nuisance parameters. Both methods share the Plik Fisher matrix at that point and the local curvature of the priors and transforms. HMC uses four steps of size 0.37 per round. The random-walk standard deviation is $2.38/\sqrt{21}$. Four chains each run 4096 rounds and discard the first 1024. We use identical initial positions, independent random streams, rank-normalized split R̂, and bulk and tail ESS. This control measures likelihood and sampler behavior at fixed spectra. Cosmological ESS/s requires a joint run.
