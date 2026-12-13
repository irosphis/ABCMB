# Linear implicit stages, Jacobian compression, and batching in ABCMB

## 1. Scope

The baseline is [irosphis/ABCMB at 0f86ca9](https://github.com/irosphis/ABCMB/commit/0f86ca9b3ccd3b1509bbbca08c69c78bc9bb03ca). We retain the default `fixediter_kvaerno5` solver, FP64 arithmetic, structured inverse, tolerances, and grids. The experimental options in `abcmb/utils/fixediter_kvaerno5.py` and `abcmb/perturbations.py` are off by default. The linear and compressed paths reject species outside the set of known linear scalar species. The sampler passes the initial cosmologies of the first two chains to the existing `prepare_jit` function, or one point for a single chain. Extended models require a new check of whether these reference points cover the relevant cases.

At fixed wavenumber, cosmology, background, time, and approximation regime, the perturbations obey

$$
y'=F(t,y)=A(t)y,\qquad t=\ln a.
$$

Linearity holds only in the perturbation vector. The background, recombination history, and $A$ still depend on the cosmological parameters. The implementation excludes nonlinear equations and affine equations with a nonzero independent source.

## 2. Implicit integration

Kvaerno5 has one explicit starting stage and six implicit stages. Define

$$
p_i=y_n+h\sum_{j<i}a_{ij} f_j,\quad g=\gamma h,\quad A_i=A(t_n+c_i h),\quad M_i=I-gA_i .
$$

The stage equation $f_i=F(t_i,p_i+g f_i)$ is equivalent to $M_i f_i=A_i p_i$. The final two nodes coincide in time in Diffrax 0.7.1, so we can construct the matrices for five distinct times in parallel. Each $p_i$ still depends on earlier stages. Matrices at different times generally require different exact inverses.

- **chord** uses the baseline formula. It forms $M_1^{-1}$ once per step and evaluates the original equations in six chord iterations per implicit stage.
- **matrix** retains the predictor, six iterations, final correction, error controller, and preconditioner. It replaces repeated evaluations of $F(t_i,z)$ with $A_i z$. Only the preconditioner retains the original `stop_gradient`. Automatic differentiation includes the right-hand side matrices.
- **direct** computes five structured inverses in parallel. It sets $u=M_i^{-1}A_i p_i$ and applies one residual correction using the original equations,

$$
d_i=M_i^{-1}[u-F(t_i,p_i+gu)],\qquad f_i=u-d_i.
$$

The error estimate combines the original embedded truncation error with $|g d_i|$ at its original weight. Changing the iteration error estimate can change the adaptive step sequence. JAX forward-mode differentiation includes the parameter dependence of both the matrices and their inverses. Algebraic equivalence does not imply bitwise agreement with six iterations in finite precision.

On a small grid, we compare Jacobian-vector products (JVPs) in six directions with the baseline and with central differences at two step sizes. The default test uses 19 wavenumbers and ℓ = 2…64. It checks the implementation. Approximation switches and discretization can affect absolute gradient accuracy, and some discrepancies between baseline derivatives and central differences remain unexplained.

## 3. Jacobian compression

We reuse the coloring seeds and optimization barrier from the earlier experiment. Low multipoles and other core columns receive distinct colors. The tridiagonal tails at ℓ ≥ 3 in six multipole hierarchies reuse three colors. The allowed coupling mask $P$ and seed matrix $S$ must satisfy

$$
 \operatorname{supp}(J)\subset P,\qquad (PS)_{ic}\leq1,\qquad
 J_{ij}= P_{ij}(JS)_{i,c(j)} .
$$

Compression reduces the number of state derivative directions from 103 to 28. We then reconstruct the 103×103 matrix. A preliminary check compares the mask with the uncompressed Jacobian. Constant folding in JAX 0.8.1 affected the photon hierarchy under nested `vmap`, so we isolate the seeds with an optimization barrier and check both mapping orders independently. The runtime check for cross-block couplings cannot detect unknown couplings that the mask has already zeroed out. Validate new species or equations against the full Jacobian first.

## 4. Parallel scheduling

A single `vmap` over all wavenumbers makes faster modes wait for the slowest adaptive solve. We use `lax.map` to schedule 6 equal blocks sequentially. Within each block, we parallelize over 101 wavenumbers and multiple cosmologies. We repeat the final wavenumber 5 times to pad the last block and remove those entries before spectrum integration. All 601 original modes retain their order. The compiler can reuse one block solver without unrolling the blocks in Python inside the outer JIT.

The CPU diagnostic samples every 10th grid index. We multiply the maximum sampled number of attempted steps in each block by its width and sum over blocks to estimate parallel work,

$$
W=\sum_b w_b\max_{k\in b\ \text{sampled}} N_k .
$$

This estimate omits unsampled wavenumbers, variation across cosmologies, kernel launch overhead, and memory bandwidth. GPU speedup requires a separate measurement.

## 5. Sampling transitions and timing

We use the existing two-chain blocked random-walk Metropolis–Hastings sampler. In each round, each chain makes one six-dimensional Gaussian cosmology proposal and four 21-dimensional Gaussian nuisance proposals. For a symmetric proposal, the acceptance probability is

$$
\alpha=\min(1,\exp[\log p(x')-\log p(x)]) .
$$

BlackJAX 1.3 `static_binomial_sampling` makes each acceptance decision. The acceptance ratio includes all likelihood components and priors, with the original discrete SimAll EE lookup. It requires no lowE derivative. Only an accepted cosmology proposal replaces a chain's cached spectra. Nuisance updates reuse those spectra. Rejections retain the previous position, log density components, and spectra.

The seed is 20261204. Each proposal and decision gets a separate subkey, split again into independent keys per chain. Initialization uses the same compiled function to compute the initial spectra, skips nuisance updates, and consumes no sampling random numbers. The first block includes initialization and one transition. Each of the next two blocks contains two transitions. The Python loop compiles a single round with `jax.jit` and avoids forced synchronization between rounds. The `scan` version compiles two spectrum calculations and state updates together. We synchronize with `jax.block_until_ready`. Block timings exclude model construction, preparation, installation, data loading, disk writes, and independent replay. We record device placement for all returned arrays, compilation events, cache counts, and GPU memory once per second. Sampling can miss transient memory peaks.

The model is flat ΛCDM with one massive neutrino of 0.06 eV, Neff = 3.046, YHe = 0.2454006, TCMB = 2.7255 K, direct inputs h and τ, and a primordial pivot of 0.05 Mpc⁻¹. RSA and CMB lensing are on. Nonlinear corrections are off. We use Plik TTTEEE, Commander TT, and SimAll EE from the 2018 baseline R3.00 release without a lensing reconstruction likelihood. See `target.py` and `nuisance.json` for parameter order, priors, calibration, the joint SZ prior, and proposal scales. CPU replay uses the same clipy data and stored GPU spectra to check decisions and caching. Independent theory validation would require CAMB or CLASS.

## 6. Fixed joint proposals for nuisance parameters

To isolate the cost of nuisance updates, we use the initial cosmology and lensed spectra of the first chain in `out/scan_0.npz`. We access the pinned clipy implementation's internal Plik data vector only when constructing the proposal matrix. Let $m(\eta)$ denote the foreground and calibration model and $C^{-1}$ the inverse covariance. JAX forward-mode differentiation gives the Jacobian $J$ with respect to the 21 nuisance parameters. We compare the raw quadratic form with the public interface before computing

$$
F=J^\mathsf{T} C^{-1} J+\mathrm{diag}(s_i^{-2})+q q^\mathsf{T},
\qquad F=LL^\mathsf{T}.
$$

For Gaussian priors, $s_i$ is the actual standard deviation. For uniform priors, we use the interval width divided by $\sqrt{12}$. The vector $q$ contains the coefficients of the standardized linear combination in the joint SZ prior. Uniform terms regularize only the proposal matrix. The target retains the original uniform priors. The Plik model depends on the spectra. We compute $F$ once at the reference point and freeze it throughout sampling so the proposal density ratio cancels.

Using the same standard Gaussian draws $z$, we propose $\eta'=\eta+Bz$ with three choices of $B$.

- **original** uses the diagonal matrix $D$ of the original proposal scales.
- **rescaled** uses $B=2.38D/\sqrt{\mathrm{tr}(D^\mathsf{T}FD)}$.
- **correlated** uses $B=(2.38/\sqrt{21})L^{-\mathsf{T}}$.

The last two have the same expected squared proposal distance $\mathbb E\|Bz\|_F^2=2.38^2$, which isolates the effect of direction at a fixed overall scale. All three proposals are symmetric. Out-of-bounds proposals are rejected immediately. The acceptance test inside the bounds uses the full likelihood including the original lowE and all original priors. The standardized mean squared jump distance is $\operatorname{mean}[(\eta_{t+1}-\eta_t)^\mathsf{T}F(\eta_{t+1}-\eta_t)]$. Rejections contribute zero. This measures local movement. Between-chain diagnostics remain necessary.

`conditional.py` fixes one actual cosmology and runs 4 parallel CPU chains per method, with 4096 proposals per chain and the first 1024 discarded. Chains start at the same point and use independent random numbers. Methods share the same noise. We report the larger of rank-normalized and folded split R̂, rank-normalized bulk ESS, and the smaller ESS of the two 5% tail indicators. We use the initial positive monotone sequence estimator for integrated autocorrelation time. See `fast_compare.py` and [Vehtari et al. 2021](https://arxiv.org/abs/1903.08008). A common starting point can hide unexplored modes. These results do not estimate ESS for the joint 27-dimensional posterior.

`sample.py` loads the matrix via `--nuisance-map`. A frozen matrix keeps proposals symmetric as cosmology varies. The independent `check_sampler.py` runs the modified full `scan` on CPU. Each round, it checks that the cosmology proposals exactly match the saved GPU spectra and recomputes every prior, likelihood, decision, and final position. If proposal sequences diverge, the comparison covers only preceding rounds. The original GPU control retains its proposal kernel.

## 7. Differentiating the start of the uniform time grid

The background code interpolates to find $t_0=\ln a$ such that $aH\tau_c=0.008$. The perturbation table uses $t_j=(1-j/(N-1))t_0$. For a discretized output $C$, the chain rule gives

$$
\frac{d C}{d\theta}=\left.\frac{\partial C}{\partial\theta}\right|_{t_j}
+\sum_{j=0}^{N-1}\frac{\partial C}{\partial t_j}
  \left(1-\frac{j}{N-1}\right)\frac{dt_0}{d\theta}.
$$

The original code applies `stop_gradient` to the interpolation result to suppress grid jitter, dropping the second term. In a separate process, we recomputed the interpolation as $u$ and constructed the forward identity $t_0+u-\mathrm{stop\_gradient}(u)$, evaluating the difference $u-\mathrm{stop\_gradient}(u)$ first. A second implementation, `differentiate_transfer_start`, directly controls whether the background code stops the derivative. Both preserve the grid nodes, candidate spectra, and acceptance kernel.

We compare JVPs with the switch off and on against identical central-difference spectra at two step sizes. Closer agreement with finite differences of the discrete program does not establish a more accurate derivative of the continuous equations. Grid motion can carry numerical error. Before using these derivatives for HMC, increase grid density and spectrum accuracy, test likelihood gradients at multiple points, and retain a valid treatment of nonsmooth terms.
