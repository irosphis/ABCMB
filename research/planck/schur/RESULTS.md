# Block solves for multipole hierarchies in ABCMB

2026-12-13 · NVIDIA L4 23,034 MiB · Driver 580.82.07 · JAX 0.8.1 · FP64

**Warm runtime for two chains fell from 24.82 to 19.40 seconds per round**, saving 21.8% or 5.42 seconds. Cosmology proposal throughput rose by 28.0%. We recommend the JAX block solver on the research branch under the same physical assumptions. A separate experiment identified an interpolation issue in low-multipole polarization. GPU timings exclude that correction.

![Stage breakdown, isolated linear algebra, and full sampling times](timing.png)

## Full sampling loop


| Solver | Preparation (s) | First block (s) | XLA within first block (s) | Warm seconds/round | Cosmology proposals/min | Peak warm device memory (MiB) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped baseline | 87.6 | 347.8 | 272.4 | 24.82 | 4.84 | 1,382 | 534.7 |
| JAX block solver | 87.4 | 365.5 | 299.7 | 19.40 | 6.19 | 1,386 | 530.5 |

Including preparation and compilation, the five-round run saved only 4.2 seconds. Initial XLA compilation took an extra 27.3 seconds and peak device memory did not decrease. Longer jobs that reuse compiled code should benefit most.

We ran both versions on the same L4, the block solver first and the baseline second, with separate processes and caches. The first block included initialization, the first round, and XLA compilation. The next two synchronized blocks each contained two rounds. The baseline took 24.80 and 24.84 seconds per round, and the block solver took 19.38 and 19.41. No warm block recompiled. Totals include preparation and all three blocks, excluding installation, data loading, model construction, disk writes, and replay. Whole-device `nvidia-smi` readings at one-second intervals can miss transient peaks. We ran each configuration once, leaving run-to-run variability unknown.

The [research baseline at 1af0fcd](https://github.com/irosphis/ABCMB/commit/1af0fcd3b10c735512d6600f3c2a17bcf43a116f) already includes outer JIT, `scan`, and groups of 101 wavenumbers. Only [hierarchy_schur](https://github.com/irosphis/ABCMB/commit/139ca2d2232fc4bf3b70ea909fe5cac4a4388b70) changed. Both runs used 601 physical wavenumbers, discarded 5 duplicates after padding the final group, and used a maximum ℓ of 2508. ABCMB solved flat ΛCDM directly with helium abundance 0.2454006, CMB temperature 2.7255 K, effective neutrino number 3.046, 1 massive neutrino of 0.06 eV, and no nonlinear corrections. The target used lensed CMB spectra, full Plik TTTEEE, Commander TT, and the original SimAll EE lookup without lensing reconstruction.

Two chains ran in parallel. In each round each chain proposed one six-dimensional cosmology update and then reused cached spectra for four nuisance updates. The model has 27 parameters. The blocked random-walk Metropolis sampler uses BlackJAX 1.3 for acceptance. Timings include rejections. Only 2/10 slow and 1/40 fast proposals were accepted. This measures computational throughput. There are too few effective samples for posterior intervals. We did not benchmark HMC, NUTS, or CAMB in this experiment.

### Spectra and likelihoods

The two versions on the same GPU produced 12 sets of spectra each, covering both initial states and ten slow proposals. We normalize each difference by the absolute peak of its reference spectrum before taking the maximum across inputs. This avoids pointwise relative errors at TE zero crossings.

| TT | TE | EE | BB | φφ | Max absolute TE difference (μK²) |
|---:|---:|---:|---:|---:|---:|
| 1.31e-10 | 1.76e-09 | 1.18e-09 | 9.02e-09 | 6.56e-11 | 4.68e-09 |

Including fast proposals, the maximum absolute difference in total Planck log likelihood was 0.0004564. All 50 decisions agreed and the maximum absolute difference in the 27-dimensional states was 0. On CPU we regenerated proposals with the same clipy and saved candidate spectra, using a direct log-uniform test. Replay reproduced all 50 decisions for each version with a maximum absolute component difference of 5.46e-12. These regression checks leave independent validation with clik or a reference cosmology solver outstanding.

## Runtime breakdown

On the first L4 we used identical slow and fast proposals and synchronized the device after each stage. After initialization and the first round, four rounds averaged 24.577 seconds. Perturbations took 19.824 seconds (80.7%), the background, HyRex, and grid took 3.036 seconds, lensed spectra took 1.693 seconds, and proposals and decisions took 0.024 seconds. Scoring both chains' spectra with all three likelihoods and priors took a median of 4.63 ms over 15 warm calls. We fixed helium abundance throughout and did not run LINX.

In increasing wavenumber order, the six groups took 2.55, 3.07, 2.74, 2.98, 3.96, and 4.53 seconds. We collected a CUPTI trace for a separate call to the first group only. Across 159,486 GPU activity events, the union of busy intervals covered 94.0% of the trace span. This measures time with active work. FP64 saturation and memory bandwidth utilization remain unknown.

| Kernel name group | Share of time |
|---|---:|
| `input_reduce_fusion_39` alone | 30.93% |
| CUTLASS or GEMM | 21.54% |
| Names containing `transpose` | 15.47% |
| Triangular solve or LU factorization (TRSM or GETRF) | 5.85% |
| Other | 26.21% |

We grouped kernels by name and divided by the sum of device event durations for this group. Fused kernels can perform several operations. The top kernel ran 18,360 times at a mean of 42.24 µs, exactly 36 times the 510 calls to each LU kernel. In an isolated test XLA lowered a matrix-vector product to an `input_reduce_fusion` with output shape [101, 2, 103]. The trace showed 864 such reductions over 24 groups. Both observations point to repeated matrix-vector products in chord iteration. CUDA Graph labels many integration operations as `command_buffer`, preventing precise attribution of the full 30.93% to one source line.

## Reducing factor storage by more than half

At each attempted step, fixed-iteration Kvaerno5 computes the Jacobian at the first implicit stage and forms

$$
M=I-0.26\,\Delta t\,J.
$$

Each of six implicit stages requires six iterations, each solving $M\delta=r$. The previous code already used block inversion but assembled a full $103\times103$ inverse. We separate 25 core variables and six high-multipole hierarchies starting at $\ell=3$ by species. Each hierarchy couples to a single core variable through its first entry. Let $e_i$ select the corresponding core variable and $f$ select the first entry of each hierarchy. After reordering,

$$
M=\begin{pmatrix}H&U\\V&T\end{pmatrix},\quad
T=\operatorname{diag}(T_1,\ldots,T_6),\quad
U_i=u_i e_i f^\top,\quad V_i=v_i f e_i^\top .
$$

Define $W_i=T_i^{-1}f v_i$ and $Z_i=u_i f^\top T_i^{-1}$. Eliminating the hierarchies gives the Schur complement for the core,

$$
S=H-\sum_i e_i u_i(f^\top W_i)e_i^\top,\quad
P=S^{-1}[I,-e_1 Z_1,\ldots,-e_6 Z_6].
$$

For $r=(r_c,r_1,\ldots,r_6)$, the core and hierarchy solutions are

$$
x=Pr,\qquad y_i=T_i^{-1}r_i-W_i(e_i^\top x).
$$

The implementation restores the columns of $P$ to species order in advance and pads the six hierarchies to length 15 with independent identity blocks. Each wavenumber and cosmology requires $25\times103+6\times15^2+6\times15=4015$ double-precision factor entries, down 62.15% from 10,609. We still form the full Jacobian and retain integration tables, so peak memory need not fall proportionally. Time integration, iteration counts, tolerances, and physical equations are unchanged. As in the default path, the chord preconditioning factors use `stop_gradient`.

The option is off by default and requires supported scalar species, the full Jacobian, and chord iteration. Preparation checks the detected couplings. During integration the solver monitors the maximum absolute entry in omitted blocks multiplied by $|0.26\,\Delta t|$. Values above $10^{-10}$ trigger the existing error check. Rounding can change adaptive step sizes, so full trajectory checks remain necessary.

## Isolated linear algebra timings

We took 154 physical Jacobians from 2 cosmologies, 11 wavenumbers, and 7 times, cycling through them as needed to fill a 101×2 batch. At a fixed step size of 0.001, we simulated 36 consecutive solves with a random initial right-hand side and recursively generated successors. We rotated the execution order within one process. Each of 12 groups synchronized after 24 calls. The table reports medians. Each column uses a separately compiled function, so the columns are not additive.

| Implementation | Factor construction (ms) | 36 solves with existing factors (ms) | Compiled together (ms) |
|---|---:|---:|---:|
| Baseline | 1.666 | 1.566 | 3.386 |
| JAX block solver | 0.495 | 0.633 | 1.211 |
| Block solver with Pallas back substitution | 0.492 | 1.498 | 1.975 |

Combined times ranged from 1.207 to 1.232 ms for the JAX block solver and 3.381 to 3.414 ms for the baseline. Pallas handles the core and all hierarchies for one right-hand side in a single program. Alignment and reductions may add overhead, but we lack hardware counters to confirm the cause. Only the JAX block solver and baseline proceeded to full timing. Pallas stays in the research directory and the solver does not load it.

On CPU, three step sizes per Jacobian gave 462 solutions with a maximum relative L² difference of 3.47×10⁻¹³ from NumPy dense solves. On GPU, for a common batch of 202 linear systems, the largest differences from dense solves were 6.98×10⁻¹⁶ for the JAX block solutions and 4.68×10⁻¹⁵ for directional derivatives in the right-hand side. A separate CPU test varied both matrix and right-hand side. The full test suite had 26 passes and 5 warnings.

## Sources of derivative discrepancies on a small grid

On the same CPU setup and code revision, we toggled the block solver and computed unlensed TT, TE, and EE for 19 wavenumbers and ℓ from 2 to 64. Using relative L² norms over ℓ for each spectrum, the largest differences were 4.01×10⁻⁸ for forward spectra and 1.11×10⁻⁶ for JVPs in six directions. With the default suppression of the grid start derivative, central differences at two step sizes gave worst discrepancies of 4.606% and 4.604% for the original and block solvers. Both occurred for TE with respect to baryon density. The faster linear algebra preserved this existing discrepancy.

We then enabled `differentiate_transfer_start` for the block solver only and rechecked baryon density and h. Let $z=B(\theta)$ collect the background, recombination history, and derived parameters, $y=P(z)$ be the perturbation table, and $C=F(y,z)$ be the spectra. Let $D_s$ denote a central difference along the selected parameter direction with step size $s$. Starting from automatic differentiation at the central point, we progressively replace derivatives with finite differences,

$$
\begin{aligned}
g_0 &= F'[P'B'v,B'v],\\
g_1 &= F'[P'D_s z,D_s z],\\
g_2 &= F'[D_s y,D_s z],\\
g_3 &= D_s C .
\end{aligned}
$$

The total column reports $100\lVert g_3-g_0\rVert_2/\lVert g_3\rVert_2$. The last three columns use the same normalization for differences between successive equations. The contributions have directions, so their norms need not add. Attribution depends on replacement order and step size and includes finite-difference truncation, grid discretization, and rounding. The forward path casts recombination padding indices to floats while the JVP path retains integers. We construct finite-difference tangents from differentiable leaves of the central JVP to exclude integer indices from physical derivatives.

| Parameter and spectrum | Step size | Total (%) | Background (%) | Perturbations (%) | Projection (%) |
|---|---:|---:|---:|---:|---:|
| ω_b, TT | 2e-05 | 2.78882 | 0.66576 | 0.00598 | 2.11767 |
| ω_b, TT | 1e-05 | 1.64299 | 0.06577 | 0.00617 | 1.57180 |
| ω_b, TT | 2.5e-06 | 1.33278 | 0.86083 | 0.00730 | 0.46534 |
| ω_b, TT | 6.25e-07 | 0.17514 | 0.16960 | 0.00634 | 0.00086 |
| h, EE | 0.0005 | 1.49140 | 0.00486 | 0.02453 | 1.52079 |
| h, EE | 0.00025 | 1.44705 | 0.00486 | 0.06952 | 1.52143 |
| h, EE | 6.25e-05 | 1.01824 | 0.00521 | 0.50451 | 1.52795 |
| h, EE | 1.5625e-05 | 1.78406 | 0.00487 | 0.27267 | 1.51627 |

The TT discrepancy for baryon density depends strongly on step size. The projection term falls from 2.12% at the largest step to 0.00086% at the smallest. For EE with respect to h, the projection term remains near 1.52% at every step size. At a step of 0.0005, ℓ = 2 accounts for almost the entire projection norm. The TE contribution is similarly concentrated at this multipole.

### The first interpolation interval

In the E-mode line-of-sight integral in [Cl_one_ell](../../../abcmb/spectrum.py), the radial kernel contains $j_\ell(x)/x^2$, where $x=k(\tau_0-\tau)$. The quadrupole has an exact limit of $1/15$ and satisfies

$$
\frac{j_2(x)}{x^2}=\frac1{15}-\frac{x^2}{210}+\frac{x^4}{7560}-\frac{x^6}{498960}+O(x^8),
\qquad \frac{d}{dx}\frac{j_2(x)}{x^2}=-\frac{j_3(x)}{x^2}.
$$

The first cell of the [interpolator](../../../abcmb/utils/interpolators.py) repeats the left endpoint and estimates slopes from four samples. Let the table spacing be $d\approx 0.00594324$ and $u=x/d$. Substituting the samples $0,0,d^2/15,4d^2/15$ gives, where clipping is inactive,

$$
\widehat j_2(x)\simeq\frac{d^2}{30}(u+u^3),\qquad
\frac{\widehat j_2(x)}{x^2}\simeq\frac{u^{-1}+u}{30}.
$$

At $u=0.1$ this predicts 5.05 times the true value. The original table compared with SciPy `spherical_jn` gave a factor of 5.050001. The derivative with respect to x was about −998.30 under the original automatic differentiation rule, −555.25 by differentiating the interpolant directly, and about −5.66×10⁻⁶ in the independent reference. The series above gave maximum absolute errors of 2.92×10⁻¹⁶ in value and 6.05×10⁻¹² in derivative at the tested points. A local kernel ratio does not directly quantify error in the CMB spectra.

Interior tests support retaining the [original analytic JVP](../../../abcmb/utils/bessel.py). We sampled 2048 points for each of 29 tabulated multipoles over ℓ = 2…64, restricted to the intersection of $[\ell/2,\ell+50]$ and the table interior. We used a neighboring-order recurrence in SciPy as an independent reference. Across derivatives of three radial functions, the maximum relative L² differences were 9.36×10⁻⁹ for the original JVP and 6.16×10⁻⁶ for direct differentiation of the interpolator. Both gave identical forward values. A global derivative replacement would sacrifice interior accuracy.

### Effect of correcting only the first cell

We ran three CPU variants on the same small grid of 19 wavenumbers. The first kept the original table and analytic JVP. The second differentiated the same interpolant directly. The third replaced the first radial function with $x^2$ times the series above only for $\ell=2$ and $0\leq x<d$. This changes both forward values and derivatives, so we recomputed its central differences separately. The script replaces functions only in an isolated process.

| Step in h | Original EE error | Direct AD EE error | First-cell series EE error | Original TE error | First-cell series TE error |
|---|---:|---:|---:|---:|---:|
| 0.00050 | 1.4914% | 0.02836% | 0.02335% | 0.23285% | 0.05404% |
| 0.00025 | 1.4470% | 0.07339% | 0.07471% | 0.23859% | 0.05994% |

At both step sizes the EE projection term fell from about 1.52% to 0.00034%, leaving perturbations as the main source of discrepancy. The TE projection term stayed near 0.055%. At the reference point, forward quadrupole EE increased by 0.1119% and TE changed by −0.0239%. These changes apply to unlensed spectra on a coarse grid. Their effect on the Planck likelihood is unknown. This test did not establish derivative continuity at the first cell boundary or address the outer division in the line-of-sight integral at exactly $x=0$. Before integrating this change, compare a radial kernel that is safe at the origin on the production grid and check the first cell boundary and lowE lookup indices.

[Reproduction](README.md) · [Performance, spectra, and CPU checks](measurements.json) · [Derivative attribution](attribution.json) · [Radial kernel comparison](endpoint.json) · [Changes in spectra](radial-results.json)
