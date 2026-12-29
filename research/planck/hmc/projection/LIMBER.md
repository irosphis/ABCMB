# Streaming linear lensing with exact spline boundary data

[Panel construction](spline_blocks.py) · [Integration](factored_limber.py) ·
[Primordial columns](PRIMORDIAL.md) · [CPU measurements](limber-host.json)

This opt-in path targets the peak live workspace of the differentiated
Limber integral in the shared projection. It retains the ABCMB linear
matter model, the high-wave tail, the global not-a-knot spline and the
time and multipole grids. Lensing of the primary spectra remains enabled.
These runs omit the separate lensing reconstruction likelihood.

## Carry two boundary derivatives per panel

Write $S$ for the fine-knot value map in $\ln k$ and $D$ for the map
to first derivatives of the global cubic interpolant. Within one panel
$I$ the interpolation data use only the coarse modes $J$, with one
shared mode at a boundary. In particular $S_{I,\bar J}=0$ exactly.
The spline due to $\bar J$ vanishes at every knot in $I$. Its derivative
at these knots need not vanish. By uniqueness of the clamped cubic
interpolant, its restriction is the sum of two zero-data splines with
unit left and right boundary derivative respectively, scaled by the
true endpoint derivatives. Thus, with $B_I$ the two derivative columns,

$$
D_{I,:}y=D_{I,J}y_J+
B_I D_{\{\min I,\max I\},\bar J} y_{\bar J}.
$$

The two endpoint scalars come from the global spline. Solving separate
not-a-knot problems in each panel would change the interpolant. Setup
rejects nonzero off-panel values and verifies the reconstructed derivative
maps against SciPy. There is no magnitude threshold. On the five-panel
fixture, the value and derivative maps use 174,764 FP64 entries in
place of 736,000, including the boundary data.

## Reduce over time before materializing derivatives

Let $\lambda=L+1/2$, $\chi=\tau_0-\tau$, $k=\lambda/\chi$,
$\nu=n_s-1$, $\mathcal H=aH$ and $W=(\chi_*-\chi)/(\chi_*\chi)$.
With trapezoidal weights $w_j$ in $\ln a$ and the linear transfer
$r_j=\delta_m(k_j,a_j)/k_j^2$, the same discrete sum becomes

$$
C_L^{\phi\phi}=
\frac{18\pi^2 A_s}{\lambda^3}
\left(\frac{\lambda}{k_*}\right)^\nu
\sum_j w_j \frac{\chi_j}{\mathcal H_j}
W_j^2\Omega_m(a_j)^2\mathcal H_j^4 \chi_j^{-\nu} r_j^2.
$$

The observer contributes zero and uses a finite surrogate distance for
intermediate arithmetic. Interior interpolation acts on the scaled
transfer. Below the first node the physical denominator still uses the
requested $k$. Above the CMB grid the logarithmic interpolation starts
at the last shared node. Chunks of 25 times reduce to a power sum and,
for the forward tangent path, a second sum weighted by $\ln\chi_j$.
The tilt derivative is $\ln(\lambda/k_*) C_L$ minus this second
normalized sum. Only four dynamical directions traverse the matter
interpolant. The amplitude and tilt columns rejoin before lensing.

## What the replay established

Two real ABCMB histories with six cosmological columns, JAX 0.8.1 on
CPU. Each time is the median of six synchronized calls for **both**
histories after compilation, rotating call order. The storage figures
are compiler temporary estimates for this subroutine. They exclude
persistent data and are independent of process or device peaks.

| Linear lensing path | Time (s) | Temporary bytes | Table bytes |
| --- | ---: | ---: | ---: |
| Six tangents | 1.184 | 420,819,408 | 5,888,000 |
| Four plus two moments | 0.977 | 330,675,928 | 5,888,000 |
| Moments and streamed panels | 1.190 | 70,911,048 | 1,398,112 |

On this CPU the moments alone win on time. Panels reduce temporary
storage by 83% versus the first row. The largest relative L2 differences
for the panel potential and its derivatives were $2.12\,10^{-16}$
and $2.92\,10^{-15}$. A separate replay through the primary CMB and
Plik TTTEEE, Commander TT and tabulated SimAll EE returned unchanged
spectra and likelihood parts. The six-column relative norm difference
was $3.09\,10^{-15}$ or less. The adjoint scaled force differed by
$5.89\,10^{-17}$ or less. Adding the optional mixed angular response
separately gave a $2.77\,10^{-7}$ bound on this pair. The NumPy/Cobaya
replay on identical spectra agreed within $4.78\,10^{-12}$ in log
likelihood across both runs. That replay also uses clipy. These local
tests cannot determine GPU throughput or posterior shifts.

## Tesla T4 replay

[Raw measurements](limber-t4.json) · [Numeric fixture](https://drive.google.com/file/d/1PwUOL3mT_INtrhHH6Cmhs_EEyKe1s39k/view)

Twelve warm synchronized calls per arm at revision
`87770e06f14a2c5d0b8354087e209d1bcfd32e3c` with the two physical
histories, six directions and JAX 0.8.1. Set `--count 12` below.

| Potential and columns | Median, s | XLA temporary bytes | Max relative column error |
| --- | ---: | ---: | ---: |
| Direct | 0.21390 | 391,098,912 | baseline |
| Two moments | 0.14718 | 270,806,824 | 1.89e-16 |
| Two moments with spline panels | 0.04861 | 64,379,824 | 8.82e-15 |

The panel calculation used 83.5% less temporary space and 4.40 times
less wall time for this subroutine. Its relative primal L2 error was at
most 2.01e-16. This replay measures the potential, excluding subsequent
lensing, scores and integration. Temporary space is a compiler estimate
and does not include executable, input or output storage.

## Reproduction

Use the [matched setup](../modax_pe/DISCO.md). The captured input
contains the moving background samples and derivatives on the exact
quadrature knots, plus the live density histories and their derivatives.
It is valid only on that grid. Its SHA-256 is
`9e757c346bfc856508dcedb90457bfb206c92605a6e0356480fa3ac5f1514529`.
The replay checks the potential and each column against the dense path.

```bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
export JAX_ENABLE_X64=true
python -m pytest --import-mode=importlib -q "$HMC"/projection/test_{primordial,spline_blocks}.py
python -m projection.limber_bench limber.npz output --count 6
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline \
    "$WORK/positions.npz" 4 2 6 "double single" off off off off off bessel bounded panels
```

For the split sampler use `--projection shared --limber-blocks`. With
`--limber-moments` alone the dense spline is retained. The panel
flag already includes the moments. The mixed angular derivative is a
separate flag.
