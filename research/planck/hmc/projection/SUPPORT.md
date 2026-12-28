# Reducing the moving line-of-sight integral

[Window](support.py) | [CUDA integration](radial.cu) |
[Two-point measurements](support-host.json) | [Device test](../forward/optics.py)

The full projection is the default. The other choices change the
numerical target. Pass `--radial-support extended` or `--radial-support compact`
to run_tangent.py. Each choice works with both radial prescriptions.
The same weighting is used in forward and tangent solves. No changes
are made to the perturbation equations, lensing potential or lowE table.

## Why cut a band?

Below the turning point the original ABCMB Bessel implementation already
returns exact zeros outside its table support. Imposing a further lower
bound $k\chi_{\max}\ge\ell-4\ell^{1/3}$ skipped only 0.29% of remaining
radial samples in the first fixture pair. The high-frequency tail above
the acoustic support is much more expensive. Late-time high-frequency
sources also cost many integrations, even as their contribution decreases.

The initial diagnostic adapted the band and late-time prescription from
the functions k_band and late_taper in DISCO-CMB 1.1.0,
discocmb/grids/_operators.py. On the ABCMB grids the two cuts together
skipped 70.96% of nonzero-support terms, changing log likelihood by
+0.02799 and -0.02284. That diagnostic used the recombination distance
of each case, a cosine taper in log k and an abrupt switch at redshift
40. These choices interact with the grid and the underlying physical
solver. The measured changes are specific to this experiment.

## Fixed wave band and smooth time dependence

The new band uses one fixed reference length $D=13880$ Mpc and accepts
all the original lower support up to $kD\le\ell+B$. Both $k$ and the
multipole nodes are fixed in this ABCMB path. This predicate therefore
cannot cross a threshold when the cosmology changes. The Bessel argument
is still $k(\tau_0-\tau)$ at each physical source time. Define
$u=\mathrm{clip}(x,0,1)$ and $s(x)=u^2(3-2u)$. Multiply each source by

$$
  1-s\left(\frac{\ln a+\ln 101}{\ln 101-\ln 41}\right)
    s\left(\frac{k-k_0}{k_1-k_0}\right).
$$

JAX differentiates this weight before the radial integration. The two
first derivatives of the window with respect to the moving mesh and
wave number vanish in its zero region, including the join. For
$k\ge k_1$ CUDA can therefore stop after the last nonzero time slot
without dropping any tangent term. The weight and its derivative
also vanish exactly on the boundary. A length per cosmology comes from
the actual saved log scale factors.

| Setting | B | $k_0$ in inverse Mpc | $k_1$ in inverse Mpc | Kept samples | Fraction skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | unlimited | | | 216,217,285 | 0 |
| extended | 3500 | 0.10 | 0.12 | 95,602,146 | 55.78% |
| compact | 2500 | 0.02 | 0.04 | 63,351,077 | 70.70% |

Counts refer to both skies and exclude terms already below the native
radial cutoff. The full rectangular grid has 323,831,040 terms. A GPU
warp can still run until its last active lane finishes.

## Host experiment

Both optional variants used the local FP32 radial tail, full FP64
angular transform and the same 130 multipole nodes, 2496 fine modes,
499 source times and two sets of ABCMB sources. The C++ harness executed
the generated CUDA expressions on the host. The control used the
moving FP64 Debye evaluation. The resulting lensed spectra were scored
by Cobaya with the full Plik TTTEEE, Commander TT and SimAll EE.

| Setting | Change in log likelihood, sky 1 | Sky 2 | Largest absolute TT change in microkelvin squared, D convention |
| --- | ---: | ---: | ---: |
| extended | +0.000967 | -0.001334 | 0.0127 |
| compact | +0.008581 | -0.006890 | 0.4144 |

The two SimAll scores were unchanged. The signs of the Plik changes
differ between the two skies. Support fractions and these two examples
do not determine wall time, posterior accuracy or gradient behavior over
the prior. For warm device timings and direct comparisons with the same
angular and radial choices, contrast the extended and compact rows of
forward/optics.py with its mixed row.
