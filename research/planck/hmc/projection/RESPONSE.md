# Two responses for all six lensing derivatives

[Angular equations](angular.py) · [Replay](response_bench.py) ·
[Planck contraction](response_score.py) · [Host measurements](response-host.json)

## Physical factorization

At a fixed separation $\theta$, each of the four ABCMB angular
correlations can be written in the form

$$
 \xi_m(\theta)=\sum_\ell P^m_\ell
 F^m_\ell\bigl(\theta,s(\theta),g(\theta)\bigr).
$$

$P^m$ is the appropriate unlensed power including the multipole weight.
The two scalars $s$ and $g$ are contractions of the deflection power
with $d_{11}(0)-d_{11}(\theta)$ and $d_{1,-1}(\theta)$. Geometry is
fixed. Interactions between different angles occur only at the final
Wigner transform. For any physical direction $i$,

$$
 D_i\xi_m=\sum_\ell (D_i P^m_\ell)F^m_\ell
 + (D_i s)\partial_s\xi_m+(D_i g)\partial_g\xi_m.
$$

Consequently all columns share two derivatives of the nonlinear
angular sum. A unit tangent at every angular node simultaneously
recovers its diagonal response. The two tangent evaluations use
JAX linearization of the original equations once per angular tile.
The first term uses matrix multiplication for the directional powers.
The primal sum, full angular extent, deflection spectrum, transfer
functions, angular nodes and final Wigner transform are unchanged.

This identity applies to arbitrary physical spectra and their
directional derivatives. Geometry must remain independent of the
sampled parameters. There is no Taylor expansion around another
cosmology. The real-arithmetic identity allows small differences in
floating-point accumulation of the derivative.

## Measured scope

The fixture contains the full unlensed and lensing powers for two
physical ABCMB positions and their six derivative columns. It uses
the [early hierarchy histories](../modax_pe/EARLY.md), adjacent-order
[radial evaluator](DEBYE.md) and [linear lens map](CHANNELS.md). The
archived inputs start immediately before the angular correlations.
There are 3,761 input multipoles, 3,833 nodes including the zero-angle
reference and 2,507 output multipoles from 2 through 2,508.

In the x64 CPU replay with JAX 0.8.1, four alternating warm pairs
averaged 4.427 s for ordinary forward differentiation and 1.728 s
for the two responses. XLA reported 185,902,104 and 140,480,792
temporary bytes respectively. The figures exclude setup, input
preparation, Boltzmann integration, line-of-sight projection and
likelihood evaluation. They are specific to this host.

* Primal lensed spectra and all Planck terms matched bitwise.
* Maximum relative L2 error in a physical derivative of the lensed
  band powers was below $9.60\times10^{-13}$.
* Relative errors of the smooth six-coordinate score force were
  $2.12\times10^{-13}$ and $8.29\times10^{-13}$ after physical scaling.
  These values use the original discrete SimAll score and no SimAll
  derivative. The separate fixed-cotangent test gives the same result.
* [Unit tests](test_response.py) compare six independent batched
  directions, including isolated deflection and primary directions,
  with the original JVP, a finite difference and the transposed rule.

## Tesla T4 replay

[Raw measurements and score replay](response-t4.json) · [Two real histories](https://drive.google.com/file/d/1uAjEqAYIFSwdM93ah6M1i4X6QqRw7RBa/view)

At revision `87770e06f14a2c5d0b8354087e209d1bcfd32e3c`, eight alternating
warm calls per variant averaged 0.58143 s for forward columns and
0.24829 s for the shared responses, a 2.34 times ratio for this
full-angle subroutine. XLA reported 245,610,880 and 173,162,936
temporary bytes. The lensed spectra and all four Planck score components
matched exactly. The largest relative derivative error was below
8.54e-13. The scaled six-parameter smooth-force discrepancies were
1.15e-13 and 4.14e-13 or less. Likelihood contraction ran on the CPU
after the timed GPU work. This comparison excludes all other projection
stages and the integration. The proposal's reduced angle grid needs its
own integrated timing. Set `--count 8` for the GPU replay.

## Use

With the same precision and package pins as the
[streaming sampler](../modax_pe/STREAM.md), add `--angular-response`
to the direct driver. This option affects the full Jacobian at the
pilot and at every drift. The default continues to use ordinary
forward differentiation. With the numeric fixture, run the following
commands in separate processes from the HMC import environment.

```bash
JAX_ENABLE_X64=true python -m projection.response_bench physical.npz out --count 4
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m projection.response_score out "$PLANCK_DATA"
```
