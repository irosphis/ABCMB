# Separating the clock derivative from a change of RSA bin

ABCMB turns on radiation streaming (RSA) at the first of 5000
equally spaced samples in $x=\ln a\in[-10,0]$ for which both
$k\tau>240$ and $\tau_c/\tau>5$. The time $\tau$ is conformal time.
The parameter tau_reion is the reionization optical depth. A mode that
never meets the two thresholds has switch value 1. The production
calculation keeps this convention, including its zero within-bin
derivative. The mask applied to the saved fields must use the same
first-hit time as the equations.

## Diagnostic and checks

[The root calculation](rsa_roots.py) first checks the sampled bin
against the original ABCMB value for every mode. It uses the 512
samples per unit of log scale factor and the same Hermite slopes as
the coefficient reader. It then bisects the previous sample interval.
For a transversal root of the last condition to become true, the
hypothetical smooth switch has derivative

$$
\frac{d x_*}{dp}=-\frac{\partial_p F(x_*,p)}{\partial_x F(x_*,p)},
\qquad F\in\{k\tau-240,\ g/\tau-5g/\tau_c\},
\qquad g=1/(aH).
$$

The two functions have the same signs as the corresponding inequalities
when the clocks and opacity are positive. A different normalization of
$F$ leaves this derivative unchanged at a root. The comparison excludes
modes that change trigger or become inactive. For modes that never
switch the sentinel and its derivative are constant. No interpolation
of the Planck likelihood is involved.

In the two-row test, 196 of the 400 trajectories enter RSA. The clock
threshold is last for 178 modes and the opacity threshold for 18. At
a continuous root the smallest normalized margin to the other condition
is 0.0774. The largest first-hit lag is 0.995 of one grid spacing.
Moving from the first-hit definition to the root would put **14 of
200,000 mode and output-time pairs** on the other side of the switch.
These are 14 different trajectories. Simply substituting a root
derivative into the discrete model would be inconsistent.

## What changes when the clock is replaced

[The clock diagnostic](check_rsa_clock.py) keeps the expansion and
opacity histories fixed and replaces the sampled $\tau$ and $g/\tau$
columns and their derivatives. For comparison, it also uses an
eight-node Gauss integral per interval of the same background grid.
The latter is an integration check within the same physical model.
At the central pair, the updated four fields from the modax test agree
with a full background reconstruction to $9.2\times10^{-12}$ in maximum
$|\Delta y|/(1+|y|)$. Each displaced cosmology uses its own inputs.
In all three cases, the reported first-hit indices exactly match ABCMB
at the original and 32 displaced positions.

The table gives relative L2 disagreement between the root formula
and a centered finite difference of the continuous roots around the
first cosmology, at the smallest of four displacements. All 98 active
modes keep the same last trigger. The nine opacity-limited modes have
the same root because their last trigger is independent of $k$.

| Parameter | Half step | Native, all 98 | modax, all 98 | modax, clock 89 | Gauss, clock 89 | modax, opacity 9 |
|---|---:|---:|---:|---:|---:|---:|
| omega_b | 6e-7 | 2.24e-5 | 4.69e-7 | 9.57e-9 | 5.01e-10 | 9.26e-6 |
| omega_c | 4.2e-6 | 2.25e-5 | 8.63e-7 | 3.92e-9 | 2.25e-10 | 3.01e-4 |
| h | 1.32e-5 | 1.32e-4 | 1.03e-8 | 1.02e-8 | 3.59e-10 | 1.57e-9 absolute |

The last entry is an absolute L2 error because the centered differences
vanish at numerical resolution. For tau_reion, both the predicted and
centered motions vanish in these data. The omega_c opacity disagreement
survives replacement of modax by the more accurate Gauss integral. The
remaining discrepancy cannot be attributed solely to the time integral.

For omega_c, decreasing the half step from 0.00014 to 0.000042,
0.000014 and 0.0000042 changes 67, 16, 5 and 1 first-hit indices
respectively. For h the last three counts are zero. The centered secant
of the discrete switch can therefore see a jump or no change at all.
[The held-switch calculation](rsa.py) separately measures the effect of
this jump on the projected Planck scores, with the same displaced inputs.

## Reproduction

With the HMC directory on the module path, use the compact bracket
tables and the corresponding physical clock samples from the host
replay. The output directories for the two new clocks must be fresh.

```bash
python -m modax_pe.rsa_roots brackets/dual.npz native.json brackets/fd_*.npz
python -m modax_pe.check_rsa_clock brackets/dual.npz samples gauss brackets/fd_*.npz
MODAX_TARGET=cpu JAX_ENABLE_X64=true JAX_PLATFORMS=cpu \
    python -m modax_pe.check_rsa_clock brackets/dual.npz samples shared brackets/fd_*.npz --modax
python -m pytest -q "$HMC/modax_pe/test_rsa_roots.py"
```
