# Batch the independent post-Saha samples

[Chemistry schedule](saha.py) · [Physical replay](saha_replay.py) ·
[Host timing and errors](saha-host.json) · [Stopping tests](test_saha.py)

## Which part can run in parallel?

The HyRex 0.2.0 helium and hydrogen recombination histories each have a
post-Saha correction before a full ODE solve. The serial implementations
carry the last electron fraction through a loop. The next correction
uses the equilibrium solution at the new time and the local rate. It
does not depend on the previously stored electron fraction.

Let $x=\ln a$, $u$ be the equilibrium fraction, $f$ the corresponding
HyRex rate and $r$ the equilibrium derivative used by that phase. At each
sample HyRex forms

$$
 e_i=u(x_i)+\frac{r(x_i)}{\partial_e f(u(x_i),x_i)},\qquad
 x_i=x_0+i\,\Delta x.
$$

For helium $u=1-x_{\mathrm{H I}}+x_{\mathrm{He II}}$ and $r$ is
the time derivative of the helium contribution. For hydrogen $u$ and
the Saha ratio $s$ come from HyRex and
$r=-(E_{\rm Ry}/T-3/2)u^2/(2u+s)$. Both paths differentiate the
same rate functions as the serial implementation, including the
[uniform atomic tables](../atomic_rates.py).

Evaluate 64 samples in parallel. Terminate after the first panel
containing a strict crossing of $|e_i-u_i|>10^{-5}$. Keep the first
crossing sample itself, just as the serial loop does. Set all later
outputs to the original padding, even when the correction returns
below threshold farther along the same panel. Clip surplus indices
before evaluating the last partial panel. The resulting terminal
sample initializes the unchanged ODE solve.

Forward-mode differentiation still follows the selected event index.
A parameter change that changes this discrete index can change the
derivative discontinuously. The tests include exact equality with the
threshold, crossings on both sides of a panel boundary, a partial final
panel and independent stopping times within a batch.

## Application boundary

Pass `--saha-panels` to the [split driver](run_split.py) to change
only the force's CPU recombination schedule. The solver constructs a
separate rate model for the proposal. It keeps the original instance
for the FP64 value-only endpoint. The new model checks that the rate
implementation is the one supported by this specialization. The LINX
and HyRex packages and the main ABCMB model are unmodified.

## Full host evaluation

Run all 48 positions from the [matched input](DISCO.md) in 24 pairs.
Each arm uses the delayed optical-depth direction, four-point cell
integration and all physical background responses for the force.
The synchronized timer covers the complete two-row background and
derivatives. It excludes the separate encoding into perturbation
inputs, which is checked below.

| CPU computation | First call, s | Median warm pair, ms |
| --- | ---: | ---: |
| Serial chemistry | 62.80 | 122.42 |
| Batched corrections | 67.81 | 109.91 |

The two arms alternated execution order. The batched implementation
was faster on 18 of 24 pairs. The median of the 24 paired ratios was
1.15. A development run with an already constructed model produced
134.93 and 114.88 ms, with a median paired ratio of 1.14. Host timing
varies with load and can be hidden by simultaneous GPU work.

The largest $|a-b|/(1+|a|)$ across the 48 inputs was below
$1.15\times10^{-14}$ in the physical background, $5.70\times10^{-13}$
in its derivatives and $1.87\times10^{-12}$ in the encoded evolution
tables. All 4,944,000 initial state and direction values matched
exactly. Start times, cuts and requested times also matched exactly.

## Reproduce

Use the CPU environment from [the chain-group study](CHAIN-GROUPS.md)
with JAX 0.8.1 and the archived numerical positions.

```bash
export PYTHONPATH="$HMC:$HMC/..:$HMC/../../.."
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m modax_pe.saha_replay "$WORK/positions.npz" saha-host.json
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest -q "$HMC/modax_pe/test_saha.py"
```

Add `--saha-panels` alongside `--late-tau --force-cells 4` for
the timed configuration of the split force. The default remains the
serial chemistry schedule.
