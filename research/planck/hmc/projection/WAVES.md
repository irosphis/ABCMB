# Precision boundaries inside the shared projection

[Accumulate spectra per tile](WAVE-SUM.md) ·
[Operator](shared_sky.py) · [Radial products](two_radials.py) ·
[Input fixture](https://drive.google.com/file/d/1B6C1zDoGENhBdnwnLua2qrmrhc3dQw3L/view) · [CPU evidence](wave-host.json) · [Replay](wave_bench.py)

## Keep geometric derivatives outside the large products

At each wave tile let $U$ be the time-shifted sources on the coarse
grid. With the [moving interpolation operator](../modax_pe/SKY.md)
$W(s)$, hold $s$, the stencil lookup, all six interpolation weights,
powers of the physical wave number and $\partial_s W$ in FP64. Only
after forming these maps, narrow the inputs of

$$
 Y=W U, \qquad
 \delta Y_i=W\delta U_i+
     (\partial_s W)U\,\delta s_i .
$$

Both terms are required. One matrix right-hand side contains the value
and four dynamical columns. One additional product on the value
supplies the moving-grid correction shared by all four columns.
JAX requests the highest dot precision for each selected dtype.

Keep the large four-channel product and the three radial sources in
FP32 through the time contraction. Calculate the small $x^{-2}$ and
$3p_T/x$ tables in FP64 before casting them. Restore FP64 on the
reduced angular moments before forming T and E. The native long-wave
complement, integrated matter potential, angular derivative strategy
and likelihood precision are separate choices.

## Limits and evidence

This opt-in change concerns a proposal. Neither the split kernel's
acceptance evaluator nor the original Boltzmann integration changes.
The shared two-family radial table is already FP32 in the control.
The new switch changes additional products and alters rounding.

The numeric replay contains two real cosmologies, 184 source modes,
499 times, four channels and five value or derivative columns.
Four warm CPU calls per variant gave medians of 0.588 and 0.493 s.
The XLA temporary estimates were 169,188,804 and 136,997,316 bytes.
The largest relative change in a transfer column was 4.35e-6 or less.
The CPU times are local to this replay and include no score.

A separate end-to-end optical replay from those two histories uses
the bounded shared grid, two radial families, spline panels, angular
responses, a one-eighth angular grid, and the physical large-angle
complement. Relative to FP64 wave refinement the largest absolute
component change was 3.23e-5 or less. Raw SimAll entries agreed.
The largest relative spectral derivative discrepancy weighted by
$\ell(\ell+1)/(2\pi)$ was below 5.74e-7. The two scaled cosmological
force discrepancies were below 1.28e-5. These two rows only test the
extra rounding against the same proposal configuration.

## Use

The default is `--wave-precision float64`. For the split sampler combine
`--projection shared --radial-families 2 --wave-precision float32`.
The last pipeline argument after the kernel choice is optional.

```bash
JAX_ENABLE_X64=true python -m projection.wave_bench wave.npz out/wave --count 4
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline \
    "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded panels response off float32
```
