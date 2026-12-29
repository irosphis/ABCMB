# Reuse the early matrix response across eight Rodas5P stages

[Implementation](coupling.py) · [Physical replay](coupling-host.json) ·
[Reuse at repeated stage times](STAGE-FIELDS.md) ·
[Coefficient tests](test_coupling.py) · [Matrix and stage controls](AFFINE.md)

## Where eight nested derivatives arise

A linearly implicit step factors $G=(\gamma h)^{-1}I-A_n$ at its start.
If $G k_i=w_i$, its continuous sensitivity solve uses

$$
G\,\delta k_i=\delta w_i+(\delta A_n)k_i .
$$

Here $k_i$ denotes a stage increment. The Fourier wavenumber of this
trajectory is fixed. In modax 0.9.0 the coupling on the right uses a
nested Enzyme directional derivative seeded by the state increment at
each stage. The increment changes with the stage. The derivative of the
matrix at the start of this step is common to all eight stages.

## A 25-channel representation

Before the fluid transition, for the compact 100-state system, write

$$
A_n = B + \sum_{j=0}^{24} u_j(t_n,p) M_j(k,q).
$$

The coefficient map reconstructs the first 25 ABCMB channels from the
same eight interpolated inputs and six background constants. The two
pre-fluid regimes differ by a discrete gate $q$ held fixed within a
step. The Fourier grid and gate have zero tangent by construction in
[the interval reader](reader.py). Time and state shifts at moving
boundaries still pass through the original event machinery.

The generator reads the existing scalar program and checks homogeneity
in these reconstructed channels after removing the constant baryon
drag term from the **matrix response only**. The original rate and its
parameter tangent retain that term. The action uses a stage increment
with zero entries for the frozen states. Their values and derivatives
still affect the intercept in the full rate. With $\dot u$ denoting
the directional derivative of the coefficient map at fixed time,

$$
(\delta A_n) k_i = \sum_{j=0}^{24} \dot u_j M_j(k,q) k_i .
$$

One Enzyme sweep computes $\dot u$ per attempt. Each stage applies the
linear program to its own increment. The dead primal part of the rate
buffer holds the response before the sensitivity solve. There is no
dense derivative matrix. The later fluid and radiation-streaming systems,
the explicit time derivative, the ordinary rate sensitivities and the
LU implementation retain their library paths. This optimization is
limited to one direction per thread with the compact early system in
log scale factor. The per-step cache expires at the next attempt.

## Verification

* Complex steps of the original RHS at a nonzero increment and at zero
  isolate the coupling while allowing the frozen input directions to
  vary. Tests cover both UFA gate states, both quotient implementations,
  three wavenumbers and eight distinct increments per case.
* Two CPU FP64 physical rows used 200 modes, 500 requested times, 25
  retained fields and four dynamical sensitivities. Relative to the
  direct matrix with shared stages, primary histories, counters and
  work arrays were bitwise equal. The largest relative L2 change among
  the four history derivatives was $1.23\,10^{-14}$ or less. All
  207,993 physical attempts were accounted for.
* After full primary projection and Planck scoring both likelihood sums
  were unchanged. The relative scaled-force difference was below
  $1.34\,10^{-14}$. NumPy clipy in a separate Cobaya process replayed
  each component within $2.51\,10^{-12}$.
* The offline SM75 build has 19,496 static instructions, 17,520 stack
  bytes and 255 registers per thread. The reference shared body has
  19,008 instructions, 16,880 bytes and 255 registers. Moving work out
  of the loop increases static footprint here. Only a device experiment
  can establish the net effect.

## Reproduction

Use the isolated setup in [AFFINE.md](AFFINE.md) with a fresh directory.

```bash
python -m modax_pe.step_limit shared --affine --coupled
MODAX_TARGET=cpu PYTHONPATH="$PWD/shared:$PYTHONPATH" \
    python -m modax_pe.trial_history dual.npz coupled --axis log --original-quotients
MODAX_TARGET=cuda PYTHONPATH="$PWD/shared:$PYTHONPATH" \
    python -m modax_pe.interval_code coupled coupled-code.json
```

The `coupled` pipeline option uses the early system and evaluates
four layouts on each of six batches. Each pair appears in both orders
three times. The coloured and direct arms are unrolled, the third arm
shares the stage body with the normal nested response, and the last arm
adds coefficient reuse. A control callback with the identical body and
a distinct specialization key isolates the last change.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline \
    "$WORK/positions.npz" 4 0 6 single off off off off off bessel bounded off off coupled
```

The stream prefix `--affine --coupled` enables both optimizations for
joint drift proposals. The split method still uses its independent
full-precision acceptance calculation.
