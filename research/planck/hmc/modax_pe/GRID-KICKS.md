# Reversibility of mixed precision force evaluations

[Physical split integrator](SPLIT.md) · [Grouped kicks](CHAIN-GROUPS.md) ·
[Conditional updates](CONDITIONAL.md) · [Independent replay](reverse_detail.py)

The numeric control is stored in [part 1](https://drive.google.com/file/d/1sXCjR3R56DKz3_ofQo9LpvPlUe3VK8mT/view)
and [part 2](https://drive.google.com/file/d/1FdLDBvYry3uEApYuyIQdU26T-iuBETc1/view).
Extract both archives into one folder and verify the enclosed manifest.

## The observed failure

The [unrounded T4 control](https://github.com/irosphis/ABCMB/tree/76323b3a56f082219bf77c38cf83ac73d5404693)
used two kicks of length 0.58, 16 chains in groups of four, mixed precision
physical gradients, FP64 CUDA endpoints and no conditional moves. It ran
Plik TTTEEE, Commander TT and SimAll EE without lensing reconstruction.
The measured board peak was 9,451 MiB. Each warm round of 16 proposals took
22.24 seconds. The session took 6,670 seconds including startup through
the last sample. The separate reverse block took another 179.3 seconds.
Of 4,096 proposals, 3,627 passed. Excluding SimAll
from the energy calculation would have reversed 823 transitions with the
same random numbers. A CPU Cobaya check of 1,616 saved spectra agreed to
$5.46\times10^{-12}$ in log likelihood with a shared clipy backend.

After a quarter-chain discard the maximum rank split R-hat was 1.032 in
six dimensions and 1.324 overall. The worst bulk and tail ESS across all
27 coordinates were 38.7 and 22.5. **Do not use this control for inference.**

Recomputing the final 128 proposals backward gave the following errors.
The reverse pass starts at each *proposed* endpoint, including rejections,
with the negated terminal momentum. The force threshold is $10^{-10}$.

| Reverse kick | Max position error | Max force error | Changed forces | Changed SimAll scores |
| --- | ---: | ---: | ---: | ---: |
| First | 1.78e-15 | 1.48e-7 | 10 | 0 |
| Second | 4.71e-8 | 7.48e-4 | 62 | 1 |

At the first kick the ten affected cosmologies differed by at most
$1.39\times10^{-17}$ in physical coordinates, nine in optical depth
and one in cold dark matter density. No force change above threshold
occurred for identical cosmologies. The maximum final position error was
$1.24\times10^{-4}$ and the maximum absolute sum of forward and backward
log ratios was $2.27\times10^{-4}$. The lowE discrepancy occurred inside
a trajectory. All 128 comparisons at the starting endpoints agreed.

Reusing the recorded forces in a separate arithmetic replay gave a
maximum final position error of $3.55\times10^{-15}$. This isolates
sensitivity of the recalculated forces. It does **not** demonstrate
reversibility with new physics evaluations.

## Optional interior probe grid

With `--grid-kicks` the rotation still advances continuous FP64
whitened coordinates $z$ and momenta $p$. Define

$$
Q(z)=2^{-24}\operatorname{rint}(2^{24}z), \qquad
K_h(z,p)=(z, p+h[g(Q(z))+z-c]).
$$

Here $c$ is the center of the harmonic rotation. Evaluate the physical
force and the pullback through the parameter map *at* $Q(z)$. Never
differentiate through rounding. The bound on each query displacement
is $2^{-25}$ in whitened units. The half rotations, raw force positions
in the trace, actual endpoint coordinates, foreground conditioning and
both endpoint energies use the original continuous state.

For each fixed $z$ the kick is a translation of momentum. This preserves
Lebesgue measure even for a discontinuous force, by integrating first over
momentum. A momentum flip conjugates it to its inverse. The same is true
of the exact oscillator rotation, so the symmetric composition with a
final flip is an involution in real arithmetic. Metropolis correction
uses the original full endpoint target and kinetic energy. No smoothness
of SimAll is needed. A finite precision path can still cross a probe cell
boundary on reversal. Always rerun the independent reverse block.

```sh
python -m modax_pe.reverse_detail out/stream reverse-detail.json
```

The report distinguishes actual reverse trajectories from fixed-force
arithmetic and counts disagreements between the two binary grids on the
forward and backward paths. Only compare the same kick across directions.
The separate foreground transition takes place after the HMC decision
and is excluded from the orbit reversal.
