# Reducing the early hierarchy without truncating the physical modes

[Matrix counts](hierarchy-work.json) · [Host audit](early-host.json) ·
[Active equations](frozen.py) · [Sensitivity grouping](groups.py) ·
[Matched GPU protocol](regime_cost.py)

## Which work is necessary?

The ABCMB equation generator originally compiled a 103-state union of
all regimes. Its Jacobian includes dependencies from equations that
cannot be active simultaneously. The later regimes already had two
smaller implementations. Until the massive-neutrino fluid switch,
three more coordinates are stationary. Put the evolving variables
in $x$ and the stationary variables in $c$. During that interval

$$
\frac{d}{dt}\begin{pmatrix}x\\c\end{pmatrix}
=\begin{pmatrix} A & B\\0&0\end{pmatrix}
\begin{pmatrix}x\\c\end{pmatrix}.
$$

In a Rosenbrock solve the lower block of the shifted matrix is a
multiple of the identity. The stage increments of $c$ vanish. The
upper system still needs $Bc$ and its directional derivative
$B\,dc+(dB)c$. In this hierarchy indices 100 and 101 feed metric
derivatives. They become per-mode parameters, with **entry tangents**,
while all three coordinates return to the state at the next switch.
There is no assumption that an entry value or tangent vanishes.

The first two intervals use a common 100-state callback. It keeps
the UFA branch explicit, removes the fluid and RSA branches and
recomputes sparsity from the remaining expressions. The switch clocks
and their derivative corrections still run outside the callback.
For an error vector with $m$ active coordinates and $N-m$ exact zeros,
multiplying the active normalized errors by $\sqrt{m/N}$ preserves
the original root-mean-square error. A new matrix ordering and a
new floating-point reduction can still change individual time steps.

## Count work before interpreting wall time

[structure.py](structure.py) extracts the sparse hierarchy from the
pinned DISCO-EB kernel for the CMB observables. It analyzes both models
with the same modax approximate minimum degree ordering. Counts refer
to a single mode and one attempted eight-stage Rodas5P step. For four
tangents assigned to $r$ copies of a primal, there are $8(4+r)$
triangular solve pairs. Multiplying by the off-diagonal slots of the
combined LU factors gives the last column. It excludes factorization,
Jacobian construction, derivative products, dense output and memory
cost. It is a structural count, not a timing forecast.

| System | States | Jacobian entries | Colours | LU entries | Copies | Off-diagonal terms |
|---|---:|---:|---:|---:|---:|---:|
| DISCO reference | 98 | 365 | 17 | 497 | 2 | 19,152 |
| ABCMB union | 103 | 431 | 20 | 597 | 4 | 31,616 |
| ABCMB early | 100 | 346 | 18 | 491 | 4 | 25,024 |
| ABCMB early with state budget | 100 | 346 | 18 | 491 | 2 | 18,768 |
| ABCMB fluid with state budget | 34 | 144 | 14 | 177 | 1 | 5,720 |
| ABCMB streaming with state budget | 7 | 34 | 6 | 38 | 1 | 1,240 |

The optional budget uses DISCO's limit of 330 primal plus sensitivity
states per thread. For $m$ active coordinates the requested width is
$\max(1,\lfloor 330/m\rfloor-1)$, capped by the four actual directions.
Packing two or four tangents reduces duplicate work and increases
thread-local storage. The fastest width can depend on the GPU and batch.

## Host results

The double-precision run used two complete cosmologies, the original 200
modes, 500 moving times and 25 fields, one primal and four directional
columns. The fixed one-direction policy was used in both runs. All 400
trajectories completed. Out of 25 million floating-point entries,
19,924,247 changed at some precision. Relative Euclidean differences
were $7.40\times10^{-9}$ for the value and $8.57\times10^{-7}$,
$9.71\times10^{-7}$, $1.05\times10^{-7}$ and $3.49\times10^{-8}$
for the four tangents. The maximum **absolute** difference was 3.379
on the first tangent of state 101 at mode 198, $k=3.4484$ inverse Mpc,
after the early interval. This lies in the matter-transfer extension
beyond the 184 primary modes. It still matters for lensing.

The number of attempts changed from 208,013 to 208,000 and rejections
from 7,316 to 7,308. Fifteen modes had a changed status counter.
Neither early interval changed a counter. Four fluid and twelve
streaming intervals changed, with overlap between modes. The XLA
temporary allocation estimate fell from 1,022,952,264 to 930,382,024
bytes. It is a host estimate. The two runs have different compiler
cache histories, so their first-call times do not measure a speedup.
The [tests](test_frozen.py) exercise all original state basis vectors,
complex perturbations of coefficients, both early gates and restoration
of the saved outputs. Projected spectra, scores and GPU register costs
need their own measurements.

## Use

Set `Options(early_system=True, drop_frozen=True, compact=True)` to opt in.
The sensitivity budget and a fixed direction width are mutually exclusive.
The split sampler accepts `--early-system` and
`--sensitivity-budget 330` on its force path only.

With the pinned ABCMB, DISCO and modax dependencies, follow
[DISCO.md](DISCO.md) to prepare the fixture and import paths. In the
GPU protocol the first three arms have the same ungrouped save layout.
Each arm warms once, then six eight-row batches run in all six possible
orders. The time for evolution is synchronized separately from the
projection and score. For the force comparisons the reference is the
windowed pipeline on the same input. This also checks that the ungrouped
union reproduces the windowed calculation. Compare board memory only
for the whole process because the allocator high-water mark persists.

```bash
PYTHONPATH="$HMC/forward:$PYTHONPATH" python -m modax_pe.structure hierarchy-work.json
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" pipeline "$WORK/positions.npz" 4 2 6 "double single" regimes
python -m modax_pe.compare_pipeline out "$BASELINE/out" comparison.json
```
