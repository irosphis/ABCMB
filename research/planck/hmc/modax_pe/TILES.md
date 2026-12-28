# Reuse scratch space across wavenumbers

The [16-row modax gradient](BATCHES.md) required a 6,114,300,024 byte
temporary allocation and failed. A batch of 16 has 3,200 independent
physical modes. Each has a 500-point trajectory and four physical
sensitivities. Limiting simultaneous modes can bound temporary storage
while preserving the full line-of-sight inputs.

## Invariance and layout

At fixed cosmology the linear Fourier modes read the same background
and thermal history. The perturbation of one mode does not enter the
right-hand side of another. We can therefore partition the wave axis,
keep all cosmologies together, integrate each mode with all its original
time samples and scatter its requested fields back before projection.
No mode coupling in the projection or lensing calculation is omitted.

modax 0.9.0 constructs the component weights from NumPy arrays during
tracing. Replacing the wave vector by an arbitrary slice changes the
required tolerance ratios. [tiles.py](tiles.py) instead builds a common
list of weights from the existing [rescalings](reader.py). Let $n_r$
count the waves in tolerance tier $r$ and let $m$ be the number of
tiles. The compiled width is

$$
W=\sum_r \left\lceil n_r/m\right\rceil.
$$

Within each tier tile $i$ takes indices $i, i+m, i+2m,\ldots$ relative
to its first wave. For unused slots it repeats the final wave in that
tier. Every tile then has the same ordered rescalings and component
weights, even when one tier has fewer waves than tiles. The mapping
checks these identities before tracing. Padding receives distinct
out-of-bounds scatter keys with explicit drop behavior. All physical
slots must be written once. The solver and event functions see the
actual wave number, start, cut time and initial state in each slot.
Cold settings remain identical across iterations of a single JAX scan.

The ABCMB grid has 69, 120 and 11 modes in the three tiers. Four tiles
therefore require 18 + 30 + 3 = 51 slots each. They integrate 204 slots
for 200 physical modes, a 2% increase in slots. This is not a prediction
of the time increase. For 16 cosmologies and four independent tangent
copies, each tile still launches 3,264 trajectories in every regime.
This trades some parallelism for a smaller scratch buffer. The final
FP64 history alone still occupies 1,600,000,000 bytes.

## Host comparison

The [numerical record](tiles-host.json) uses the same input and reference
hashes as the [earlier storage test](layout-host.json). The host uses
JAX 0.8.1, modax 0.9.0, two Numba workers, a 0.03 maximum step and
the explicit stage loop with FP64. The solver uses the compact reader,
one direction per thread, the reduced late systems and a phase scan.
The first call can include Numba compilation. No CPU speed claim follows
from these calls.

| Wave tiles | XLA temporary bytes | History entries | Changed values | Changed counters |
|---:|---:|---:|---:|---:|
| 1 | 1,022,952,264 | 25,000,000 | Reference | Reference |
| 4 | 515,059,272 | 25,000,000 | 0 | 0 |

Both complete history buffers have the same SHA-256 checksum. The
checks cover two cosmologies, 200 modes, 500 times, 25 fields and five
columns, including the primal. All interval counters agree. XLA's host
temporary estimate excludes arguments, results and non-XLA allocations.
Only a physical GPU measurement establishes the board footprint.

## GPU comparison protocol

Use the same fresh directory, device monitor and data as in
[WIDE.md](WIDE.md). This flag only affects the joint modax calls.
The forward schedule, the CUDA control, model and projector are unchanged.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" wide "$WORK/positions.npz" --wave-tiles 4
cp gpu_samples.csv out/
JAX_PLATFORMS=cpu python -m modax_pe.compare_wide out wide.json
```

The timings include the work in padded slots. Reported counters refer
to the physical modes only. Check individual exit codes, completed
shapes, absolute differences in likelihood, relative changes in smooth
gradients and the same rows at eight and sixteen before drawing a
conclusion about throughput.
