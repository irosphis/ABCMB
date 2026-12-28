# Simultaneous mode batches with the physical Planck score

[T4 results](BATCHES.md) · [Synchronized timings and residuals](batches.json)

The [driver](wide.py) evaluates 8, 16 and 32 distinct cosmologies for
the forward problem and 8 and 16 with four perturbation sensitivities.
There are 200 modes per cosmology. The first eight positions are common
to every launch. All positions come from the [historical replay](ENSEMBLE.md).
Use a separate output directory from the two-chain experiment if the
latter was already completed.

## Boundaries

1. The driver constructs the native ABCMB background and HyRex histories
   on CPU in pairs. It encodes them on the GPU. Each pair keeps its own
   time grid, physical parameters, thermal history and derivatives.
2. The packed arrays are concatenated on the cosmology axis. A single
   call advances the full batch, with all modes present. CUDA gives
   a mode to a cooperative warp group. The modax reader uses a separate
   compiled solver per regime and recycles the scratch histories with
   a scan over the regimes. A scan step covers every physical row in
   the batch. The returned tensor has shape
   `(1 or 5, batch, 200, 500, 25)`. Its FP64 size alone reaches
   1,600,000,000 bytes at 16 cosmologies with sensitivities.
3. Each pair reads its own slice of that tensor to construct the
   source table, lensed spectra and, where requested, six spectral
   derivatives. The final score has four components and its smooth
   gradient has 27 entries. Both the projection and evolution use
   FP64. LowE is included in the score and excluded from the derivative.
4. The measurements include synchronization, host transfers and
   checking all mode counters. They exclude writing results. The first
   call for each shape includes new compilations and any reusable
   code or assets from preceding shapes. The board sampler and JAX
   record different quantities. These processes grow the BFC
   memory pool on demand and report its own high-water mark
   separately from the sampled whole-board maximum.
   Compare the implementations within this experiment. Each row
   includes the compiler's memory analysis of the actual launch shape.
   Its static temporary allocation excludes the live projection tables,
   other inputs and outputs, and private solver storage.

With the reduced reader, the solver returns only the evolving saved
fields for the two late regimes. The reader first checks that all
copies have identical primals and counters, merges the directions
and discards the two padding samples. Only then does it restore the
constant fields from the segment entrance, including their derivatives.
This avoids scattering into a full saved array per copy. The full
terminal state still passes to the next physical regime. The
[regression test](test_frozen.py) compares the old and new layouts
byte for byte, including a padded direction group.

## Running

Follow [DIRECT.md](DIRECT.md) to set up the checkout and GPU monitor.
Supply positions.npz from [ENSEMBLE.md](ENSEMBLE.md) as the sixth
argument to the suite to enable these measurements after the direct
HMC controls. Keep the time to prepare the inputs separate from
perturbation-only timing. The optional seventh and eighth arguments
select the number of directions per thread and full or reduced
late equations for the wide modax experiment. The preceding two
arguments configure the two-chain experiment separately.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" direct \
    "$WIDTH" "$HIERARCHY" "$WORK/positions.npz" "$WIDE_WIDTH" "$WIDE_HIERARCHY"
cp gpu_samples.csv out/
JAX_PLATFORMS=cpu python -m modax_pe.compare_wide out wide.json
```

To run only the physical batch comparison after the two-chain scan,
use the [standalone driver](wide.sh) with the same telemetry sampler
and a fresh directory.

```bash
bash "$HMC/modax_pe/suite.sh" "$DATA" "$WORK/upstream" wide "$WORK/positions.npz"
```

The [wave tile option](TILES.md) reuses temporary storage across
disjoint groups of physical modes, while retaining every time sample.

The default uses a phase scan, one column per thread and reduced late
systems. Both drivers use the BFC allocator. The optional final
argument `probe` runs a separate JAX platform allocator query outside
the timed benchmark.

At revision `3a3aee83`, both platform allocator jobs exited 139
during the first eight-row measurement. The controlled repeat at
`f53e9d1f` returned no allocator statistics in the isolated probe.
With the query removed, the CUDA job completed the eight-row evolution
and the first two projections, then failed inside the third pair's
projection call in the Equinox JIT wrapper. In a fresh process on
the same T4, the BFC run completed every projection and the join.
A separate Python placement check then rejected a NumPy copy of
the mode counters. We now retain the GPU counters in the output and
use the host copy only for status inspection. We also release the
per-pair input buffers after packing, retaining each pair's save grid.
The device failure is localized to a dispatch path. The trace alone
does not identify a bug inside Equinox or the native CUDA runtime.

The [comparison](compare_wide.py) restores the four-row files that
were written after timing. It checks the input row order across methods,
compares full scores and also checks the common rows after changing
batch size. Check widecuda.exit, widemodax.exit and the recorded
completeness fields before interpreting the results. In the separate
CPU reference environment run

```bash
CLIPY_NOJAX=1 python "$HMC/reference/verify_saved.py" "$DATA" wide-cobaya.json \
    out/wide*/*.npz
```

A score batch measures actual theory and likelihood work. There is
no Markov chain, random proposal or effective sample count in this
experiment. Success at a particular batch size does not determine the
largest number of chains the board can support.

## Controlled host comparison of the storage order

The [two pinned builds](layout-host.json) read the same ABCMB input
arrays. The host runs use Python 3.12, JAX 0.8.1, modax 0.9.0, FP64,
two Numba workers, a 0.03 step ceiling and the explicit stage loop.
Both use one physical direction per thread and 103, 34 and 7 active
variables as the hierarchy changes. Each trial covers two cosmologies,
200 modes per cosmology, 500 samples, 25 fields and five columns.
We compare every one of the 25 million values. The earlier build is
`75177fe7` and the new one is `3a3aee83`.

| Mode of traversing the four regimes | Earlier XLA temporary bytes | New XLA temporary bytes | Unequal entries | Largest absolute change |
|---|---:|---:|---:|---:|
| Unrolled | 1,415,828,072 | 1,218,651,688 | 513 | 8.89e-16 or less |
| Scan | 1,180,521,664 | 1,022,952,264 | 0 | 0 |

The scan gives an identical SHA-256 digest of the history in both
revisions. The unrolled primal is unchanged. The largest relative L2
difference among its derivative columns is below 1.02e-22. All four
runs have identical counters for every mode and interval, with 208,013
attempts and 7,316 rejections per trajectory copy in aggregate. Changing
from unrolled to scan within either revision changes the arithmetic
order. The largest relative L2 change over its five columns is below
3.53e-14. CPU temporary allocations cannot establish the GPU peak.
