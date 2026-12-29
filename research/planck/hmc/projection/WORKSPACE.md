# Bounding projection memory on a 15 GiB T4

[Wave loop](shared_sky.py) · [Limber integration](lens_map.py) ·
[Regression tests](test_bounded.py)

## Failure and implementation

At 3784b8eaa4ed, the FP64 T4 pipeline completed its forward computations
and integrated the first joint history at eight physical positions.
The call to the shared projector, with four positions per group and
five transfer columns, failed to allocate another 7,158,321,152 bytes.
The forward output remains usable. The failure prevented a complete
joint comparison in that process.

The input array of perturbations takes 800,000,000 bytes for
$5\times8\times200\times500\times25$ FP64 values. Counting only
this array misses two larger sources of pressure.

1. The original Python loop over radial panels lets the compiler schedule
   all thirteen refinements before their contractions. Together their
   dense FP64 fields have $5\times4\times4\times2496\times499$ entries,
   before interpolation derivatives, transposes or other workspaces.
   Every panel ultimately produces the same number of wave outputs.
   The bounded path selects its own sparse panel with a scalar
   `lax.switch` inside a sequential `lax.map`. It preserves the actual
   nonzero columns and multipole counts inside each branch. Only the
   small output is padded to the full multipole length. A checkpoint
   allows the adjoint to reconstruct one dense panel when needed.
2. The Limber power integrand is a function of one time $t$ and one
   multipole, with $k=(\ell+1/2)/\chi(t)$. A single dense FP64 array
   including six derivatives across four rows, 500 times and 3,761
   multipoles takes 421,232,000 bytes. Several such arrays can be live
   during the moving matter lookup. The bounded path generates
   the integrands for 25 times at a time. The original final trapezoid
   operates on the ordered array of all 500 integrands. The observer
   mask, moving recombination boundary, potential and interpolation
   formula follow the pinned ABCMB implementation.

## Host evidence

JAX 0.8.1 CPU temporary-byte estimates exclude inputs and outputs.
These figures do not measure peak device memory. The two rows are
different computations and cannot simply be added.

| Physical operation | Default bytes | Streamed bytes |
|---|---:|---:|
| Radial transform, four rows and five columns | 1,995,873,088 | 277,057,476 |
| Limber potential, two rows and six derivatives | 1,465,750,888 | 420,819,504 |

For the two direct ABCMB input histories the largest relative norm
discrepancy in the Limber potential was below $1.01\times10^{-15}$
and below $6.20\times10^{-15}$ for its six physical columns. Tests
also cover unequal sparse panels, both radial representations, the
transposed rule, a partial final time block and a moving initial time.

Append `bounded` after `bessel` in the pipeline command. For split
HMC select `--projection shared --bounded-sky`. This choice controls
workspace inside the shared projector. All chains, physical samples,
input directions, wave numbers and output angular modes remain present.
The independent moving FP64 acceptance calculation is unchanged.
