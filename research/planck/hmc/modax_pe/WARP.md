# Keep one physical mode in a warp throughout the ODE

[Layout](endpoint_plan.py) · [Production reader](split_model.py) ·
[Width replay](warp_cost.py) · [Rolling queue](ROUND-PIPELINE.md) ·
[Entry point](RUN.md)

## Distinguish the three batch widths

The value-only modax reader orders threads by decreasing wavenumber
and then cosmology. Its FP64 interval kernels launch 32 threads per
block on the measured T4. With 16 cosmologies a warp executes two
neighboring modes. With 32 it executes one. The reader still integrates
independent states with their own acceptance tests, switch times and
adaptive step sizes. No cosmology reads a perturbation from another row.
A chain continues only from its own retained coordinate and spectrum.

The physical stages have different memory costs. Prepare the CPU
background and thermal history in pairs with the original compiled
function. Pack 16 pairs for the perturbation calculation. The
200-mode layout launches 6,400 independent systems in each interval.
Decode that history in pairs again for the full lensed line of sight.
An FP64 history with 25 fields at 500 times now occupies 640,000,000
bytes. The angular and radial workspaces retain the two-row layout.

For rolling execution, use 64 live chains in two disjoint groups.
The Gaussian metric and origin use 320 held-out starts. Replay the
16-row derivative pilot under its own recorded metric and recompute
the curvature in the live coordinates. The six extra diagnostic
background batches of the live-gradient scheduler are unnecessary
for a frozen pilot. The original 384 distinct positions suffice.
The ABI check reads all three compiled interval images before recording
a warp per mode. The CPU analysis verifies that layout a second time.

## What the experiment isolates

For a batch of 32, consider the four physical intervals one at a time.
If trajectory $(k,b)$ uses $n_{kb}$ iterations, a simple model of
active warp cost in lane slots is

$$
 L_W = 32 \sum_{g\in G_W}\max_{(k,b)\in g} n_{kb} .
$$

$G_{16}$ is formed separately for the first and second 16-row
launches. Each group includes two wavenumbers. In $G_{32}$ every
group contains 32 cosmologies at one wavenumber. The physical work
is $\sum n_{kb}$ in both layouts when the adaptive counters agree.
The maximum need not decrease. A cosmology with a long trajectory
can delay 31 other cosmologies, and the model omits divergence within
an iteration, memory effects and overlap of independent blocks.

For a 32-row launch, `--pipeline-rounds measure` includes a paired
width check before the live sampler. It encodes each physical group
once, then calls the same three modax images with either one full
grid or two half grids. Each row carries its original time array,
initial condition and tolerance tier. The device compares every saved
history entry before discarding it. The report contains changes in
adaptive counters, padded slots, synchronized first calls and four
alternating warm pairs per group. The width check excludes the host
background, sky, score and sampler. The separate end-of-run comparison
uses the same evolution width in both scan orders.

## Run

Follow [the environment and bank instructions](RUN.md). Use
`--endpoint-rows 16` in place of the existing `--wide-endpoint`
for the former width. Existing invocations still work. A width of
32 requires the moving FP64 projection. Use `apply` in place of
`measure` to omit the timing controls.

~~~bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.90
python -m modax_pe.physical_run response "$WORK/warp" --install \
    --positions "$POSITIONS" --data "$DATA" --pilot-bank pilot.npz --bank-sha256 "$PIN" \
    --chains 64 --endpoint-rows 32 --pipeline-rounds measure \
    --linear-response --multiple-try --endpoint-sky spin-grouped \
    --blocks 32 --seed 472331
~~~

The selected sky combines the [exact polarization support](../projection/SPIN.md)
with the time-swept potential and [grouped Wigner sum](../projection/ANGULAR-BATCH.md).
The likelihood uses lensed spectra, Plik TTTEEE, Commander TT and the
unmodified SimAll EE table. No lensing reconstruction data enter these
runs. The kick uses the frozen physical response. Every proposed
position receives a new full physical spectrum before the MH decision.
The width experiment changes the population, pilot covariance and
random draws relative to the [earlier 32 chains](MULTIPLE-TRY.md).
Use the paired width experiment for causal timing statements.
