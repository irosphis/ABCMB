# An alternate radial quadrature for response HMC

[Common grid derivation](../projection/COMMON-GRID.md) · [Dispatch](common_value.py) ·
[Input checks](test_common_value.py) · [Rolling scan](ROUND-PIPELINE.md)

The `--common-grid` switch changes the **numerical target** of an
experiment. The default response kernel evaluates the original moving
quadrature at every proposed state. The alternate kernel integrates
the same physical equations at the same settings and uses a rescaled
short-wave grid for spectra. It keeps a moving long-wave integral and
the original lensed sky conventions. Its Metropolis test always uses
the three Planck components at the selected quadrature, including the
unaltered SimAll lookup and all priors. There is no emulator, no
acceptance correction to the other finite quadrature and no
interpolation in the likelihood table.

## The domain of a fixed grid

Let $s_i$ be the ratio of the first source distance of the proposed
cosmology to the corresponding fiducial distance. The same fiducial
background fixes the operator before evaluating the first candidate.
Every chain uses the following row-local decision.

* For $|s_i-1|\leq 0.06$ use the common radial contraction.
* Else, for a finite, positive distance ratio, use the original moving
  projection at the proposed parameters. The perturbation histories are
  shared between both projections. If a batch needs this branch the
  moving projection runs on the whole batch, with its results selected
  only for the rows outside the domain.
* A failed ODE, invalid scale or nonfinite in-domain spectrum remains a
  computation error. There is no extra top-hat prior at the table edge.

Switching the entire batch's target when only one trajectory leaves the
domain would couple its Markov decisions to other chains. The row-local
mask avoids that dependency. The scalar ratio is recorded at every
proposal, even on rejection. The analysis requires a full set of valid
ratios and records the extrema and fallback count by chain. The
distance ratio is a diagnostic and never an input to an acceptance test
independent of the spectra.

## Invocation

Use the [32-chain layout](POPULATION.md) and a verified bank. Choose an
`ordered-` angular implementation so the common and moving terms have
the same potential and angular calculation. Run in a new directory.
Set the XLA budget according to the board. The table and both projection
implementations must fit together. The default radial table and its
products use FP64.

~~~bash
export XLA_CLIENT_MEM_FRACTION=0.90
python "$HMC/modax_pe/physical_run.py" response "$WORK" \
  --positions "$POSITIONS" --data "$DATA" --chains 32 --wide-endpoint \
  --pilot-bank pilot.npz --bank-sha256 "$PIN" --seed 728391 --blocks 48 \
  --endpoint-sky ordered-combined --pipeline-rounds apply --common-grid
~~~

Compare it to a fresh moving-grid run using the same response, seed,
metric, grouping and chain length. Keep the results separate. Common
random numbers make these runs dependent. Estimate the discretization
shift using the saved paired 768-state likelihood differences from
`modax_pe.common_report`. An independent CLASS chain provides a
separate reference for the cosmological model.

## Optional reduction of radial storage

Add **--single-tables** to the common-grid command to run a separate
mixed-precision target. This requires the common grid and a verified
response bank. The default and the moving endpoint are unchanged.

The program computes the master tables in FP64, narrows each wave tile
once using the same conversion as the [768-position replay](../projection/COMMON-GRID.md),
and retains the compact tables for the entire trajectory. The projection
casts the two radial contraction inputs to the stored dtype and requests
the highest matmul precision. It promotes the results before the physical
wave integration. The interpolation maps, native long-wave correction,
Wigner geometry, lensing, ODE integration, priors and likelihood remain
in FP64 on the acceptance path. An out-of-support proposal uses the
ordinary moving FP64 projection for its row in either format.

The conversion alone halves the resident radial table bytes. Both
formats coexist during conversion so peak memory also depends on
allocator reuse, compilation and other workspaces. The run records
both byte counts, reference hash, actual dtype and every proposal's
distance ratio. Analysis adds the suffix **-table32** and rejects an
inconsistent byte count. The command and restart signature distinguish
the two precisions. Do not treat changes in the discretized score as a
change in the HMC proposal alone. Use a separate output directory and
the same seed, metric, grouping and response choices in all three runs.

The [shared primary replay](PRIMARY-REPLAY.md) describes how to select
the higher-order primary interpolation for both the shared quadrature
and its exact moving-grid fallback. It also describes how to compare
alternative angular operators with one copy of the common grid.
