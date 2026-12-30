# A single FP64 evolution over sixteen cosmologies

This reader removes a second launch and a second traversal of integration
phases. Both modes use the same compiled modax functions, phase reductions,
adaptive settings, input arrays, output channels and ordering in k. One
launch per phase covers 16 × 200 trajectories. The serial control calls
the same functions with half as many trajectories twice using a device
loop and returns the joint history. Both feed the same moving, lensed
FP64 sky and the three 2018 likelihood components. The optical map still
runs in pairs to bound temporary storage.

A one-slot queue computes a background on the CPU while the GPU processes
the previous batch. This schedule requires independent physical positions.
A live Markov chain can only prefetch a different chain whose position is
already known. Any switch to the wider kernel in a production scan must
account for lost overlap as well as integration time.

## Numerical control

Use the 48 rounds by 16 chains of [the retained-state replay](../reference/PHYSICAL-PAIRS.md).
Each of the 768 states has all 27 parameters and a recorded set of scores.
Only the parameters, old scores, round numbers and source hash go to
the GPU worker. The first six groups also run the serial control. A
separate cold call precedes those comparisons. Alternate the order to
reduce sensitivity to clock changes. Check every saved channel and
the complete adaptive counters before projection.

The two full-width solves at each position share the unpacked inputs,
the moving output grid, the recombination history and all projection
settings. The nominal solve uses a maximum step of 0.03 in log scale
factor. For the refinement use 0.0075, scale the error tolerances by
0.04 and raise the step budget from 2048 to 8192. No modes, source
channels, physical switches or multipoles are dropped. Higher resolution
of the perturbation integrator alone does not address possible errors
in the thermal history, k or angular sampling, or the lensing integral.

The offline analysis reconstructs the original positions by round and
chain. It checks hashes against the CLASS control and verifies the
telescope of reweighted means from the retained endpoint to the new
nominal, the refined endpoint and the tighter CLASS computation.
The raw SimAll contribution is kept in every difference.

## Reproduce

Use the modax and Planck environment of [the FP64 endpoint](ENDPOINTS.md).
In a fresh directory with the HMC module on the import path, set
`BASE` and `TIGHT` to the extracted paired and tighter CLASS archives,
`DATA` to the Planck root and `UPSTREAM` to the pinned ABCMB sources.
Use the same 250 ms GPU monitor as for the inference run.

```bash
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.endpoint_batch \
  collect "$BASE/paired" positions.npz
bash "$HMC/modax_pe/suite.sh" "$DATA" "$UPSTREAM" endpoints positions.npz
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m modax_pe.endpoint_resolution \
  out "$BASE/paired" "$TIGHT/tight" comparison.json --bands-data "$DATA"
```

## Selecting the same layout in the HMC scan

For a [reused pilot](PILOT-BANK.md) pass `--wide-endpoint` to
`physical_run.py response`. The driver joins two groups of eight and
removes `--prefetch`, since no second group remains. The ordinary
response recipe joins four groups of four into two groups of eight
and overlaps the two. In both cases, the moving sky uses pairs.
Changing the grouping changes the restart signature. The wider mode
requires a fresh run. It does not alter the number of chains, the pilot
response, the transition law or the number of physical solves.
