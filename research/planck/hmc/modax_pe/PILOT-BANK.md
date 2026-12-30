# Separate derivative preparation from a physical production worker

For the [endpoint response](PILOT-RESPONSE.md), the derivative bank is
fixed before sampling. Neither the thermal derivatives, the modax
direction copies nor the shared moving projection have to be compiled
on every new allocation. The production process needs the six saved
spectral columns and their physical pilot positions. It still evaluates
the full FP64 thermal history, perturbations, lensing and Planck
likelihood at every proposed endpoint.

## Data boundary

```bash
python -m modax_pe.pilot_bank prepared/out/stream pilot.npz
sha256sum pilot.npz
```

Use a completed first block of a trusted 16-chain split run with fresh
columns. Pass the resulting absolute path as `--pilot-bank` and the
recorded digest as `--bank-sha256` to a new `--pilot-kicks` run. The
other flags are as in the response recipe. Record the producer's commit
and archive separately. Content hashes detect changes to the file.
The input must come from a trusted source.

The file contains only numeric arrays, including the UTF-8 metadata as
bytes. It includes 16 pilot input rows, their mixed spectra, six physical
spectral derivatives, components and force. The new process checks the
digest before decoding arrays, checks the pilot positions, priors,
coordinate conventions, original lowE value and force choice, replays
the score and its pullback, and computes the metric again. The runtime
report records the source options and preparation cost separately.
No Markov state, random keys, endpoint spectra or compiled executables
are imported. Keep preparation time in any first-use cost comparison.

## Host replay

For the 16 physical rows of the four-substep experiment, the compressed
archive was 8.2 MiB. On CPU the largest absolute component discrepancy
against the T4 record was 3.87e-12. The maximum discrepancy in a scaled
force component was 4.13e-13. The triangular metric factor differed by
5.11e-12 in relative Frobenius norm. This verifies the input and score
boundary. GPU startup savings and effective samples per second require
a separate production measurement.

## Physical runs

The [paired T4 results](LINEAR-RESPONSE.md) report the 16-chain
measurements with and without charging the original pilot derivative
call. They use the same prepared bank in both arms.
