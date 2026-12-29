# Changing the theory at the same 768 retained HMC positions

[Sampler and diagnostics](../modax_pe/PHYSICAL-HMC.md) · [Full paired result](physical-pairs.json) ·
[Band decomposition](physical-bands.json) · [Method](REWEIGHT.md)

Independent-chain comparisons and matched differences answer different
questions. The six marginal means of the split HMC run agree with the
old CLASS chain within 1.30 pooled Monte Carlo standard errors. Repeating
both calculations at the same sampled positions can resolve a smaller
difference, because the two estimates share the sampling fluctuations.

## Inputs and checks

The paired comparison used all 16 chains at 48 equally spaced
post-discard rounds from 129 to 505, with stride eight. All positions
are distinct. The spectrum is the one **retained** after the HMC
decision. Foreground amplitudes are the ones retained after the second
decision. Both theory paths use the same values for all 27 sampled
inputs. The independent CPU reference ran Cobaya with the original
CLASS configuration. Both likelihood implementations use clipy, in
separate NumPy and JAX processes.

Rescoring the saved ABCMB skies on the CPU agreed with all three stored
scores to within 5.23e-12. After the common normalization adjustment,
all log-prior differences were below 1.73e-13. Recomputing the lensed
sky using CLASS took 4,905 worker seconds including posterior evaluation
and spectrum retrieval. This is a numerical comparison against a
specified resolution of CLASS.

## Reweighting towards the original CLASS reference

Each shift is the estimated change of the mean in units of the sampled
ABCMB standard deviation. The error is the Monte Carlo standard error
of the **paired** change. It does not cover the uncertainty of a
numerical method.

| Parameter | Shift | Paired MCSE | TT contribution | TE contribution | EE contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| omega_b | −0.02459 | 0.01261 | +0.02483 | −0.05449 | +0.00416 |
| omega_c | +0.01943 | 0.01186 | +0.00148 | +0.03112 | −0.01095 |
| h | −0.01949 | 0.01231 | +0.00839 | −0.03911 | +0.00914 |
| tau | −0.03652 | 0.01138 | −0.01447 | −0.02139 | −0.00075 |
| ln(10^10 As) | −0.00577 | 0.01148 | +0.01345 | −0.01774 | −0.00100 |
| n_s | +0.03656 | 0.01153 | +0.04227 | −0.02216 | +0.01338 |

The three columns on the right refer only to Plik. The numeric record
also includes Commander and SimAll. The [likelihood path integral](spectral_shift.py)
uses the exact midpoint derivative of the quadratic Plik term in spectrum
space. Reassembling all bands and both low-multipole components
reproduced the total score difference to within 6.07e-12.

The total log-likelihood change ran from −0.8503 to +0.9890 and its
centered RMS was 0.31474. The component SDs for Plik, Commander and
SimAll were 0.31454, 0.00340 and 0.00375. SimAll changed in 525 rows.
Each parameter shift assigned to this term had magnitude below 0.00013
posterior SD. The weight-only Kish fraction was 0.9040 and the largest
normalized weight was 0.337% or less. These statistics exclude serial
correlation, which enters the paired errors through the influence ESS.

Absolute differences in lensed bandpower over multipoles 2–2508
reached 2.0345, 0.1486 and 0.0332 square microkelvin for TT, TE
and EE, respectively. The leading tilt contribution was +0.0645
posterior SD from TT at multipoles 1000–1499. Other bands cancel
much of it. A previous [resolution study](RESOLUTION.md) found this
band sensitive to CLASS resolution. Its contribution alone cannot
identify the responsible solver.

## Replay

Download both parts of the retained-position archive and unpack them
together.

[Part 1](https://drive.google.com/file/d/1EGsLACEU7EAYz0wCuk8l6ySmcLy9kd5x/view) · [Part 2](https://drive.google.com/file/d/1DvtRnQNmT-hxeGfbowtGkaw0Vg-NH4cQ/view)

Use the [isolated reference environment](README.md) for the first
command. It is needed only when starting from the raw sampler archive
instead of the paired spectra. Use CPU JAX with FP64 for the second.

```bash
export PYTHONPATH="$HMC:$HMC/reference:$HMC/..:$HMC/../../.."
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLIPY_NOJAX=1 \
  python "$HMC/reference/paired_stream.py" out/stream "$DATA" paired
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python -m reference.resolution_stream \
  paired physical-bands.json --bands-data "$DATA"
```
