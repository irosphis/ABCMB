# Phase-specific integration for physical response trajectories

[Step policy](step_limit.py) · [Device layout](reader.py) · [Tests](test_source_window.py)
· [Host measurements](response-host.json) · [Sampling driver](physical_run.py)

## Why a second integration schedule helps

The [anchored solver](ANCHOR.md) assigns each physical mode four copies.
Each carries the primal state and one derivative. The first copy supplies
both the physical history and its baryon response. The others supply
the cold matter, Hubble and optical-depth responses. They start each
interval with the primary state and their own incoming response.
Their embedded controller can select steps longer than the dense-output
ceiling without changing the stored primal history.

For log scale factor $t$, let $h$ be the trial step, $H=0.03$ the
ceiling and $s$ the first requested source time in the interval.
Before clipping to a physical switch, use

$$
 h_*=\begin{cases}
  \min(h,H) & \text{primary},\\
  h & \text{other copies in the two pre-fluid phases},\\
  \min\{h,\max(H,s-t)\} & \text{other copies after fluid entry}.
 \end{cases}
$$

Keep the adaptive rejection test, moving switches, output times and
saved fields. The first case follows from an extra save at the entrance
on the primary. The immutable table row modulo four identifies the
copies even after regrouping lanes for [zero optical-depth responses](PASSIVE.md).
A new step policy changes the discretization of a proposal derivative.

## Two physical cosmologies on the CPU

Both rows use 200 modes, 500 source times, 25 fields, a moving-grid
FP64 projection and Plik TTTEEE, Commander TT and raw SimAll EE.
No lensing reconstruction data enter the score. All variants skip
exactly inactive responses. The baseline releases the unsampled
prefix in each of the three additional trajectories.

| Policy for additional copies | Attempts over four copies | First two phases | Relative optical-depth history error | Largest scaled smooth gradient error |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 651,021 | 265,039 | 0 | 0 |
| Unrestricted in all phases | 559,366 | 206,755 | 0.023167 | 0.000009404 |
| Unrestricted in the two pre-fluid phases | 592,737 | 206,755 | 0.000003776 | 0.000009461 |

The history statistic is a Frobenius norm ratio to the baseline. The
last column is the maximum, over the two rows, of the Euclidean relative
error of the six-coordinate force after multiplying by the listed
parameter scales. It excludes the derivative of SimAll. Spectral
derivatives in the JSON use the $\ell(\ell+1)/(2\pi)$ weight before the
norm over channels and multipoles. The largest of their twelve relative
differences is $2.78\times10^{-4}$ for either variant.

Modes entering radiation streaming account for 99.999997% of the squared
optical-depth error in the unrestricted experiment. Keeping the late
ceiling removes this large local error while preserving the reduction
in the expensive 100-state system. The two early phases save 21.99% of
all attempts in those phases. Across all phases this saves 8.95%.
Counts alone give no timing guarantee.

All three runs agree exactly on primary histories, the first derivative
history, the primary adaptive counters, lensed spectra, component scores
and the likelihood derivatives at fixed spectra. A separate CPU
Cobaya/clipy process rescored six rows to within $2.28\times10^{-12}$
per component. This checks the adapter with the same likelihood library.
It does not validate the entire posterior or establish GPU precision.

## Reproduction

Use the input pair from [the passive control](PASSIVE.md) with the
locked CPU environment. Run each overlay in a separate process.

~~~bash
export MODAX_TARGET=cpu JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export XLA_FLAGS=--xla_cpu_enable_fast_math=false
for policy in baseline all hierarchy; do
  flags=(--source-window)
  if [[ $policy != baseline ]]; then
    flags=(--adaptive-followers "$policy")
  fi
  python -m modax_pe.step_limit "$policy-src" --selected-saves --directed --stage-storage "${flags[@]}"
  PYTHONPATH="$PWD/$policy-src:$PYTHONPATH" NUMBA_CACHE_DIR="$PWD/$policy-cache" \
    python -m modax_pe.trial_history dual.npz "$policy" --axis log --unrolled \
    --anchored --merge-saves --passive-tau
done
~~~

The sampling entry point accepts `--adaptive-followers` only with the optimized or core
physical schedules. It uses the two-phase variant only for the mixed
proposal. The full moving FP64 endpoint has its own generated kernel
and CPU background. The Metropolis decision still uses the original
SimAll table.
