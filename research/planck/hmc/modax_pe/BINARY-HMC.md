# Binary hydrogen step control in the full Planck posterior

[Step rule](THERMAL-CLOCK.md) · [Previous chains](INFERENCE.md) ·
[Batch width](WARP.md#t4-observer-results-at-164-modes) ·
[Corner plot](https://drive.google.com/file/d/1DpThBisiy3jH7FCwjitEiYlQQIC7niLA/view) ·
[CLASS overlay](https://drive.google.com/file/d/1gj4jog48aJvTgEcOK1KaKTO7Oln7DCyl/view) ·
[All 27 parameters](https://drive.google.com/file/d/1FnFILCpvFaA_e3ZyvDgf1bO6oBw8jtng/view)

**Keep the binary clock as an option for numerical repeatability.**
The largest log-ratio discrepancy in a fresh reverse solve fell from
0.00150 to 2.05e-12 on the last 256 trajectories of each run. Warm
throughput fell by about 2.2%. The largest cosmological mean shift
was 0.007 posterior standard deviations in this comparison.
There is no measured speed advantage over unrounded hydrogen Rodas5P.

## What is held fixed

Each run used 32 chains on one Tesla T4, 384 rounds, 96 discarded rounds
and 9,216 retained draws including repeats. The input seed was 728391.
The same 16 physical Jacobians supplied a fixed spectral response for
the kicks. Each proposal evaluated a new lensed ABCMB spectrum at 164
physical wave numbers, followed by full Plik TTTEEE, Commander TT and
the original SimAll EE table. The likelihood for lensing reconstruction
was off. There are six flat LCDM and 21 nuisance parameters. Both runs
use the same uniform prior in $h$. The first 64 discarded rounds set the
frame separately for each population.

The two runs differ in the proposed hydrogen step widths. The binary
rule keeps eight fractional significand bits of the proposed duration.
The states, reaction rates and error test use FP64. The mixed precision
of the perturbations and projection is the same in both runs.
This comparison uses the one-step split kernel. The cost of computing
a new physical Jacobian each drift is measured [separately](BAND-HMC.md).

## Efficiency and stability

| Quantity | Rodas5P | Rodas5P with binary widths |
|---|---:|---:|
| Accepted physical moves, all 12,288 | 9,881 | 9,869 |
| Accepted foreground moves, all 12,288 | 12,067 | 12,063 |
| Accepted physical moves after discard | 7,478 | 7,471 |
| Accepted foreground moves after discard | 9,049 | 9,040 |
| Median warm proposals/s | 37.24 | 36.42 |
| Time in sampling blocks, s | 329.69 | 341.22 |
| Program through forward sampling, s | 721.10 | 799.3 |
| Maximum rank split R-hat | 1.00369 | 1.00317 |
| Minimum bulk ESS over 27 parameters | 5,384 | 5,435 |
| Minimum tail ESS | 4,958 | 5,332 |
| Minimum bulk ESS per sampling second | 16.33 | 15.93 |
| Minimum bulk ESS per program second | 7.47 | 6.80 |

The program clock covers initialization and in-process compilation.
The Colab setup, reusable CUDA build, pilot bank, reverse replay and
downloads are excluded. The sessions ran on different T4 allocations.
The small timing difference cannot be assigned solely to step control.

The [Gaussian proposal-density check](endpoint_balance.py) reproduced
all 12,288 binary decisions from saved endpoint data. The maximum
log-ratio discrepancy was 2.28e-13 or less. The fresh reverse calculation
also re-evaluated the physics. A repeatable endpoint identity and a
stable numerical solve test different properties.

Using the same random keys in two separate runs does not keep their
states synchronized. Their physical decisions first differed at round
14. The retained traces differ on 899 physical decisions and 187
foreground decisions. Those counts include subsequent differences in
the state and fitted frame. They cannot estimate a per-input failure
probability for the controller. See the [same-input comparison](THERMAL-CLOCK.md#neighbouring-inputs-on-a-t4)
for the local sensitivity.

## Cosmological parameters

H0 is in km/s/Mpc. SD denotes the posterior standard deviation. The
central interval spans the empirical 16th and 84th percentiles.
The first two offset columns are binary minus unrounded. The last
column compares the binary run with the original CLASS resolution.

| Parameter | Mean | SD | Central 68% | Shift / original SD | Paired MCSE units | CLASS MCSE units |
|---|---:|---:|---:|---:|---:|---:|
| omega_b | 0.0223446 | 0.0001527 | 0.0221914–0.0224956 | -0.00464 | -0.71 | -0.09 |
| omega_c | 0.120171 | 0.001364 | 0.118789–0.121534 | 0.00178 | 0.29 | 2.01 |
| H0 | 67.2687 | 0.6090 | 66.6543–67.8870 | -0.00191 | -0.30 | -2.25 |
| tau | 0.0546469 | 0.007670 | 0.0470596–0.0621030 | 0.00227 | 0.42 | 1.31 |
| ln1e10As | 3.04485 | 0.01578 | 3.02925–3.06044 | 0.00003 | 0.01 | 1.28 |
| ns | 0.963745 | 0.004354 | 0.959390–0.968022 | 0.00695 | 0.90 | -3.11 |

For each chain $c$, let $d_c$ be the mean of its 288 binary draws minus
the corresponding unrounded mean. The paired standard error is
$s(d_c)/\sqrt{32}$, with the usual sample standard deviation across
chains. It includes the correlation due to shared random keys and
treats the two fitted frames as fixed. It is a diagnostic from one
pair of populations. It omits between-population training variability.
The largest standardized difference among all 27 coordinates is 2.003
paired standard errors for `calib_100T`, or 0.01498 posterior SD.
The largest absolute change in the six-dimensional correlation matrix
is 0.00668 for $h$ and $n_s$.

The independent CLASS comparison uses the quadrature sum of the two
mean standard errors. The tilt offset of −0.0773 binary SD still
exceeds three combined standard errors. The earlier
[paired CLASS resolution check](INFERENCE.md#testing-the-offset-on-the-actual-hydrogen-chain)
used unrounded positions. Its estimated correction cannot be silently
transferred to this chain. A completed higher-resolution independent
chain is needed to close that comparison.

## Reproduce

Use the [input guide](RUN.md) and separate work folders. The hydrogen
control used [208527b](https://github.com/irosphis/ABCMB/tree/208527b8b86adc91a18c57fcbdae903744cfcd4a).
The binary arm used [6ccff1d](https://github.com/irosphis/ABCMB/tree/6ccff1d95ce37b1443bbf0b589d13bcc10782722).

~~~bash
RUN=research/planck/hmc/modax_pe/planck2018.sh
bash "$RUN" combined164 "$INPUTS" "$CONTROL" --thermal-rodas hydrogen --install
bash "$RUN" combined164 "$INPUTS" "$BINARY" --thermal-rodas binary --install
~~~

The linked CSVs contain retained draws only. Their order is round then
chain, with rounds 97 to 384 and chain indices starting at one.
The 64-chain width result and the Kvaerno3 calibration are included as
controls. Only the rows labeled `Cobaya-CLASS-HMC` enter the CLASS
comparison. SHA-256 values are from the Drive metadata. File permissions
are unchanged.

| Retained CSV | Bytes | SHA-256 |
|---|---:|---|
| [ABCMB-v222-combined-T4-split-HMC-27.csv](https://drive.google.com/file/d/15xVIMgjfRUCo9KxFwtI-TU6rOERrC6K8/view) | 5873051 | `6d1608c9bb0126056119c2a5620e08b4bbb5d8681d104e84ab6fb5ad93a5f0ac` |
| [ABCMB-v226-kinetic-T4-split-HMC-27.csv](https://drive.google.com/file/d/1UEInWEaY3ynKG4YpNsKkZ3N8GNeu2o6d/view) | 5874157 | `2b71c251765ea8ef8ad3598a46124db4a6a63a15e549954b1ebcf720744ad335` |
| [ABCMB-v242-binary-T4-split-HMC-27.csv](https://drive.google.com/file/d/1FnFILCpvFaA_e3ZyvDgf1bO6oBw8jtng/view) | 5873599 | `ea5d6179120b85515af714b46e94af6d2b46f377e137f3dc2a9982dfa9803480` |
| [ABCMB-v231-fused-T4-split-HMC-27.csv](https://drive.google.com/file/d/1DA-A8ol7krDEpZ9ynGzwLeJOmj1jxqvk/view) | 11758492 | `7f01136e05586c68b11bb541777706f928188e7c9bb0c1074bf8941625187bd8` |
| [ABCMB-CLASS-HMC.csv](https://drive.google.com/file/d/1m-puQM-5s2BA8ETYrjBNwKONJKOkN59K/view) | 13761 | `8c228dac17bf2d594a01c851d2e4c65b84c2e8f898a66686414475710ab21b59` |

The following NumPy recipe reproduces the paired comparison from the
two 32-chain hydrogen CSVs. Set `PYTHONPATH` to the HMC directory for the
[rank and ESS definitions](../diagnostics.py).

~~~python
import numpy as np
from diagnostics import ess, stats


def read(path):
    x = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8")
    np.testing.assert_array_equal(x["chain"], np.tile(np.arange(1, 33), 288))
    np.testing.assert_array_equal(x["round"], np.repeat(np.arange(97, 385), 32))
    return x.reshape(288, 32)


a = read("ABCMB-v226-kinetic-T4-split-HMC-27.csv")
b = read("ABCMB-v242-binary-T4-split-HMC-27.csv")
assert a.dtype.names == b.dtype.names and len(a.dtype.names[11:]) == 27
for field in ("accepted", "foreground_accepted"):
    print(field, np.count_nonzero(a[field] != b[field]))
for name in a.dtype.names[11:]:
    x, y = a[name], b[name]
    diff = y.mean(0) - x.mean(0)
    se = diff.std(ddof=1) / np.sqrt(diff.size)
    mcse = y.std(ddof=1) / np.sqrt(ess(y.T.reshape(64, 144)))
    print(name, y.mean(), np.quantile(y, [0.16, 0.84]), mcse,
          diff.mean() / x.std(ddof=1), diff.mean() / se, *stats(y))
~~~

The paired means and diagnostics above were recomputed directly from
the two CSVs with an independent numerical reduction. Its binary R-hat,
minimum bulk ESS and minimum tail ESS match the original Python
analysis to the displayed precision. The NumPy snippet is a reproduction
recipe. The complete binary checkpoint archive and separate per-sky
Cobaya replay had not been verified when the execution host disconnected.
Only the retained CSVs, saved plots and recorded summary numbers are
used here. The endpoint checks require the original checkpoint files
or a new run.
