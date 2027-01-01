# Why the high-acceptance trajectories still move slowly

[Three live drifts](BAND-HMC.md) · [Fixed-response rotation](BINARY-HMC.md) ·
[Experimental live rotation](https://github.com/irosphis/ABCMB/blob/95ab7b37fb037af340df982c3127dbce6d51f711/research/planck/hmc/modax_pe/LIVE-ROTATION.md)

The eight-chain live-gradient run accepted 92.62% of physical proposals
between retained draws. In nine whitened coordinates, adjacent draws
still had mean correlation 0.437. The accepted transitions alone
contributed 0.373. In all three 32-chain fixed-response runs, almost
all of the residual positive correlation came from rejected steps.
This is a reason to evaluate an exact Gaussian rotation with fresh
physical derivatives.

## Measured transitions

Use the six physical parameters and three shared calibration parameters.
These are the nine coordinates that the foreground step leaves unchanged.
We checked exact equality on every rejected pair in the CSV files.
Each chain loses its first retained row as an endpoint because the
preceding state is outside the file. Repeated values stay in the data.

| Run | Pairs | Accepted | Accepted term | Rejected term | Mean lag, nine | Mean lag, six |
|---|---:|---:|---:|---:|---:|---:|
| [Live Verlet](BAND-HMC.md) | 3,064 | 92.62% | 0.3729 | 0.0637 | 0.4366 | 0.4319 |
| [Fixed, Kvaerno3](INFERENCE.md) | 9,184 | 81.01% | -0.0092 | 0.1879 | 0.1787 | 0.1611 |
| [Fixed, Rodas5P](INFERENCE.md) | 9,184 | 81.13% | -0.0077 | 0.1844 | 0.1767 | 0.1600 |
| [Fixed, binary](BINARY-HMC.md) | 9,184 | 81.04% | -0.0089 | 0.1852 | 0.1763 | 0.1608 |

The decomposition is additive before rounding. The accepted and
rejected terms both use the variance of all transitions. A large positive contribution can
come from rare rejections at large distances from the center.

Let $x,y$ be the parameter vectors before and after a round, with the
mean of both sets of endpoints subtracted. Use averages over adjacent
pairs within each chain and define

$$
 W=\tfrac12\langle xx^T+yy^T\rangle,\qquad
 K=\tfrac12\langle xy^T+yx^T\rangle,\qquad
 \bar\rho_1=\frac{1}{d}\operatorname{tr}(W^{-1}K).
$$

For the accepted and rejected terms, multiply each summand of $K$
by the respective decision indicator and keep $W$ fixed. This average
over whitened directions is invariant to nonsingular affine coordinate
changes. It measures linear persistence at lag one. Bulk ESS also
depends on subsequent lags and uses rank normalization.

## Check a slowly mixing direction on held-out chains

Maximize $v^T K v/(v^T W v)$ on the odd chains. Evaluate the selected
direction on even chains, centering and normalizing within the test
set. Repeat with the roles exchanged. Each cell gives the two results
in that order. Bulk ESS is divided by the number of retained draws
in the test set, including the first row of each chain.

| Run | Held-out lag | Accepted term | Rejected term | Bulk ESS / draw |
|---|---:|---:|---:|---:|
| [Live Verlet](BAND-HMC.md) | 0.494 / 0.506 | 0.426 / 0.454 | 0.067 / 0.051 | 0.356 / 0.352 |
| [Fixed, Kvaerno3](INFERENCE.md) | 0.322 / 0.305 | 0.092 / 0.057 | 0.231 / 0.248 | 0.534 / 0.535 |
| [Fixed, Rodas5P](INFERENCE.md) | 0.318 / 0.262 | 0.065 / 0.054 | 0.253 / 0.208 | 0.528 / 0.611 |
| [Fixed, binary](BINARY-HMC.md) | 0.305 / 0.278 | 0.076 / 0.051 | 0.229 / 0.227 | 0.501 / 0.582 |

The live run's accepted steps still contributed more than 0.42 to
each held-out lag. The corresponding values were below 0.10 in each
fixed-response run. The fitted directions can differ between halves.
The fixed runs share random keys and each population learned a common
frame during warmup. These splits test sensitivity to direction
selection. They do not give independent replications of the adaptation.

## Consequence for trajectory design

For a unit Gaussian with a fresh standard normal momentum, one
velocity Verlet step of size $e$ has determinant one and equal
diagonal entries $1-e^2/2$. The position coefficient of the
uncorrected proposal after $L$ steps is

$$
 \cos\!\left[L \arccos(1-e^2/2)\right].
$$

At $e=0.4$ and $L=3$ this is 0.354752, even with an exact force.
A reference rotation through $\pi/2$ has coefficient zero in a
matched Gaussian. Residual forces and the Metropolis decision change
the resulting lag. These simple coefficients explain why high
acceptance alone is insufficient.

The live control travels in 27 dimensions and then updates 18 nuisance
coordinates. The fixed runs travel in nine dimensions and update the
other 18 conditionally. They also differ in chain count, metric,
foreground transition, dynamics, initialization and numerical settings.
The table cannot isolate a causal effect of the gradient policy.
An informative next comparison holds the thermal controller, optical
path and chain count fixed and measures all 27 ESS rates. It should
still identify the change in orbit dimension.

## Reproduction

All four fits include lensed primary spectra, Plik TTTEEE, Commander
TT and the original SimAll EE table without lensing reconstruction.
Source files are private Drive objects with unchanged permissions.

| Run | Retained draws | SHA-256 from file metadata |
|---|---|---|
| [v221](https://drive.google.com/file/d/1Ffm0D8WdJ1BXwqM-qqUyN2LDUYxl38x1/view) | `ABCMB-v221-live-T4-direct-HMC-27.csv` | `942ea17da64fa250145184c4c838cf38d0d6480ff7a2648a9139b8a70e894b80` |
| [v222](https://drive.google.com/file/d/15xVIMgjfRUCo9KxFwtI-TU6rOERrC6K8/view) | `ABCMB-v222-combined-T4-split-HMC-27.csv` | `6d1608c9bb0126056119c2a5620e08b4bbb5d8681d104e84ab6fb5ad93a5f0ac` |
| [v226](https://drive.google.com/file/d/1UEInWEaY3ynKG4YpNsKkZ3N8GNeu2o6d/view) | `ABCMB-v226-kinetic-T4-split-HMC-27.csv` | `2b71c251765ea8ef8ad3598a46124db4a6a63a15e549954b1ebcf720744ad335` |
| [v242](https://drive.google.com/file/d/1FnFILCpvFaA_e3ZyvDgf1bO6oBw8jtng/view) | `ABCMB-v242-binary-T4-split-HMC-27.csv` | `ea5d6179120b85515af714b46e94af6d2b46f377e137f3dc2a9982dfa9803480` |

Two FP64 JavaScript reductions were run on the CSVs. One used a Cholesky factor
and shifted power iteration. The other orthogonalized the stacked
endpoint vectors and used Jacobi rotations. The training and held-out
lags and the two held-out contributions agreed to within 6e-13 over
16 direction fits (six or nine variables, two splits and four runs).
The following NumPy recipe uses the same definitions. It is provided
for reproduction and awaits execution in the Python environment.
Run from `research/planck/hmc` with the CSV files in the working
directory. The [ESS calculation](../diagnostics.py) uses split chains.

~~~python
from pathlib import Path

import numpy as np

from diagnostics import stats


def pairs(x):
    a, b = x[:-1].reshape(-1, x.shape[-1]), x[1:].reshape(-1, x.shape[-1])
    m = (a.mean(0) + b.mean(0)) / 2
    return a - m, b - m


def measure(x, ok, train):
    a, b = pairs(x[:, train])
    q, r = np.linalg.qr(np.vstack([a, b]), mode="reduced")
    if np.linalg.matrix_rank(r) < r.shape[0]:
        raise ValueError("Singular training covariance")
    u, v = np.split(q, 2)
    cross = u.T @ v
    _, axes = np.linalg.eigh(cross + cross.T)
    if train.all():
        terms = (2 * u * v).mean(axis=1)
        mask = ok[1:].ravel()
        return terms[mask].sum(), terms[~mask].sum(), terms.sum()
    y = x[:, ~train] @ np.linalg.solve(r, axes[:, -1])
    p, z = pairs(y[..., None])
    terms = (2 * p * z).ravel() / np.sum(p**2 + z**2)
    mask = ok[1:, ~train].ravel()
    return terms.sum(), terms[mask].sum(), terms[~mask].sum(), stats(y)[1] / y.size


for path in sorted(Path(".").glob("ABCMB-v*-T4-*-HMC-27.csv")):
    rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    c = int(rows["chain"].max())
    t = len(rows) // c
    assert c % 2 == t % 4 == 0
    np.testing.assert_array_equal(rows["chain"], np.tile(np.arange(1, c + 1), t))
    np.testing.assert_array_equal(rows["round"], rows["round"][0] + np.repeat(np.arange(t), c))
    names = "omega_b omega_c h tau ln1e10As ns A_planck calib_100T calib_217T".split()
    x = np.column_stack([rows[k] for k in names]).reshape(t, c, 9)
    assert np.isfinite(x).all() and np.isin(rows["accepted"], [0, 1]).all()
    ok = rows["accepted"].reshape(t, c).astype(bool)
    np.testing.assert_array_equal(x[:-1][~ok[1:]], x[1:][~ok[1:]])
    odd = np.arange(c) % 2 == 0  # Chain labels start at one.
    print(path, ok[1:].size, ok[1:].mean())
    for d in (9, 6):
        for train in (np.ones(c, dtype=bool), odd, ~odd):
            print(d, measure(x[..., :d], ok, train))
~~~
