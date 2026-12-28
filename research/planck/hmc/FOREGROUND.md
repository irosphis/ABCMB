# Refresh 18 foreground amplitudes per direct sky solution

[Conditional kernel](foreground.py) · [Joint sampler](run_tangent.py) · [Fixed-sky check](foreground-check.json) · [CPU replay](reference/pilot-replay.json)

The full Planck 2018 run has six cosmological parameters, three free
calibrations and 18 other nuisance parameters. After each corrected
[HMC step](TANGENT.md) the optional --foreground update holds the
first nine fixed. The spectrum is the one just computed if the HMC
proposal was accepted, otherwise the one already on file. The operation
needs no additional Boltzmann solution.

## Conditional model

Write $a$ for the 18 physical amplitudes and $u$ for the same vector
with one entry changed,

$$
u_{\rm cross}=\xi_{\rm SZ,CIB}\sqrt{A_{\rm SZ}A_{\rm CIB}},
\qquad J(a)=|\partial u/\partial a|=\sqrt{A_{\rm SZ}A_{\rm CIB}}.
$$

With the other template shapes fixed, the binned Plik prediction is
affine in $u$. A JAX Jacobian evaluated once on the pinned clipy model
extracts the columns of the foreground design. Split those columns by
frequency pair into $T$. Calibration factors form a sparse mixing matrix
$B$ so that the calibrated design is $TB$. In this data release there
are 29 nonzero template and frequency combinations. The constant
foreground contribution and calibrated CMB enter a residual $r$.
For inverse bandpower covariance $W$, the conditional quadratic has

$$
 H=B^T(T^T W T)B+P,\qquad g=B^T(T^T W)r+b.
$$

Here $P,b$ encode the Gaussian foreground priors, including the
joint SZ term. The two parenthesized matrices are fixed. The full
likelihood and physical prior in [target.py](../target.py) continue
to define the endpoint density.

## Proposal density and correction

At fixed sky and calibration draw a finite batch from
$N(H^{-1}g,H^{-1})$ in $u$. Select the first draw that satisfies the
physical bounds, or stay at the previous state if the entire batch
misses the support. The probability of the latter event depends only
on the fixed coordinates. Given success the proposal is independent
of the old amplitudes. The density in physical coordinates satisfies

$$
 \log q(a)=\log J(a)-\tfrac12(u-H^{-1}g)^T H (u-H^{-1}g)+C.
$$

The unknown truncation constant cancels. The log Metropolis ratio is
the new minus old full physical log density plus $\log q(a)-\log q(a')$.
The proposal priors influence this ratio via $q$. They do not enter the
target a second time. For an exactly affine calibrated model the ratio
reduces to $\log J(a)-\log J(a')$. We test that identity separately
while evaluating the full likelihood for every proposal.

The update takes place in physical coordinates. A fixed lower triangular
factor of the HMC covariance preserves the first nine whitened
coordinates. After acceptance the driver recomputes the HMC log
Jacobian and force. The checkpoint includes the retained spectrum.
Restoring it checks that scoring that spectrum reproduces the saved
density components. The two invariant kernels compose in fixed order.
Each has its own random stream. Samples are saved after both decisions.

## Validation

At the first initial ABCMB sky of the four-chain run (seed 218457),
using one CPU JAX process, four chains of 2048 conditional moves
accepted 89.14% and had zero empty batches of 512 draws. The largest
absolute difference between the direct Metropolis ratio and the
simplified log-Jacobian ratio was $1.21\times10^{-11}$. After discarding
512 positions per chain, the worst rank-normalized split R-hat was
1.00097, minimum bulk ESS was 3215 and minimum tail ESS was 2183
rounded to the nearest integer.

An independent NumPy importance sampler generated 1,572,864 Gaussian
vectors from the same conditional quadratic. Of these, 34,376 were
in support. The weights $1/J$ gave an effective sample size of 32,650.
The maximum difference of the 18 means in pooled MCSE units was 1.59.
This checks conditional sampling, with the same design and covariance
in both calculations. It cannot establish cosmological mixing.

A separate two-chain pilot used the [CLASS worker](reference/class_worker.py)
with [Cobaya settings](reference/README.md). An initial three rounds
continued for another three after a process restart. The [replay](reference/pilot-replay.json)
reconstructed 12 HMC tests (11 accepted), 12 foreground tests (12
accepted) and checked the retained spectra. The largest log-likelihood
component error was below $5.3\times10^{-12}$.

## Commands

From research/planck with the [JAX setup](TANGENT.md#reproduction),
point PILOT to the four-chain output directory containing the fixed
coefficient file, its digest and the initial direct spectra.

~~~sh
JAX_PLATFORMS=cpu python hmc/check_foreground.py --data "$PLANCK_DATA" \
  --seed "$PILOT/seed.npz" --out conditional.json --steps 2048 --candidates 512
JAX_PLATFORMS=cuda,cpu python hmc/run_tangent.py --data "$PLANCK_DATA" \
  --out joint --anchor-from "$PILOT" --foreground 512 --rounds 2048
~~~

For a CPU control use the separate [CLASS environment](reference/README.md#reproduction).
The worker loads the complete model in a process with CLIPY_NOJAX set.
It returns raw CLASS spectra and the Cobaya components. The physical
prior is adjusted by its explicit normalization constant to use the
same convention as the GPU target. The JAX process checks all four
values for every endpoint, then uses the worker values for HMC. The
conditional update itself uses JAX clipy. The control shares the
proposal, so the independent Cobaya random-walk chains remain useful.

~~~sh
export JAX_PLATFORMS=cpu
python hmc/run_tangent.py --data "$PLANCK_DATA" --anchor-from "$PILOT" \
  --out class-pilot --seed 3182054 --chains 2 --rounds 3 --block 2 --audit 6 \
  --foreground 512 --reference-python .class-env/bin/python --reference-workers 1
python hmc/run_tangent.py --data "$PLANCK_DATA" --resume \
  --out class-pilot --seed 3182054 --chains 2 --rounds 6 --block 2 --audit 6 \
  --foreground 512 --reference-python .class-env/bin/python --reference-workers 1
python hmc/reference/replay_tangent.py --data "$PLANCK_DATA" \
  --gpu class-pilot --out class-replay.json
~~~
