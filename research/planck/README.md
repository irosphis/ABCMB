# ABCMB and Planck in a compiled Metropolis loop

The [32-chain Planck analysis](hmc/modax_pe/PLANCK-CHAINS.md) uses direct
ABCMB solves, BlackJAX components and a fixed-length split HMC kernel.
See the [run guide](hmc/modax_pe/RUN.md), [measured scheduling limits](hmc/modax_pe/BOTTLENECKS.md),
[ABCMB, modax and Enzyme study](hmc/modax_pe/README.md) and
[comparison to CLASS](hmc/reference/README.md). The five-round Metropolis
example below is an earlier integration test. The [four-chain CUDA analysis](hmc/reference/MIXED.md)
uses full Planck 2018 TTTEEE, Commander and SimAll with 27 sampled parameters.

[Results](RESULTS.md) · [Equations and methodology](METHODS.md) · [Measured values](measurements.json) · [Multipole Schur experiment](schur/README.md) · [Gradient sampling](hmc/README.md) · [Sparse gradients at 2, 4 and 8 chains](hmc/grid/README.md) · [Cyclic reduction and grid accuracy](hmc/stage/README.md)

The [indexed history experiment](hmc/history/README.md) traces the cost of saving perturbation derivatives and compares two implementations on the same T4. It builds on the earlier [implicit differentiation method](hmc/IMPLICIT.md) and [paired L4 measurements](hmc/implicit/RESULTS.md).

The default grid on this branch is dense. The [grid comparison](hmc/grid/README.md) uses an explicit sparse option. The original scripts in this directory test three changes independently.

* Prepare the structural Jacobian pattern once from the initial cosmologies, then compile a block of transitions with `jax.lax.scan`. No model preparation is needed inside a transition.
* Exploit linearity at fixed time, wavenumber and background to evaluate the implicit stages. Compress the forward-mode seeds of the high multipoles. Both features require the supported standard scalar hierarchy.
* Optionally use a fixed proposal covariance derived from the Plik response to nuisance parameters. Retain all three original Planck likelihoods in each acceptance decision.

This is a performance and regression benchmark. Its default run has just **five Metropolis rounds** after initialization. It cannot produce cosmological constraints.

## Setup

Use Python 3.12. Run from `research/planck` in the checked-out branch. The examples assume CUDA 12 and compatible cuDNN libraries on the library path for the GPU tests. The requirements pin the Python environment including the clipy commit. A CPU-only installation can omit the line installing the CUDA plugin below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e ../..
python -m pip install 'jax[cuda12-local]==0.8.1'
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
unset CLIPY_NOJAX
```

Obtain the [ESA Planck baseline likelihood data R3.00](https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID=COM_Likelihood_Data-baseline_R3.00.tar.gz). Verify the archive and extract it to a dedicated directory.

```bash
echo '0b73171e3acc671c28184466a45485a2d1c1d93676b832abdfe688c7b04024e6  COM_Likelihood_Data-baseline_R3.00.tar.gz' | sha256sum -c -
mkdir -p data
tar -xzf COM_Likelihood_Data-baseline_R3.00.tar.gz -C data
```

## Experiments

```bash
JAX_PLATFORMS=cpu python check_jacobian.py
python stages.py
python sample.py scan
python sample.py python
python sample.py scan --chunk 101 --label chord --options '{"map_chunks":true}'
python sample.py scan --chunk 101 --label matrix --options '{"map_chunks":true,"stage_mode":"matrix","compress_jacobian":true}'
```

`stages.py` tests individual integrator steps with two axis orders for the validation and batch sizes 1, 2 and 4 for the scaling test. It does not time a likelihood. Select `"stage_mode":"direct"` to test the direct solve or omit `stage_mode` to retain the original chord iteration. Run each configuration in a fresh process with independent compile caches for cold timings. Hardware, compiler and cache state affect the results.

`sample.py` runs a blocked random-walk Metropolis kernel with BlackJAX's `static_binomial_sampling`. A round proposes all six cosmological parameters, evaluates ABCMB once per chain, then proposes the 21 nuisance parameters four times using the current cached spectra. Each chain has independent draws. The targets use the lensed spectra and the full Planck 2018 Plik TTTEEE, Commander TT and SimAll EE, with no lensing reconstruction likelihood. SimAll retains its discrete lookup. The sampler never differentiates through it. The shared calibration prior and joint SZ prior enter once in `target.py`. We use a flat prior on h. See `sample.py`, `target.py` and `nuisance.json` for the exact model, bounds and proposal scales.

`--chains` accepts 1, 2 or 4. The default is 2. Each block has two spectrum evaluations per chain. The first evaluation initializes the chain. The GPU is synchronized before recording the elapsed time and writing the state, proposals, component scores, random key and cached spectra to `out/`. To resume the default run with the same code, data and settings, use `python sample.py scan --resume out/scan_checkpoint.npz --blocks 4`. The block count includes the existing blocks. Recompilation is expected in a new process. Use a fresh label or output directory for a new experiment.

## Conditional nuisance experiment

After the default `scan` run, compare three symmetric proposal matrices on CPU. The conditional test fixes the first chain's initial cosmology and uses its saved spectra for all 4,096 updates of each of four chains. A Gaussian approximation to Plik sets the proposal only. The acceptance rule always uses the original likelihoods and priors. The check replays only those rounds for which the proposed cosmologies still match the available GPU solves.

```bash
JAX_PLATFORMS=cpu python conditional.py
python fast_compare.py
JAX_PLATFORMS=cpu python check_sampler.py
```

To try the frozen matrix in a new joint GPU run, use `python sample.py scan --label joint --nuisance-map fast/proposal.npz`. Keep the matrix fixed during a run. The experiment uses private internals of the pinned version of clipy and checks the reconstructed Plik quadratic form against its public likelihood call.

## Limitations

The numerical Jacobian is rebuilt at each integration step. Grouped forward-mode seeds assume the tridiagonal high-multipole couplings. A new species or modified equation needs a new sparsity check against the full Jacobian. The direct path also changes the estimator of the stage solve error. Check convergence of spectra, likelihoods and gradients before scientific use. The short sampling runs test software behavior only.

## Derivative of the uniform time grid

`Model(differentiate_transfer_start=True)` includes the parameter derivative of the interpolation that determines the origin of the uniform perturbation grid. The default keeps ABCMB's original `stop_gradient` to avoid propagating grid jitter. The option leaves the forward value unchanged. The recombination-focused grid uses a different construction.

```bash
JAX_PLATFORMS=cpu python check_grid.py --output out/fixed
JAX_PLATFORMS=cpu python check_grid.py --moving --output out/moving
```

Both runs use a small, unlensed 19-mode grid, with multipoles 2 through 64. They save spectra, six directional derivatives and two-step central differences. On the tested point, the largest TE discrepancy over both step sizes for the baryon density fell from 4.61% to 0.37%. The corresponding TT discrepancy remained 2.76%. The change improves agreement with the discretized forward code in this test. Its effect on the continuous solution and on Planck-scale gradients remains open.

## Rebuild the figures

Run `python figures.py` from this directory with Matplotlib and its dependencies
installed. The script reads the checked-in JSON files and regenerates all four
report figures without a GPU or Planck data installation. [Chord step counts](chord_steps.json)
pair each sampled grid index with the number of attempted integration steps
from the CPU diagnostic. The work estimate includes padding in the last group.
