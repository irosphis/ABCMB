# Two solver precisions in one sampler

In modax-solvers 0.9.0 the kernel precision is global and becomes fixed on
compilation. The [split integrator](INTERIOR.md) needs two different
executables. Each interior kick evaluates the perturbation system and six
physical derivatives in single precision. Each endpoint needs only a value
but must use the specified double precision posterior. A process-wide
precision change inside a JAX scan cannot implement this contract.

## Implementation

* [stream.sh](stream.sh) prepares a private selected-save FP64 source tree.
  [double_image.py](double_image.py) runs the pinned modax compiler in a
  fresh process during model setup. It generates the three value-only
  kernels for the 100, 34 and 7 state systems. The first two intervals use
  the same 100 state executable. The subprocess exits before sampling.
* [double_launch.py](double_launch.py) checks the generated source,
  compute capability, kernel sizes and hashes, state dimensions, parameter
  counts, retained fields and argument types. The parent loads the images
  into the JAX GPU primary context. The code uses the same launch ABI and
  cache occupancy policy as modax. Each call supplies three double scalar
  settings, two integers and six array operands. The retained histories
  contain doubles even though the force compiler uses single precision.
  Only the current job's temporary images are accepted.
* [evolution.py](evolution.py) and [reader.py](reader.py) still own the
  event boundaries, reduction to active variables, reconstruction of
  frozen rows and history layout. The optional launch changes only the
  integration of one interval. This path requires one visible CUDA device,
  JAX x64, the default physical grid and the pinned modax ABI.
* The parent retains all sample state and uses the CPU for ABCMB
  thermodynamics. No cosmology, trajectory or score is sent to the compiler
  process. The default split endpoint remains the cooperative CUDA solver.
  The new endpoint runs the modax version of Rodas5P, with a 0.03 ceiling.
  The controller and factorization can change the numerical solution.
  Each chain must use one endpoint definition throughout, including its
  starting value, rejections and restarts.

## Isolating the changes

Use the staged checkout, environment, data and independent positions
described in [README.md](README.md). Pass these arguments after the
positions file in the stream suite.

```bash
--split --selected-saves --chains 16 --block 8 --blocks 32 --steps 2 \
--dt .58 --seed 377819 --projection shared --width 2 --groups 0 \
--host-workers 2 --lowe-secant --early-system --late-tau --force-cells 4 \
--saha-panels --radial-families 2 --bounded-sky --limber-blocks \
--angular-response --chain-groups 4 --group-pullback --prefetch \
--interleave --wave-precision float32 --reduce-waves --modax-endpoint \
--endpoint-sky paired --compare-values
```

The [value comparison](value_cost.py) separates the solver change from
the optional [paired radial evaluation](../projection/DEBYE.md). It runs
one cold group, then alternates timing order on the original starting
groups. The two integrators see identical FP64 inputs, including all
thermal fields, event times and wavenumbers. The two projections see the
same modax history, full angle set and lensing map. The independent
quantities are the integration time, projection time and Planck score
for each combination. Save the spectra, physical inputs, step statistics
and four score components for replay. The score includes Plik TTTEEE,
Commander TT, the original discrete SimAll EE and the prior. There is no
lensing reconstruction likelihood. A one-bin secant is confined to the
proposal. Disable the comparison for subsequent runs using the same
configuration.

## Preflight

A CPU-hosted SM75 compile produced images of 1,057,512, 519,272 and
280,424 bytes in 109.72, 38.88 and 10.27 seconds. Tracing two cosmologies
in the single precision force process produced a double history of shape
`(1, 2, 200, 500, 25)` and integer status of shape `(2, 200, 4)`.
The [ABI tests](test_double_launch.py) compare every operand and result
against the native modax call, and check incompatible metadata and
context cleanup. These checks cover compilation and packing. CUDA
execution, numerical differences and posterior agreement require separate
measurements.
