# One output derivative after all four intervals

[Solver](evolution.py) · [Clock correction](merged_saves.py) · [Boundary tests](test_merged_saves.py) · [Host measurements](motion-host.json)

## Which derivative is needed

For one mode, let $Y(t,p)$ denote the state in $t=\ln a$, and let
$t_i(p)$ be a requested output time. The solver advances the derivative
at fixed $t$. A client requesting the field at the moving time needs

$$
 D_j Y(t_i(p),p)=\partial_jY(t_i,p)+F_{r_i}(Y(t_i,p),t_i,p)D_jt_i,
$$

where $r_i$ identifies the active regime. Previous versions evaluated
this expression four times over the full output grid and selected
the active points after the calculation. Each sample belongs to
exactly one interval. We can select the fixed-time state and
sensitivity first, then apply the chain rule once.

The interval comparison uses the physical UFA, fluid and RSA clocks
already computed by the solver. A save exactly at an interior switch
belongs to its right-hand regime. The observer belongs to the last
interval with nonzero duration. Testing the observer against a missing
switch whose time is encoded as zero would assign it to the wrong
regime. The tests cover coincident interior crossings, zero-length
late intervals, inactive padding containing NaNs, and nonzero moving
time derivatives. The correction at each **evolution boundary** still
runs before entering the next interval.

## Work and storage

* For eight cosmologies and 200 modes with 500 samples the number of
  locations passed to the output flow falls from 3,200,000 to 800,000.
  Some regime-specific algebra can be cheaper in the original path.
  This count says nothing about the number of Rosenbrock steps.
* The output slope of the 25 retained fields reads 31 physical values.
  Only the primal needs those six additional fields. Four fixed-time
  sensitivity vectors require $4\times25$ numbers. The new loop
  carries 131 numbers per sample, compared with 125 when correcting
  inside the loop. This is a 4.8% increase in the accumulator alone.
* The full physical formula comes from the same hierarchy generator.
  The code turns its scalar branch conditions into array selections
  over the aligned regime IDs. No interpolation, likelihood component,
  state equation, wavenumber, tolerance or output time changes.
  The FP64 value-only endpoint has no output derivative to correct.

## Physical replay

Use an isolated selected-save overlay as in [the stage study](STORAGE.md).
The two inputs use the full moving clocks and original FP64 quotients.

~~~bash
python -m modax_pe.step_limit selected --selected-saves
export PYTHONPATH="$PWD/selected:$PYTHONPATH"
export MODAX_TARGET=cpu JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
export XLA_`--merge-saves`S=--xla_cpu_enable_fast_math=false
python -m modax_pe.trial_history dual.npz separate --axis log --original-quotients --unrolled
python -m modax_pe.trial_history dual.npz merged --axis log --original-quotients --unrolled --merge-saves
~~~

Across 400 physical trajectories all 5,000,000 primal outputs and
the accepted and rejected step counts for each of the four intervals
matched bitwise. The maximum absolute discrepancy among the 20,000,000
tangent outputs was $7.59\times10^{-14}$ or less. The largest relative
column norm error was below $8.46\times10^{-20}$. Both CPU executables
used 207,993 physical attempts. Their XLA temporary allocations were
930,382,024 and 1,038,142,016 bytes respectively. This extra allocation
is a reason to keep the change optional and measure on device.
These are CPU accuracy checks with no GPU speed claim.

## Using the split sampler

Add FLAG to apply the new schedule to physical kicks. The optional
`--compare-saves` runs both schedules on the same starting groups, after
preparing their histories and before any draws. It alternates order,
synchronizes the solver, checks all adaptive counters, and records
per-column errors, compilation time and executable temporary bytes.
It requires an even number of independent groups. The timing check
does not select a solver at runtime. The chosen path is fixed for
the full chain and its reverse trajectories.
