# Delaying the optical-depth derivative

ABCMB has four expensive physical directions in the scalar LCDM setup.
The primordial amplitude and tilt enter later in the projection.
Of the remaining four, the optical depth to reionization has a special
role. The expansion and HyRex inputs in this model are independent of it.
The redshift of reionization is not.

## Two places to remove work

* [Thermal history](thermal.py). With
  `stages(..., map_recombination=True, late_tau=True)`, remove
  `tau_reion` from the early dictionaries. Compute three derivative
  columns until the post-recombination background. Restore column four
  with zero early derivatives and the original full parameter derivative
  before solving for reionization. A nonzero indirect input derivative
  invalidates this specialization. Direct early access to the removed key
  also fails.
* [Perturbations](quiet.py). For an interval with initial derivative
  $v_0=0$ and zero parameter and input derivatives throughout, the
  tangent ODE is $v'=F_yv$ and has the unique solution $v=0$. In the
  one-direction-per-thread layout, four rows already integrate the same
  primal trajectory. Skip the fourth copy on a static prefix of high
  wavenumbers only when the exact zero test passes. Recover the primal
  and counters from its sibling and fill in the zero derivative. The
  guard checks translated initial data, parameters including frozen
  fields, and all relevant Hermite values and slopes through the
  endpoint with two extra knots. Otherwise run the original layout for
  the whole phase. The moving endpoint and save-time corrections remain
  outside this optimization.

Both switches default to off. The second one requires four directions
split into four copies on one wave tile. It is an alternative to packing
multiple directions per thread. Sparse input tests do not guarantee
a speedup if launch and gather costs dominate.

## Measurements and work accounting

On [16 real inputs](thermal-host.json), eight pairs evaluated in both
orders on a shared CPU, median warm preparation times were 0.597 s and
0.531 s. These noisy observations do not establish a GPU speedup. The
largest $|\Delta|/(1+|x|)$ was below $4.2\times 10^{-14}$ for the
background and $2.9\times 10^{-14}$ for the coefficient table. Initial
states, starts, cuts and requested output times were identical. The
reionization redshift retained its nonzero derivative.

The [host perturbation run](quiet-host.json) used
`Options(early_system=True, quiet_prefix=(120, 120, 55, 0), ...)`
on two rows and 200 modes, with the same precision and controls as the
[early hierarchy](EARLY.md). The 25,000,000 retained values and
derivatives matched bit for bit, as did the adaptive counters. This
run used a two-cell margin on the uniform log grid. The code also
expresses that margin in knot indices for nonuniform grids.

[Work counts](step-counts.json) distinguish physical attempts from
copies. Skipping a zero column removes 78,987 of 832,000 copy attempts.
The separate 330-state packing policy predicts 312,987 attempts, with
larger working sets per thread. These counts are arithmetic estimates.
They do not measure warp occupancy or duration.

There is an independent limit on the **physical** work. With step cap
$h_{\max}$ in $x=\ln a$, even exact steps require at least

$$
N_{\rm floor} = \sum_{b,k,j}
\left\lceil \frac{x_{b,k,j+1}-x_{b,k,j}}{h_{\max}}\right\rceil .
$$

For $h_{\max}=0.03$ this gives 162,710 steps against 208,000 attempts
including 7,308 rejections. The first phase alone requires 101,160
against 103,895 attempts. No change to rejection handling or thread
packing can remove this lower bound in the same coordinate. See
[work_counts.py](work_counts.py) for per-phase diagnostics and the
warp model.
