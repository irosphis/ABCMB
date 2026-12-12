FAQ
===

What is this JAX thing, anyway?  Do I need to be a JAX expert to use ABCMB?
---------------------------------------------------------------------------
You should not need to know very much about JAX in order to use ABCMB.  `JAX <https://docs.jax.dev/en/latest/index.html>`_ is a Python library that lets you write fast and differentiable Python code without having to depart too far from the ordinary Python you're already familiar with.  In general, the following tips are helpful to keep in mind:

1. Always use ``jax.numpy`` as opposed to ``numpy``.  (At the top of your script, you can ``import jax.numpy as jnp`` and use ``jnp`` in place of where you might ordinarily use ``np``.)  Scipy is also not generally safe to use with JAX; use ``jax.scipy``, or if the function you need is missing from ``jax.scipy`` you can look into community packages like ``interpax``, ``diffrax``, or ``quadax``.

2. You typically can't write conditionals the way you would in Python in JAX.   Conditions that aren't based on things like floats (e.g. ``if FLAG==True``, and ``FLAG`` is set at initialization) are just fine to use with JAX.  But if a function in your custom fluid needs a conditional like ``if x > 5:``, use ``jnp.where`` instead.  The Python code::

    if x > 5:
        return x**2
    else:
        return -x**2

   Can be rewritten as the more JAX-friendly::

    return jnp.where(x>5, x**2, -x**2)

   See `JAX documentation <https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html>`_ for more common gotchas if you're finding your custom modules throw errors or are recompiling.

How do I take gradients of ABCMB output?
----------------------------------------
In general it is best to use ``jax.jacfwd``, or forward accumulation, with ABCMB.  There are many internal states to trace over, which can quickly push memory requirements out of hand, when attempting to use reverse AD like ``jax.grad`` or ``jax.jacrev`` with ABCMB.

Can I wrap the solver in an outer ``jax.jit``?
----------------------------------------------

The default ``fixediter_kvaerno5`` solver inspects the Jacobian on the host to
choose its block layout. Call ``prepare_jit`` once outside the transformation
and capture the returned model in a function, for example

.. code-block:: python

    import jax
    from abcmb.main import Model

    model = Model().prepare_jit({"h": 0.67})

    @jax.jit
    def tt(h):
        return model.run_one_cosmology({"h": h}).ClTT

    first, second = tt(0.67), tt(0.68)

The prepared model recomputes the Jacobian values for each solve. If a coupling
can vanish at the reference point, pass a list of representative cosmologies
that includes nonzero values. If the solver reports a dropped coupling, prepare
again with broader coverage or use the original model outside the outer jit.

For single-device batching, pass ``shard=False`` to ``run_parallel_cosmologies``
or ``run_parallel_cosmologies_jvp``. The latter keeps all tangent directions.
An outer jit can increase compilation time and memory use. It also places
HyRex and any LINX calculation on the same device as the rest of the solve.
On CPU, the prepared solver uses a loop for the same fixed number of chord
iterations to limit compiler memory use. GPU runs keep the unrolled iterations.
Use the original model for automatic CPU offloading and per-call probing.

Why am I seeing my code recompile?
----------------------------------
There are a few reasons why otherwise JAX-safe code might not call the cached JIT-compiled version.  Passing in different data types to the same JIT-compiled argument will trigger recompilation (i.e. passing in "``1``" vs "``1.``").

Finally, you may be seeing recompilation because you've encountered a bug!  After you've ruled out the causes above, feel free to open an issue on our `GitHub <https://github.com/TonyZhou729/ABCMB>`_.   If you'd like to explore the cause yourself, turn on ``jax.config.update("explain_cache_misses"=True)`` before running your recompiling code.

Can I add new methods to my custom fluids beyond what ABCMB expects?
--------------------------------------------------------------------
Yes!  ``abcmb.species.Baryon`` is a good example of a fluid that has extra methods. 

Help!  My new fluid is breaking the differential equation solver!
-----------------------------------------------------------------
There are a couple of initialization parameters that you can adjust if you find your new cosmology is giving the solver a hard time.  If you're seeing diffrax reached its ``max_steps``, you can increase this parameter with the ``max_steps_PE`` initialization parameter to your ``Model``.  It defulats to 2048, but reasonable extensions to LCDM can require 4096 or sometimes even more.

If increasing ``max_steps_PE`` doesn't help, you can also try adjusting the relative and absolute tolerances of the solver.  These are ``rtol_small_k_PE``, ``rtol_large_k_PE`` (relative tolerances at small and large k, respectively), and ``atol_small_k_PE`` and ``atol_large_k_PE`` (absolute tolerances at small and large k).  Their defults are 1e-5, 1e-4, 1e-10, and 1e-6, respectively; making these 1-2 orders of magnitude smaller or larger may help, though note your accuracy will be reduced if the tolerance is too large.
