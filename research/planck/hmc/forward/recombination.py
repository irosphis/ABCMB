"""Compare per-cosmology and vectorized HyRex inside the same ABCMB background."""

import argparse
from pathlib import Path

import jax
import numpy as np

from boltzmann import prepare, stages
from common import fixture, measured, snapshot


def norms(a, b):
    """Compare all floating-point leaves with identical padding masks."""
    numerator, denominator, maximum, count = 0., 0., 0., 0
    if jax.tree.structure(a) != jax.tree.structure(b):
        raise ValueError("Different output structures")
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if not isinstance(u, jax.Array) or not np.issubdtype(u.dtype, np.inexact):
            np.testing.assert_array_equal(u, v)
            continue
        x, y = np.asarray(u), np.asarray(v)
        assert x.shape == y.shape and x.dtype == y.dtype
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
        mask = np.isfinite(x)
        np.testing.assert_array_equal(mask, np.isfinite(y))
        np.testing.assert_array_equal(x[~mask], y[~mask])
        d = x[mask]-y[mask]
        numerator += float(np.sum(d*d))
        denominator += float(np.sum(y[mask]**2))
        maximum = max(maximum, float(np.max(abs(d)/(1.+abs(y[mask])), initial=0.)))
        count += int(d.size)
    assert count and denominator > 0
    return dict(l2=(numerator/denominator)**.5, max_scaled=maximum, entries=count)


def run(folder, model=None):
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    batches = [jax.device_put(x[:, :6]) for x in fixture()]
    if model is None:
        model = prepare(batches[0], grid="sparse", implicit_jvp="shared", indexed_saves=True,
                        compact_history=True, row_major=True)
    bg = {name: stages(model, map_recombination=name == "map")[1][0]
          for name in ("vmap", "map")}
    report = dict(jax=jax.__version__, n=len(batches[0]))
    for diff in (True, False):
        label = "dual" if diff else "forward"
        report[label] = []
        for i, batch in enumerate(batches):
            results, times = {}, {}
            for key in bg if i in (0, 1, 4) else reversed(bg):
                ((results[key], _), tangent, _), times[key] = measured(bg[key], batch, diff)
                if diff:
                    results[key+"_dot"] = tangent[0]
            timing = dict(seconds=times, background=norms(results["map"], results["vmap"]))
            if diff:
                timing["derivatives"] = norms(results["map_dot"], results["vmap_dot"])
            report[label].append(timing)
            snapshot(folder, report)
            print(label, i, timing, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
