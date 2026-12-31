"""Reconstruct every conditional decision independently of the Plik proposal kernel."""

import jax
import jax.numpy as jnp
import numpy as np

from foreground import FIXED, refresh_keys


def pool_identity(old, new, n, pool, pick):
    """Verify the forward weighted slot and use a separately simplified MH ratio."""
    mass, left = pool.T
    if (
        not np.isfinite(pool).all()
        or (left < 0).any()
        or (mass < left).any()
        or np.any((mass > 0) != (n > 1))
    ):
        raise ValueError("Inconsistent competing foreground weights")
    w0 = 1 / np.sqrt(old[:, 9] * old[:, 11])
    w1 = 1 / np.sqrt(new[:, 9] * new[:, 11])
    u = pick * (mass + w1)
    slack = 1e-12 * (mass + w1)
    if np.any((n > 0) & ((u < left - slack) | (u > left + w1 + slack))):
        raise ValueError("Foreground selection key outside the recorded interval")
    return np.log(mass + w1) - np.log(mass + w0)


def validator(seed, chains):
    @jax.jit
    def uniform(i):
        keys = refresh_keys(seed, i, chains)
        # Rebuild the independent accept key. Do not consume the physical chain RNG.
        return jax.vmap(lambda k: jax.random.uniform(jax.random.split(k)[1], (), jnp.float64))(keys)

    @jax.jit
    def pick(i):
        return jax.vmap(
            lambda key: jax.random.uniform(jax.random.fold_in(key, 0x4D545259), (), jnp.float64)
        )(refresh_keys(seed, i, chains))

    counts = dict(decisions=0, acceptances=0, empty=0, moved_after_rejection=0)

    def replay(log, i, current, hmc_take, physical, check):
        q, lp, parts = current
        old, _ = physical(q)
        old = np.asarray(old)
        candidate, trial = log["fg_z"][i], log["fg_raw"][i]
        y, ld = physical(candidate)
        check("conditional_candidate", y, log["fg_y"][i])
        check("conditional_jacobian", ld, log["fg_ld"][i])
        check("conditional_fixed_physical", np.asarray(y)[:, :FIXED], old[:, :FIXED])
        check("conditional_fixed_position", candidate[:, :FIXED], q[:, :FIXED])
        check("conditional_low", trial[:, 1:3], parts[:, 1:3], 1e-8)
        n = log["fg_count"][i]
        if "fg_mean" in log:
            mean = log["fg_mean"][i]
            if mean.shape != old[:, FIXED:].shape or not np.isfinite(mean).all():
                raise ValueError("Invalid foreground means")
            np.testing.assert_allclose(mean[n == 0], old[n == 0, FIXED:], atol=1.0e-9, rtol=1.0e-11)
        if not log["fg_valid"][i].all() or (n < 0).any():
            raise ArithmeticError("Invalid conditional draw")
        check("conditional_empty", np.where((n > 0)[:, None], q, candidate), q)
        delta = np.sum(trial - parts, axis=1) + log["fg_ratio"][i]
        check("conditional_ratio", delta, log["fg_delta"][i])
        # The transformed foreground prediction and Gaussian priors are
        # quadratic. The only uncancelled factor for these 18 parameters
        # is the change of density from xi to xi * sqrt(A_cib * A_sz).
        new = np.asarray(y)
        exact = 0.5 * np.log((old[:, 9] * old[:, 11]) / (new[:, 9] * new[:, 11]))
        iteration = counts["decisions"] // chains
        if "fg_pool" in log:
            exact = pool_identity(
                old, new, n, log["fg_pool"][i], np.asarray(pick(jnp.asarray(iteration, jnp.int32)))
            )
        check("conditional_identity", delta, exact, 5e-8)
        u = np.asarray(uniform(jnp.asarray(iteration, jnp.int32)))
        take = (n > 0) & (u < np.exp(np.minimum(0.0, delta)))
        np.testing.assert_array_equal(take, log["fg_accept"][i])
        counts["decisions"] += chains
        counts["acceptances"] += int(take.sum())
        counts["empty"] += int((n == 0).sum())
        counts["moved_after_rejection"] += int((take & ~hmc_take).sum())
        return (
            np.where(take[:, None], candidate, q),
            np.where(take, trial.sum(-1) + np.asarray(ld), lp),
            np.where(take[:, None], trial, parts),
        )

    return replay, counts


def check_sky(folder, block, data, skies, report):
    """Pair the first conditional proposal with the sky retained after its HMC test."""
    previous = "initial.npz" if block == 0 else f"carry_{block - 1:04d}.npz"
    with np.load(folder / previous, allow_pickle=False) as state:
        old = state["c" if block == 0 else "retained_c"]
    expected = np.where(data["accepted"][0, :, None, None], skies["c"][-2], old)
    np.testing.assert_array_equal(skies["c"][-1], expected)
    np.testing.assert_array_equal(skies["parts"][-1], data["fg_raw"][0])
    np.testing.assert_array_equal(skies["trial"][-1], data["fg_y"][0])
    if ("fg_mean" in data) != report.get("foreground_means", False):
        raise ValueError("Missing or unexpected foreground means")
    if ("fg_pool" in data) != report.get("multiple_try", False):
        raise ValueError("Missing or unexpected conditional pool data")
    if np.any(data["fg_count"] > report["foreground"]):
        raise ValueError("Too many valid candidates")
    record = report["series"][block]
    if (
        data["fg_accept"].sum() != record["fg_accept"]
        or (data["fg_count"] == 0).sum() != record["fg_empty"]
    ):
        raise ValueError("Conditional diagnostics differ from the block")
    with np.load(folder / f"carry_{block:04d}.npz", allow_pickle=False) as state:
        if (
            int(state["iteration"]) != (block + 1) * report["block"]
            or state["retained_c"].shape != old.shape
            or not np.isfinite(state["retained_c"]).all()
        ):
            raise ValueError("Inconsistent conditional checkpoint")
        if report.get("pilot_kicks"):
            np.testing.assert_array_equal(state["force"], data["fg_force"][-1])
        if report.get("retained_columns"):
            jac = state["retained_columns"]
            if jac.shape != (6, *old.shape) or not np.isfinite(jac).all():
                raise ValueError("Invalid spectral column cache")
            np.testing.assert_array_equal(state["force"], data["fg_force"][-1])
            if block > 0:
                same = ~data["accepted"].any(0)
                with np.load(folder / previous, allow_pickle=False) as prior:
                    np.testing.assert_array_equal(jac[:, same], prior["retained_columns"][:, same])
        unchanged = ~data["accepted"][1:].any(0)
        np.testing.assert_array_equal(state["retained_c"][unchanged], expected[unchanged])
