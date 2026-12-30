"""Conditional independence proposals for the 18 foreground amplitudes of Plik TTTEEE.

The likelihood in target.py remains the Metropolis target. None of the
private clipy arrays used to construct a proposal replace the score.
"""

import jax
import jax.numpy as jnp
import numpy as np

FIXED = 9  # Six cosmological parameters followed by the three free calibrations.


def linear(x):
    """Replace xi by the tSZ-CIB cross-template amplitude."""
    return x.at[..., 1].multiply(jnp.sqrt(x[..., 0]*x[..., 2]))


def physical(u):
    scale = jnp.sqrt(jnp.maximum(u[..., 0]*u[..., 2], 0.))
    return u.at[..., 1].divide(jnp.where(scale > 0., scale, 1.))


def log_q(amplitudes, mean, chol):
    """Physical log proposal up to constants depending only on fixed coordinates."""
    u = linear(amplitudes)
    log_det = .5*jnp.log(u[..., 0]*u[..., 2])
    white = jnp.einsum("...ij,...i->...j", chol, u-mean)
    return log_det-.5*jnp.sum(white**2, axis=-1)


def priors(names, spec):
    mu, precision, lower, upper = [], [], [], []
    for key in names:
        p = spec[key]["prior"]
        if p.get("dist") == "norm":
            mu.append(p["loc"])
            precision.append(1./p["scale"]**2)
            lower.append(-np.inf)
            upper.append(np.inf)
        elif p["dist"] == "uniform":
            mu.append(0.)
            precision.append(0.)
            lower.append(p["min"])
            upper.append(p["max"])
        else:
            raise ValueError(key)
    if not (lower[:3] == [0., 0., 0.] and upper[1] == 1.):
        raise ValueError("Unexpected CIB or tSZ support")
    joint = np.zeros(len(names))
    joint[names.index("ksz_norm")] = 1./3.
    joint[names.index("A_sz")] = 1.6/3.
    P = np.diag(precision)+np.outer(joint, joint)
    b = np.array(precision)*mu+joint*(9.5/3.)
    return tuple(map(jnp.asarray, (P, b, lower, upper)))


def split_templates(design, group, precision):
    """Each nonzero column at a frequency pair has just one calibration factor."""
    ids, indices, columns = [], [], []
    for i in np.unique(group):
        mask = group == i
        for j in np.flatnonzero(np.any(design[mask] != 0., axis=0)):
            ids.append(i)
            indices.append(j)
            columns.append(np.where(mask, design[:, j], 0.))
    t = np.stack(columns, axis=1)
    w = t.T @ precision
    gram = w @ t
    select = np.eye(design.shape[1])[indices]
    np.testing.assert_allclose(t @ select, design, rtol=1.e-12, atol=1.e-20)
    return tuple(map(jnp.asarray, (ids, select, w, gram)))


def conditional(data, names, center, spec):
    """Precompute the binned foreground design and its precision contractions."""
    import clipy
    from target import FILES

    if (names[6:12] != ["A_planck", "calib_100T", "calib_217T", "A_cib_217",
                         "xi_sz_cib", "A_sz"] or len(names) != 27):
        raise ValueError("The Planck 2018 parameter order is required")
    path, = data.rglob(FILES[0][1])
    plik = clipy.clik(str(path))
    lkl = plik._internal
    calibration = lkl.cmp[-3:]
    if (not jax.config.x64_enabled or not clipy.hasjax or plik._prior or plik.rename_dict
            or lkl.free_calib is not None or lkl.bins is None
            or any(c.mul for c in lkl.cmp[:-3]) or not all(c.mul for c in calibration)
            or tuple(plik.get_lmax()) != (2508, 2508, -1, 2508, -1, -1)):
        raise ValueError("Unexpected Plik layout or backend")
    fg = names[FIXED:]
    P, b, lo, hi = priors(fg, spec)
    origin = linear(jnp.asarray(center[FIXED:]))
    fixed = {k: v.get("value", 0.) for k, v in spec.items() if "prior" not in v}

    def foreground(u):
        values = fixed | dict(zip(fg, physical(u), strict=True))
        raw = lkl.get_model_rq(jnp.zeros((6, 2509)), values | plik._default,
                               bin=True, max_cmp=len(lkl.cmp)-3)
        return raw.ravel()[lkl.oo]

    offset = np.asarray(foreground(origin))
    design = np.asarray(jax.jit(jax.jacfwd(foreground))(origin))
    if not np.isfinite(design).all():
        raise ValueError("Invalid Plik basis")
    intercept = jnp.asarray(offset-design@np.asarray(origin))
    group = np.asarray(lkl.oo) % (lkl.m*lkl.m)
    ids, select, w, gram = split_templates(design, group, np.asarray(lkl.siginv))

    def prepare(x, c):
        # The law is independent of the current 18 amplitudes. This is
        # essential for conditioning on the remaining nine coordinates.
        values = fixed | dict(zip(names[6:FIXED], x[6:FIXED], strict=True))
        factors = jnp.ones((1, lkl.m, lkl.m))
        for cmp in calibration:
            factors = cmp.apply(values, factors, lkl.bns_0)
        gain = factors.ravel()
        sky = lkl._get_cmb_rq(jnp.pad(c, ((0, 2), (0, 0))), True).ravel()[lkl.oo]
        resid = lkl.rqh_f-gain[group]*(sky+intercept)
        mix = gain[ids, None]*select
        H = mix.T@gram@mix+P
        g = mix.T@(w@resid)+b
        chol = jnp.linalg.cholesky(H)
        mean = jax.scipy.linalg.cho_solve((chol, True), g)
        return mean, chol

    return jax.jit(jax.vmap(prepare)), lo, hi, len(ids)


def candidates(key, mean, chol, lo, hi, count):
    """The independent Gaussian attempts and their hard physical support."""
    noise = jax.random.normal(key, (mean.shape[0], count), dtype=mean.dtype)
    u = mean+jax.scipy.linalg.solve_triangular(chol.T, noise, lower=False).T
    x = physical(u)
    valid = jnp.all((x > lo) & (x < hi), axis=-1)
    return x, valid


def draw(key, mean, chol, lo, hi, count):
    """Choose the first in-support draw, or stay put if the whole batch fails."""
    x, valid = candidates(key, mean, chol, lo, hi, count)
    return x[jnp.argmax(valid)], jnp.sum(valid)


def kernel(prepare, lo, hi, score, count, *, selector=None):
    if count < 1:
        raise ValueError("Positive candidate count required")

    @jax.jit
    def step(keys, x, c, old):
        subkeys = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        mean, chol = prepare(x, c)
        if selector is None:
            amplitudes, number = jax.vmap(draw, in_axes=(0, 0, 0, None, None, None))(
                subkeys[:, 0], mean, chol, lo, hi, count)
        else:
            amplitudes, number, balance, audit = jax.vmap(
                selector, in_axes=(0, 0, 0, 0, 0, None, None, None)
            )(keys, subkeys[:, 0], x[:, FIXED:], mean, chol, lo, hi, count)
        y = x.at[:, FIXED:].set(jnp.where(number[:, None] > 0, amplitudes, x[:, FIXED:]))
        trial = score(y, c)
        log_ratio = log_q(x[:, FIXED:], mean, chol)-log_q(y[:, FIXED:], mean, chol)
        if selector is not None:
            log_ratio = log_ratio + balance
        delta = (trial-old).sum(axis=1)+log_ratio
        u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=x.dtype))(subkeys[:, 1])
        take = (number > 0) & (u < jnp.exp(jnp.minimum(0., delta)))
        valid = jnp.isfinite(chol).all(axis=(1, 2)) & jnp.isfinite(mean).all(axis=1)
        result = y, trial, take, delta, log_ratio, number, valid
        return result if selector is None else (*result, audit)

    return step


def triangular_root(root):
    """A fixed rotation, so changing only the last 18 variables preserves the first nine."""
    r = np.asarray(root)
    lower = np.linalg.cholesky(r @ r.T)
    np.testing.assert_allclose(lower@lower.T, r@r.T, rtol=1.e-12, atol=1.e-12)
    return jnp.asarray(lower)


def refresh_keys(seed, iteration, chains):
    independent = jax.random.fold_in(jax.random.PRNGKey(seed), 0x46475244)
    return jax.random.split(jax.random.fold_in(independent, iteration), chains)


def bind_refresh(data, names, center, spec, score, count, encode, decode, gradient, seed):
    prepare, lower, upper, _ = conditional(data, names, center, spec)
    update = kernel(prepare, lower, upper, score, count)

    @jax.jit
    def refresh(iteration, state, parts, retained, c, hmc_taken, root, local):
        z, lp, g = state
        x, _, _, _ = decode(z@root.T)
        cube = jnp.where(hmc_taken[:, None, None], c, retained)
        keys = refresh_keys(seed, iteration, len(x))
        y, trial, take, delta, ratio, n, valid = update(keys, x, cube, parts)
        # Invert only the lower-right triangular block. The sky and
        # calibrations keep their exact coordinates even on acceptance.
        q = encode(y, jnp)[:, FIXED:]-z[:, :FIXED]@root[FIXED:, :FIXED].T
        v = jax.scipy.linalg.solve_triangular(root[FIXED:, FIXED:], q.T, lower=True)
        candidate = z.at[:, FIXED:].set(v.T)
        candidate = jnp.where((n > 0)[:, None], candidate, z)
        roundtrip, ld, _, _ = decode(candidate@root.T)
        valid &= jnp.all(x[:, :FIXED] == roundtrip[:, :FIXED], axis=1)
        valid &= jnp.all(jnp.abs(y-roundtrip) < 1.e-10, axis=1)
        keep = lambda a, b: jnp.where(take[:, None], a, b)
        position, final = keep(candidate, z), keep(trial, parts)
        force, good = gradient(position, root, local)
        value = jnp.where(take, final.sum(axis=-1)+ld, lp)
        extra = dict(fg_y=y, fg_z=candidate, fg_raw=trial, fg_ld=ld,
                     fg_accept=take, fg_delta=delta, fg_ratio=ratio, fg_count=n,
                     fg_fallback=take & ~good, fg_valid=valid)
        return (position, value, keep(force, g)), final, cube, extra

    return refresh
