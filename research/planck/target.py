"""Unpacked lensed C_ell in microkelvin squared and one shared nuisance prior."""

import clipy
import jax
import jax.numpy as jnp
import numpy as np

FILES = (
    ("Plik_TTTEEE", "plik_rd12_HM_v22b_TTTEEE.clik"),
    ("Commander_TT", "commander_dx12_v3_2_29.clik"),
    ("SimAll_EE", "simall_100x143_offlike5_EE_Aplanck_B.clik"),
)
COSMO = ["omega_b", "omega_c", "h", "tau", "ln1e10As", "ns"]
CENTER = np.array([0.02237, 0.120, 0.674, 0.0544, np.log(21.0), 0.9649])
LOW = np.array([0.015, 0.06, 0.50, 0.01, 2.70, 0.85])
HIGH = np.array([0.030, 0.20, 0.90, 0.15, 3.40, 1.10])
COSMO_SCALE = np.array([0.00005, 0.00035, 0.0011, 0.0024, 0.0048, 0.0012])


def build_target(data, spec):
    likes = []
    for label, filename in FILES:
        paths = list(data.rglob(filename))
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected exactly one {label} file under {data}")
        like = clipy.clik(str(paths[0]))
        needed = list(map(int, like.get_lmax()))
        if max(needed) > 2508 or any(ell >= 0 for ell in needed[4:]):
            raise ValueError(f"Unsupported CMB spectrum layout for {label} {needed}")
        likes.append(like)
    if not clipy.hasjax or any(like._prior for like in likes):
        raise RuntimeError("Expected JAX clipy likelihoods with external nuisance priors")
    requested = {p for like in likes for p in like.get_extra_parameter_names()}
    assert requested == set(spec), (requested - set(spec), set(spec) - requested)
    free = [p for p, c in spec.items() if "prior" in c]
    names = COSMO + free
    n = len(names)
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    mu = np.zeros(n)
    inv = np.zeros(n)
    lo[:6], hi[:6] = LOW, HIGH
    scale = list(COSMO_SCALE)
    init = dict(
        zip(
            likes[0].get_extra_parameter_names(),
            np.asarray(likes[0].default_par)[-len(likes[0].get_extra_parameter_names()) :],
        )
    )
    init["ksz_norm"] = 1.0
    for i, p in enumerate(free, 6):
        prior = spec[p]["prior"]
        scale.append(spec[p]["proposal"] * 0.4)
        if prior.get("dist", "uniform") == "norm":
            mu[i], inv[i] = prior["loc"], 1 / prior["scale"]
        else:
            assert prior.get("dist", "uniform") == "uniform"
            lo[i], hi[i] = prior["min"], prior["max"]
    lo, hi, mu, inv = map(jnp.array, (lo, hi, mu, inv))
    center = np.r_[CENTER, [init[p] for p in free]]
    layouts = []
    for like in likes:
        indices = [names.index(p) if p in free else 0 for p in like.get_extra_parameter_names()]
        fixed = [spec[p].get("value", 0.0) for p in like.get_extra_parameter_names()]
        is_free = [p in free for p in like.get_extra_parameter_names()]
        layouts.append(
            (
                list(map(int, like.get_lmax())),
                jnp.array(indices),
                jnp.array(fixed),
                jnp.array(is_free),
            )
        )

    def one(x, cube):
        joint = (x[names.index("ksz_norm")] + 1.6 * x[names.index("A_sz")] - 9.5) / 3.0
        prior = -0.5 * (jnp.sum(((x - mu) * inv) ** 2) + joint**2)
        prior = jnp.where(jnp.all((x >= lo) & (x <= hi)), prior, -jnp.inf)
        # A rejected amplitude can be outside a foreground square root's domain.
        # Keep such points at zero prior density and evaluate a safe placeholder.
        nuisance = jnp.where(jnp.isfinite(prior), x, jnp.asarray(center))
        components = []
        for like, (lmax, index, fixed, active) in zip(likes, layouts):
            ps = [cube[k, : last + 1] for k, last in enumerate(lmax) if last >= 0]
            packed = jnp.concatenate(ps + [jnp.where(active, nuisance[index], fixed)])
            components.append(jnp.squeeze(like(packed)))
        return jnp.stack([*components, prior])

    return names, center, np.array(scale), jax.jit(jax.vmap(one)), layouts
