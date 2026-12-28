"""Isolate discrete changes of the radiation streaming approximation (RSA).

Only a finite-difference diagnostic may hold a switch fixed. Both the
integration and the output-table substitution must see the same switch.
Never pass this reader to an endpoint used in sampling.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from .measure import FIELDS, SCALES, digest, inputs, measured, snapshot

# Omega_c has the largest number of crossings in the reference fixture.
# Include a direction in which no crossing is expected as a negative control.
LABELS = ("fd_1_0", "fd_1_2", "fd_3_0", "fd_1_1", "fd_0_0", "fd_2_0")


def held_histories(out, folder, report, run, deadline):
    """Integrate at displaced physical inputs but at the center's RSA grid indices."""
    cost = report["calls"]["value"]["evolution"]["median_s"]
    with np.load(folder / "packed/value.npz") as f:
        center = np.broadcast_to(f["cut"][:, :1], f["cut"].shape).copy()
    diagnostics = report["held_rsa"] = {}
    for key in LABELS:
        if time.time() + 20 + 3 * cost > deadline or key not in report["calls"]:
            break
        with np.load(folder / "packed" / (key + ".npz")) as f:
            fields = [f[k] for k in FIELDS]
        changed = fields[2] != center
        fields[2] = center
        arrays = jax.device_put(tuple(fields))
        output, elapsed = measured(run, *arrays)
        history, status = output[:2]
        h = np.asarray(history)
        stats = np.asarray(status)
        if not np.isfinite(h).all() or np.any(stats[..., 0]) or np.any(stats[..., 3] != 500):
            raise ArithmeticError(f"Invalid fixed-RSA diagnostic at {key}")
        reference = np.load(folder / report["name"] / (key + ".npy"), mmap_mode="r")
        d = np.max(np.abs(h - reference), axis=(0, 3, 4))
        diagnostics[key] = {
            "switches_changed_from_center": changed[0].sum(axis=1).tolist(),
            "max_state_change": float(d.max()),
            "unchanged_modes_max_abs": float(d[~changed[0]].max(initial=0.0)),
            "history_sha256": digest(h),
            "seconds": elapsed,
        }
        np.save(folder / report["name"] / (key + "_held.npy"), h, allow_pickle=False)
        snapshot(out, report)


class _FixedReader:
    """Use the native make_output_table with the controlled switch vector."""

    def __init__(self, reader, cut):
        self.reader = reader
        self.cut = cut

    def __getattr__(self, key):
        return getattr(self.reader, key)

    def get_rsa_switch(self, k, args):
        del args
        return self.cut[jnp.searchsorted(self.reader.k_axis_perturbations, k)]


def fixed_reader(pe):
    _, reader = pe._table_layout()
    native = type(reader).make_output_table
    waves = pe.k_axis_perturbations

    def one(h, times, cut, b, p):
        return native(_FixedReader(reader, cut), times, h.transpose(2, 1, 0), (b, p), k=waves)

    @jax.jit
    def decode(h, saves, cut, z):
        return jax.vmap(one)(h[0], saves[0], cut[0], *z)

    return decode


def score_controls(cache, out, manifests, solver, encode, project, score, report):
    """Compute the change in a centered Planck secant due only to the RSA grid."""
    methods = {name: m["held_rsa"] for name, m in manifests.items() if m.get("held_rsa")}
    if not methods:
        return
    with np.load(cache / "packed/value.npz") as f:
        center = jnp.asarray(np.broadcast_to(f["cut"][:, :1], f["cut"].shape))
    decode = fixed_reader(solver.model.PE)
    tests = report["held_rsa"] = {}
    for label, rows, dual in inputs():
        cases = [name for name in methods if label in methods[name]]
        if not cases:
            continue
        if dual or label not in LABELS:
            raise ValueError("Only displaced pairs may use the held-RSA diagnostic")
        x = jnp.asarray(rows)
        d = int(label.split("_")[1])
        width = rows[0, d] - rows[1, d]
        z, _, _ = solver.background(x[:, :6], False)
        saves = encode(z, None)[-1]
        for name in cases:
            raw = np.load(cache / name / (label + "_held.npy"))
            if digest(raw) != methods[name][label]["history_sha256"]:
                raise ValueError("Incorrect fixed-RSA scratch history")
            pt = decode(jax.device_put(raw), saves, center, z)
            c, _ = project(solver.table, z, None, None, pt, None, solver.angular)
            held = np.asarray(score(x, c))
            with np.load(out / f"{name}_{label}.npz") as f:
                np.testing.assert_array_equal(rows, f["rows"])
                standard = f["parts"]
                dl = f["c"] - np.asarray(c)
            delta = standard - held
            if not np.isfinite(delta).all() or not np.isfinite(dl).all():
                raise ArithmeticError("Invalid controlled Planck evaluation")
            change = (delta[0] - delta[1]) * SCALES[d] / width
            tests.setdefault(name, {})[label] = {
                "original_minus_held": delta.tolist(),
                "scaled_smooth_secant_change": float(change[0] + change[1]),
                "scaled_lowE_secant_change": float(change[2]),
                "max_abs_Cl": np.max(np.abs(dl), axis=-1).tolist(),
            }
            print(
                "RSA", name, label, "delta smooth secant", float(change[0] + change[1]), flush=True
            )
            snapshot(out, report)
