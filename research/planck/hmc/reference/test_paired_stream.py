"""Check selection of the post-foreground state for a paired CLASS calculation."""

import numpy as np
import pytest

from reference.paired_stream import retained, rounds
from reference.samples import NAMES


def test_selection():
    meta = dict(
        names=NAMES,
        name="modax",
        components=["Plik", "Commander", "SimAll", "prior"],
        endpoint_lowE="SimAll table",
        lens_reconstruction=False,
        diagnostic_precision=False,
        ode_precision="double",
        foreground=512,
        completed=512,
        blocks=64,
        block=8,
        chains=16,
    )
    assert rounds(meta) == range(16, 64)
    assert list(rounds(dict(meta, integrator="split")))[0] * 8 + 1 == 129
    for change in (
        dict(ode_precision="single"),
        dict(completed=511),
        dict(foreground=0),
        dict(endpoint_lowE="test"),
        dict(lens_reconstruction=True),
    ):
        with pytest.raises(ValueError):
            rounds(meta | change)


def test_first_saved_state_keeps_both_decisions(tmp_path):
    keep = np.asarray([True, False, True, False])
    update = np.asarray([False, True, True, False])
    old_c = np.ones((4, 4, 2509))
    old = np.ones((4, 4))
    old_x = np.ones((4, 27))
    c = np.where(keep[:, None, None], old_c * 2, old_c)
    expected = np.where(update[:, None], old * 3, np.where(keep[:, None], old * 2, old))
    trial = old_x.copy()
    trial[:, 9:] += 1.0
    x = np.where(update[:, None], trial, old_x)
    np.savez(tmp_path / "carry_0001.npz", parts=old, retained_c=old_c)
    np.savez(
        tmp_path / "block_0002.npz",
        accepted=keep[None],
        fg_accept=update[None],
        x=x[None],
        retained=expected[None],
        fg_valid=np.ones((1, 4), bool),
        parts=(old * 2)[None, None],
        fg_raw=(old * 3)[None],
        fg_y=trial[None],
    )
    for actual in (c, 2 * old_c):
        np.savez(tmp_path / "sky_0002.npz", c=np.stack([old_c * 2, actual]), trial=trial[None])
        if actual is c:
            result = retained(tmp_path, 2, 4)
            for v, w in zip(result, (x, expected, c), strict=True):
                np.testing.assert_array_equal(v, w)
        else:
            with pytest.raises(AssertionError):
                retained(tmp_path, 2, 4)


def test_live_optics_contract():
    from reference.paired_stream import live_rounds as design

    live = dict(
        physical=dict(name="weighted164", modes=164),
        controller="weighted_response",
        derivative="live physical columns",
        optics=dict(compact_lensing=dict(lmax=3400)),
        chi_sha256="a" * 64,
    )
    meta = dict(
        names=NAMES,
        name="modax",
        components=["Plik", "Commander", "SimAll", "prior"],
        endpoint_lowE="SimAll table",
        lens_reconstruction=False,
        diagnostic_precision=True,
        ode_precision="single",
        endpoint_sky="banded-live",
        foreground=512,
        steps=3,
        seed=821379,
        block=8,
        completed=512,
        blocks=64,
        chains=8,
        live_band=live,
    )
    assert design(meta) == range(16, 64)
    assert design(dict(meta, blocks=32, completed=256, chains=32)) == range(8, 32)
    rotation = dict(
        meta, blocks=32, completed=256, chains=32, integrator="live_rotation", steps=1,
        dt=np.pi / 2, retained_columns=True, separate_foreground=True,
    )
    assert design(rotation) == range(8, 32)
    for override in (
        dict(steps=3), dict(dt=np.pi), dict(retained_columns=False),
        dict(separate_foreground=False), dict(pilot_kicks=True), dict(drift_queue=True),
    ):
        with pytest.raises(ValueError):
            design(dict(rotation, **override))
    from reference.paired_stream import live_label

    guarded = dict(
        live,
        physical=dict(name="guarded164", modes=164),
        controller="shared_response",
        passive_tau=True,
        chemistry=dict(helium="kvaerno3", hydrogen="rodas5p", dense="parallel"),
    )
    assert design(dict(meta, live_band=guarded)) == range(16, 64)
    assert live_label(guarded) == "ABCMB-modax-direct-guarded164-hydrogen"
    binary = dict(guarded, chemistry=dict(guarded["chemistry"], step_fraction_bits=8))
    assert live_label(binary) == "ABCMB-modax-direct-guarded164-binary"
    with pytest.raises(ValueError, match="chemistry"):
        live_label(dict(guarded, chemistry=dict(guarded["chemistry"], step_fraction_bits=7)))
    for method in ("sources", "packed"):
        assert live_label(dict(binary, response_optics=method)) == live_label(binary) + "-" + method
        assert live_label(dict(guarded, response_optics=method)) == live_label(guarded) + "-" + method
    with pytest.raises(ValueError, match="optics"):
        live_label(dict(guarded, response_optics="invalid"))
    with pytest.raises(ValueError):
        live_label(dict(guarded, chemistry=dict(guarded["chemistry"], helium="rodas5p")))
    for override in (
        dict(completed=504),
        dict(seed=8),
        dict(chains=16),
        dict(lens_reconstruction=True),
        dict(pilot_bank={"loaded": True}),
        dict(integrator="split"),
        dict(live_band={**live, "controller": "shared_response"}),
    ):
        with pytest.raises(ValueError):
            design(dict(meta, **override))
