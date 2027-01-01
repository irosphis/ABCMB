"""Check the analysis of matched full- and half-warp launches without JAX."""

import pytest
from .optics_chains import width_replay


def example():
    def pair(i):
        return dict(
            order=["16", "32"] if i % 2 == 0 else ["32", "16"],
            seconds={"16": 0.4, "32": 0.3},
            ratio=4 / 3,
            history_values=32 * 164 * 500 * 5,
            changed=0,
            max_abs=0,
            changed_modes=0,
            changed_intervals=0,
            attempts=[21] * 4,
            slots16=[64] * 4,
            slots32=[32] * 4,
        )

    return dict(
        value_group_size=32,
        chains=64,
        warp_comparison=dict(
            groups=[[pair(i + j) for j in range(4)] for i in range(2)], first={"16": 6, "32": 5}
        ),
    )


def test_width_counts_unique_rows_once():
    r = width_replay(example())
    assert r["faster_pairs"] == 8
    assert r["rows"] == 64
    assert r["attempts_per_pass"] == 168
    assert r["slots16"] == 512 and r["slots32"] == 256
    assert r["median_rate_ratio"] == pytest.approx(4 / 3)
    assert r["exact_entries_per_pass"] == 64 * 164 * 500 * 5


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("order", ["16", "32"]),
        ("ratio", 0.75),
        ("changed", 1),
        ("changed_intervals", 1),
        ("changed_modes", 1),
        ("max_abs", 1e-14),
        ("slots16", [60] * 4),
        ("attempts", [22] * 4),
        ("slots32", [0] * 4),
        ("history_values", 4),
    ],
)
def test_width_rejects_unmatched_repeats(field, bad):
    run = example()
    run["warp_comparison"]["groups"][1][2][field] = bad
    with pytest.raises(ValueError):
        width_replay(run)
