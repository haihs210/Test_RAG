import numpy as np
import pandas as pd
import pytest

from coverage_intelligence.aggregate import PartialFingerprint, concat_fingerprints, finalize, merge, partial_fingerprint
from coverage_intelligence.config import real_data_config
from coverage_intelligence.features import compute_fingerprints


def _ue(seed, day="2026-02-21", n=400, call0=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "cell_id": rng.choice(["A", "B"], n),
        "date": pd.Timestamp(day),
        "call_index": call0 + rng.integers(0, 80, n),
        "distance_m": rng.uniform(20, 2500, n),
        "bearing_deg": rng.uniform(0, 360, n),
        "rsrp_dbm": rng.integers(-125, -70, n).astype(float),
        "weight_s": rng.exponential(3, n),
    })


def test_finalize_matches_compute_fingerprints():
    cfg = real_data_config(weight_cap_s=5.0)
    ue = pd.concat([_ue(1), _ue(2, call0=1000)], ignore_index=True)
    direct = compute_fingerprints(ue, cfg)
    via = finalize(merge([partial_fingerprint(_ue(1), cfg), partial_fingerprint(_ue(2, call0=1000), cfg)]), cfg)
    a, b = direct.scalar, via.scalar.reindex(direct.scalar.index)
    for col in ["sample_count", "n_calls", "weight_sum_s", "rsrp_mean", "rsrp_median", "rsrp_p10", "rsrp_p90",
                "pct_good", "pct_poor", "dist_mean"]:
        np.testing.assert_allclose(a[col].astype(float), b[col].astype(float), rtol=1e-9, atol=1e-9, err_msg=col)
    assert (a["dist_p90"] - b["dist_p90"]).abs().max() <= 2.5 + 1e-9
    rd_a = direct.ring_direction
    rd_b = via.ring_direction.reindex(rd_a.index)[rd_a.columns]
    np.testing.assert_allclose(rd_a.to_numpy(float), rd_b.to_numpy(float), equal_nan=True, atol=1e-9)
    ga = direct.grid_long.set_index(["cell_id", "date", "grid_id"]).sort_index()
    gb = via.grid_long.set_index(["cell_id", "date", "grid_id"]).sort_index()
    assert ga.index.equals(gb.index)
    np.testing.assert_allclose(ga["mean"], gb["mean"])


def test_partial_save_load_and_concat_days(tmp_path):
    cfg = real_data_config(weight_cap_s=5.0)
    p = partial_fingerprint(_ue(3), cfg)
    p.save(str(tmp_path / "x"))
    q = PartialFingerprint.load(str(tmp_path / "x"))
    pd.testing.assert_frame_equal(p.scalar, q.scalar)
    d1 = finalize(p, cfg)
    d2 = finalize(partial_fingerprint(_ue(4, day="2026-02-22"), cfg), cfg)
    both = concat_fingerprints([d1, d2])
    assert both.scalar.index.get_level_values("date").nunique() == 2
    assert len(both.ring_direction) == 4 and len(both.grid_long) == len(d1.grid_long) + len(d2.grid_long)


def test_merge_requires_input():
    with pytest.raises(ValueError):
        merge([])
