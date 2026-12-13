import numpy as np
import pandas as pd

from coverage_intelligence.config import CFSCDConfig, real_data_config
from coverage_intelligence.detection import (
    EffectiveBaseline,
    _clusters,
    _detrend_by_ring,
    ensemble_vote,
    local_change_flags,
)

N_RINGS, N_DIRS = 4, 12
DAY = pd.Timestamp("2026-06-01")


def _rd_frame(mean, count):
    cols = {}
    for i in range(N_RINGS * N_DIRS):
        cols[f"rd_{i}_mean"] = [mean[i]]
        cols[f"rd_{i}_count"] = [count[i]]
    return pd.DataFrame(cols, index=pd.MultiIndex.from_tuples([("A", DAY)], names=["cell_id", "date"]))


def _baseline(mean, mad, count):
    med = _rd_frame(mean, count)
    mad_df = med.copy()
    for i in range(N_RINGS * N_DIRS):
        mad_df[f"rd_{i}_mean"] = mad[i]
    valid = pd.Series(True, index=med.index)
    return EffectiveBaseline(median=med, mad=mad_df, is_valid=valid, source=pd.Series("own", index=med.index))


def _cfg(**kw):
    return CFSCDConfig(ring_edges_m=[0, 100, 200, 300], n_direction_sectors=N_DIRS, local_change=True, **kw)


def test_detrend_removes_ring_level_but_keeps_direction_shape():
    x = np.array([[-80.0] * N_DIRS + [-90.0] * N_DIRS])
    x[0, 3] = -86.0
    w = np.ones_like(x)
    r = _detrend_by_ring(x, w, N_DIRS)
    assert abs(r[0, N_DIRS:].sum()) < 1e-9 and abs(r[0, :N_DIRS].sum()) < 1e-9
    assert r[0, 3] < -5 and abs(r[0, N_DIRS + 3]) < 1e-9


def test_clusters_wrap_around_north():
    m = np.zeros((N_RINGS, N_DIRS), dtype=bool)
    m[1, 0] = m[1, 11] = m[2, 11] = True
    m[3, 5] = True
    comps = sorted(_clusters(m), key=len)
    assert [len(c) for c in comps] == [1, 3]


def test_local_change_flags_locates_drop():
    base = np.full(N_RINGS * N_DIRS, -90.0)
    curr = base.copy()
    # suy giam 10 dB o ring 1-2, huong 3-4 (90-150 do)
    for r in (1, 2):
        for d in (3, 4):
            curr[r * N_DIRS + d] -= 10.0
    count = np.full(N_RINGS * N_DIRS, 20.0)
    out = local_change_flags(_rd_frame(curr, count), _baseline(base, np.full_like(base, 1.0), count), _cfg())
    r = out.iloc[0]
    assert r["local_flag"] and r["local_n_bins"] == 4
    assert r["local_drop_db"] == -10.0
    assert (r["local_ring_start_m"], r["local_ring_end_m"]) == (100, 300)
    assert (r["local_dir_start_deg"], r["local_dir_end_deg"]) == (90.0, 150.0)


def test_local_change_ignores_sparse_bins_and_small_clusters():
    base = np.full(N_RINGS * N_DIRS, -90.0)
    curr = base.copy()
    curr[1 * N_DIRS + 3] -= 10.0  # mot o le
    curr[2 * N_DIRS + 7] -= 10.0
    count = np.full(N_RINGS * N_DIRS, 20.0)
    count[2 * N_DIRS + 7] = 2  # it mau -> bo qua
    out = local_change_flags(_rd_frame(curr, count), _baseline(base, np.full_like(base, 1.0), count), _cfg())
    assert not out.iloc[0]["local_flag"]
    assert out.iloc[0]["local_n_bins"] == 1


def _flags(rule, ssi, ts, local, sample_drop=0.0):
    idx = pd.MultiIndex.from_tuples([("A", DAY)], names=["cell_id", "date"])
    return (pd.DataFrame({"rule_flag": [rule], "sample_drop_pct": [sample_drop]}, index=idx),
            pd.DataFrame({"ssi": [0.5], "ssi_flag": [ssi]}, index=idx),
            pd.DataFrame({"ts_flag": [ts]}, index=idx),
            pd.DataFrame({"local_flag": [local]}, index=idx))


def test_ensemble_shape_votes_modes():
    rule, ssi, ts, local = _flags(False, True, False, True)
    combined = ensemble_vote(rule, ssi, ts, _cfg(), local).iloc[0]
    assert combined["votes"] == 1 and not combined["is_anomaly"]  # chi thay doi hinh dang: 1 phieu
    separate = ensemble_vote(rule, ssi, ts, _cfg(shape_votes="separate"), local).iloc[0]
    assert separate["votes"] == 2 and separate["is_anomaly"]


def test_outage_bypass():
    rule, ssi, ts, local = _flags(True, False, False, False, sample_drop=0.9)
    assert not ensemble_vote(rule, ssi, ts, _cfg(), local).iloc[0]["is_anomaly"]
    out = ensemble_vote(rule, ssi, ts, _cfg(outage_bypass_sample_drop=0.8), local).iloc[0]
    assert out["is_anomaly"] and out["outage_bypass"]


def test_defaults_unchanged_and_real_config_enables_c():
    d = CFSCDConfig()
    assert d.ssi_mode == "raw" and not d.local_change and d.shape_votes == "shape" and d.outage_bypass_sample_drop is None
    r = real_data_config()
    assert r.ssi_mode == "detrended" and r.local_change and r.shape_votes == "separate"
