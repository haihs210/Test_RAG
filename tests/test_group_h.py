"""Nhom H: chuoi thoi gian trung thuc, bao ngay khi bang chung manh, phieu xu huong, RCA theo cum."""

import numpy as np
import pandas as pd
import pytest

from coverage_intelligence import CFSCDConfig
from coverage_intelligence.detection import trend_flags
from coverage_intelligence.pipeline import CoverageIntelligencePipeline
from coverage_intelligence.rca import _score_patterns
from coverage_intelligence.synthetic import generate_demo_dataset


def _rd(n_days=20, n_rings=3, n_dirs=12, slope=None, seed=0):
    """Bang Ring x Direction gia lap mot cell: slope = {bin: dB/ngay}."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-03-02", periods=n_days, freq="D")
    nb = n_rings * n_dirs
    vals = -90 + rng.normal(0, 0.5, (n_days, nb)) + np.linspace(0, -20, nb)  # bup song: o manh/yeu khac nhau
    # dao dong chung ca cell (vd. cuoi tuan) - phai bi loai
    vals += np.where(dates.dayofweek >= 5, -2.0, 0.0)[:, None]
    for b, s in (slope or {}).items():
        vals[:, b] += s * np.arange(n_days)
    data = {}
    for b in range(nb):
        data[f"rd_{b}_mean"] = vals[:, b]
        data[f"rd_{b}_count"] = np.full(n_days, 50.0)
    idx = pd.MultiIndex.from_arrays([["C1"] * n_days, dates], names=["cell_id", "date"])
    return pd.DataFrame(data, index=idx)


def test_trend_flags_gradual_sector_drop_not_weekend():
    cfg = CFSCDConfig(ring_edges_m=(0, 300, 600), n_direction_sectors=12, local_min_count=5)
    quiet = trend_flags(_rd(), cfg)
    assert not quiet["trend_flag"].any()
    # 2 o lien ke giam 0,5 dB/ngay
    drift = trend_flags(_rd(slope={13: -0.5, 14: -0.5}), cfg)
    assert drift["trend_flag"].iloc[-1]
    assert drift["trend_total_db"].iloc[-1] < -5
    assert drift["trend_up_bins"].iloc[-1] == 0


def test_trend_up_bins_for_rotation():
    cfg = CFSCDConfig(ring_edges_m=(0, 300, 600), n_direction_sectors=12, local_min_count=5)
    rot = trend_flags(_rd(slope={13: -0.5, 14: -0.5, 17: 0.5, 18: 0.5}), cfg)
    assert rot["trend_flag"].iloc[-1]
    assert rot["trend_up_bins"].iloc[-1] >= 2


def _row(**kw):
    base = dict(rsrp_drop_db=0.5, radius_change_signed=0.0, sample_drop_pct=0.0, ssi=0.95)
    base.update(kw)
    return pd.Series(base)


def test_local_cluster_scores_shadowing_vs_azimuth():
    loc = dict(local_n_bins=6, local_drop_db=-9.0, local_dir_start_deg=30.0, local_dir_end_deg=90.0)
    sh = _score_patterns(_row(**loc, local_up_bins=0), 0.0, 0.0, 0.0, 0.0, "own")
    az = _score_patterns(_row(**loc, local_up_bins=5), 0.0, 0.0, 0.0, 0.0, "own")
    assert sh["SHADOWING"] > 0.3 and sh["SHADOWING"] > sh["AZIMUTH_DRIFT"]
    assert az["AZIMUTH_DRIFT"] > az["SHADOWING"]


@pytest.fixture(scope="module")
def ts_run():
    cells, scen, ue, alarms = generate_demo_dataset(n_cells=30, n_days=28, base_samples_per_cell_day=600, seed=11)
    normal = set(cells.cell_id) - {s.cell_id for s in scen}
    out = {}
    for robust in (False, True):
        cfg = CFSCDConfig(baseline_day_type="weekday_weekend", ts_robust=robust)
        d = CoverageIntelligencePipeline(cfg).run(ue, cells, alarms).detection.reset_index()
        late = d[((d.date - d.date.min()).dt.days >= 15) & d.cell_id.isin(normal)]
        out[robust] = late["ts_flag"].astype(float).mean()
    return out


def test_robust_time_series_is_not_a_free_vote(ts_run):
    # H1: CUSUM khong reset -> phieu chuoi thoi gian bat phan lon ngay binh thuong
    assert ts_run[True] < 0.05
    assert ts_run[True] < ts_run[False] / 3
