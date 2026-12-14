"""Nhom E: tham chieu co do tre, CUSUM tren SSI, gop nhieu ngay cho bo cum."""

import numpy as np
import pandas as pd

from coverage_intelligence import CFSCDConfig
from coverage_intelligence.baseline import BaselineResult
from coverage_intelligence.config import real_data_config
from coverage_intelligence.drift import lagged_reference, pool_ring_direction, ssi_cusum


def _idx(n, cell="C1", start="2026-03-02"):
    return pd.MultiIndex.from_tuples([(cell, d) for d in pd.date_range(start, periods=n)], names=["cell_id", "date"])


def test_lagged_reference_shifts_by_lag_and_respects_rebaseline():
    idx = _idx(40)
    med = pd.DataFrame({"rsrp_mean": np.arange(40, dtype=float)}, index=idx)
    own = BaselineResult(median=med, mad=med * 0 + 1.0, is_valid=pd.Series(True, index=idx))
    cfg = CFSCDConfig(reference_lag_days=28)
    ref = lagged_reference(own, cfg)
    assert not ref.is_valid.iloc[27] and ref.is_valid.iloc[28]
    assert ref.median["rsrp_mean"].iloc[35] == 7.0  # ngay 35 lay baseline cua ngay 7
    reb = {"C1": pd.Timestamp("2026-03-02") + pd.Timedelta(days=5)}
    ref2 = lagged_reference(own, cfg, reb)
    assert not ref2.is_valid.iloc[32] and ref2.is_valid.iloc[33]  # 33 - 28 = 5 >= ngay thay doi


def test_ssi_cusum_flags_small_persistent_drop_only():
    rng = np.random.default_rng(0)
    n = 60
    idx = _idx(n)
    base = 0.99 + rng.normal(0, 0.002, n)
    normal = pd.Series(base, index=idx)
    valid = pd.Series(True, index=idx)
    cfg = CFSCDConfig()
    assert not ssi_cusum(normal, valid, cfg)["ssi_cusum_flag"].any()
    drifted = normal.copy()
    drifted.iloc[40:] -= 0.012  # chi ~2 lan do dao dong moi ngay, duoi nguong SSI hang ngay
    out = ssi_cusum(drifted, valid, cfg)
    assert not out["ssi_cusum_flag"].iloc[:40].any()
    first = np.argmax(out["ssi_cusum_flag"].to_numpy())
    assert 40 < first <= 46


def test_pool_ring_direction_count_weighted():
    idx = _idx(3)
    rd = pd.DataFrame({"rd_0_mean": [-90.0, -100.0, -80.0], "rd_0_count": [10.0, 30.0, np.nan],
                       "rd_0_density": [0.2, 0.4, 0.0]}, index=idx)
    p = pool_ring_direction(rd, 3)
    assert p["rd_0_mean"].iloc[1] == -97.5  # (10*-90 + 30*-100)/40
    assert p["rd_0_count"].iloc[2] == 40.0
    assert p["rd_0_mean"].iloc[2] == -97.5  # ngay 3 khong co mau -> giu gop 2 ngay truoc
    assert pool_ring_direction(rd, 1) is rd


def test_real_data_config_enables_group_e():
    c = real_data_config()
    assert c.drift_detection and c.local_pool_days == 3 and c.reference_lag_days % 7 == 0
    assert not CFSCDConfig().drift_detection and CFSCDConfig().local_pool_days == 1
