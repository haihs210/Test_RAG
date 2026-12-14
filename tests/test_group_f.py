"""Nhom F: phieu ho so theo khoang cach, dich chuyen mau, tram moi bao ngay, danh gia kich ban tu tu."""

import numpy as np
import pandas as pd

from coverage_intelligence import CFSCDConfig
from coverage_intelligence.detection import EffectiveBaseline, radial_profile_flags, sample_shift_flags
from coverage_intelligence.evaluation import significant_day
from coverage_intelligence.synthetic import ScenarioSpec

N_RINGS, N_DIRS = 6, 12


def _cfg():
    return CFSCDConfig(ring_edges_m=(0, 100, 200, 400, 700, 1000), n_direction_sectors=N_DIRS)


def _tables(curr_mean, curr_count, base_mean, base_count):
    """Mot dong (cell, ngay): bang ring x direction hien tai va baseline."""
    idx = pd.MultiIndex.from_tuples([("C1", pd.Timestamp("2026-03-10"))], names=["cell_id", "date"])
    nb = N_RINGS * N_DIRS

    def frame(mean, count):
        data = {}
        for i in range(nb):
            data[f"rd_{i}_mean"] = [mean.ravel()[i]]
            data[f"rd_{i}_count"] = [count.ravel()[i]]
            data[f"rd_{i}_density"] = [count.ravel()[i] / count.sum()]
        return pd.DataFrame(data, index=idx)

    rd = frame(curr_mean, curr_count)
    med = frame(base_mean, base_count)
    mad = med * 0 + 1.0
    base = EffectiveBaseline(median=med, mad=mad, is_valid=pd.Series(True, index=idx),
                             source=pd.Series("own", index=idx))
    return rd, base


def _base():
    mean = np.repeat(np.linspace(-70, -105, N_RINGS)[:, None], N_DIRS, axis=1)
    count = np.full((N_RINGS, N_DIRS), 40.0)
    return mean, count


def test_radial_profile_flags_near_zone_drop_not_noise():
    bm, bc = _base()
    rng = np.random.default_rng(1)
    rd, base = _tables(bm + rng.normal(0, 0.5, bm.shape), bc, bm, bc)
    assert not radial_profile_flags(rd, base, _cfg())["radial_flag"].iloc[0]
    tilt = bm.copy()
    tilt[:3] -= 5.0  # vung gan yeu di 5 dB, vung xa (mau con lai) khong doi
    rd, base = _tables(tilt, bc, bm, bc)
    out = radial_profile_flags(rd, base, _cfg())
    assert out["radial_flag"].iloc[0]
    assert out["radial_inner_db"].iloc[0] < -4 and abs(out["radial_outer_db"].iloc[0]) < 0.5


def test_sample_shift_flags_lost_mass_with_stable_rsrp_only():
    bm, bc = _base()
    cc = bc.copy()
    cc[3:, 2:6] = 3.0  # vung xa, 4 huong: mat 90% mau, RSRP con lai khong doi
    rd, base = _tables(bm, cc, bm, bc)
    out = sample_shift_flags(rd, base, _cfg())
    assert out["shift_flag"].iloc[0]
    assert out["shift_mass_lost"].iloc[0] >= 0.1 and out["shift_loss"].iloc[0] > 0.8
    assert 60 <= out["shift_dir_start_deg"].iloc[0] <= 60 and out["shift_dir_end_deg"].iloc[0] == 180
    # Mau con lai yeu di (che chan / tilt) -> khong phai tram khac lay vung
    weak = bm.copy()
    weak[3:, 2:6] -= 8.0
    rd, base = _tables(weak, cc, bm, bc)
    assert not sample_shift_flags(rd, base, _cfg())["shift_flag"].iloc[0]
    # Khong mat mau -> khong bao
    rd, base = _tables(bm, bc, bm, bc)
    assert not sample_shift_flags(rd, base, _cfg())["shift_flag"].iloc[0]


def test_significant_day_for_gradual_scenarios():
    s = ScenarioSpec("C1", "SHADOW_GROWTH", 10, {"rate_db_per_day": 0.4})
    assert significant_day(s) == 25  # 6 dB / 0,4 dB/ngay = 15 ngay
    s = ScenarioSpec("C1", "AZIMUTH_CREEP", 12, {"rate_deg_per_day": -2.0})
    assert significant_day(s) == 20
    assert significant_day(ScenarioSpec("C1", "OUTAGE", 18, {})) == 18


def test_peer_bypass_alerts_new_site_on_first_day():
    from coverage_intelligence.pipeline import _apply_special_and_persistence
    idx = pd.MultiIndex.from_tuples([("C1", d) for d in pd.date_range("2026-03-02", periods=3)],
                                    names=["cell_id", "date"])
    det = pd.DataFrame({"is_anomaly": [True, True, True], "outage_bypass": False,
                        "peer_bypass": [True, False, False]}, index=idx)
    _apply_special_and_persistence(det, CFSCDConfig(persistence_days=2))
    assert det["is_anomaly"].tolist() == [True, True, True]
    det2 = det.drop(columns="peer_bypass")
    det2["is_anomaly"] = [True, True, True]
    _apply_special_and_persistence(det2, CFSCDConfig(persistence_days=2))
    assert det2["is_anomaly"].tolist() == [False, True, True]
