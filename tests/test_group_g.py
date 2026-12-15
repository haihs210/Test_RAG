"""Nhom G: do chinh xac RCA - dong bang baseline khi su co keo dai, "Chua xac dinh"."""

import numpy as np
import pandas as pd
import pytest

from coverage_intelligence import CFSCDConfig
from coverage_intelligence.baseline import find_outlier_dates
from coverage_intelligence.pipeline import CoverageIntelligencePipeline
from coverage_intelligence.synthetic import generate_demo_dataset


def _outage_scalar(n_normal=28, n_outage=30, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-03-02", periods=n_normal + n_outage, freq="D")
    vals = np.r_[-100 + rng.normal(0, 0.5, n_normal), -130 + rng.normal(0, 0.5, n_outage)]
    idx = pd.MultiIndex.from_arrays([["C1"] * len(dates), dates], names=["cell_id", "date"])
    return pd.DataFrame({"rsrp_mean": vals}, index=idx), dates[n_normal:]


def test_freeze_keeps_long_outage_out_of_baseline():
    scalar, outage_days = _outage_scalar()
    old = find_outlier_dates(scalar, CFSCDConfig())["C1"]
    new = find_outlier_dates(scalar, CFSCDConfig(incident_freeze_days=40))["C1"]
    # Hanh vi cu: sau khoang 2 tuan cac ngay mat song thanh "binh thuong"
    assert len(set(outage_days) & old) < len(outage_days) - 5
    # G1: ca dot (30 ngay < 40) bi loai khoi baseline
    assert set(outage_days) <= new


def test_freeze_cap_lets_baseline_absorb_new_state():
    scalar, outage_days = _outage_scalar()
    ex = find_outlier_dates(scalar, CFSCDConfig(incident_freeze_days=10))["C1"]
    assert set(outage_days[:10]) <= ex
    # sau muc tran: baseline hap thu trang thai moi (chi con ngay nhieu le te)
    assert len(set(outage_days[10:]) & ex) <= 2


@pytest.fixture(scope="module")
def small_run():
    cells, _, ue, alarms = generate_demo_dataset(n_cells=30, n_days=21, base_samples_per_cell_day=600, seed=7)
    cfg = CFSCDConfig(rca_min_confidence=0.3)
    return CoverageIntelligencePipeline(cfg).run(ue, cells, alarms)


def test_low_confidence_is_undetermined(small_run):
    a = small_run.alerts
    assert "top_cause_guess" in a
    low = a["top_confidence"] < 0.3
    assert (a.loc[low, "top_cause"] == "UNDETERMINED").all()
    assert (a.loc[~low, "top_cause"] == a.loc[~low, "top_cause_guess"]).all()
    assert a.loc[low, "top_cause_guess"].ne("UNDETERMINED").all()
