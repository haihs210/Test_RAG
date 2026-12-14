"""Nhom D: CHS chat luong/bien dong, RCA moi, baseline loai ngay, xac nhan
nhieu ngay, ngay dac biet, file phan hoi, KPI cong don."""

import numpy as np
import pandas as pd
import pytest

from coverage_intelligence import CFSCDConfig
from coverage_intelligence.aggregate import finalize, partial_fingerprint, partial_kpi, partial_radio
from coverage_intelligence.baseline import _day_type, _window_idx
from coverage_intelligence.config import real_data_config
from coverage_intelligence.feedback import (
    VERDICT_FALSE,
    VERDICT_INTENDED,
    VERDICT_TRUE,
    alert_episodes,
    feedback_effects,
    feedback_summary,
    read_feedback,
    write_feedback_template,
)
from coverage_intelligence.health_score import quality_score
from coverage_intelligence.pipeline import _apply_special_and_persistence
from coverage_intelligence.rca import _score_patterns


def test_quality_score_redistributes_missing_weights():
    q = quality_score(pd.Series([0.8, 0.2]), pd.Series([0.1, 0.5]), cqi=pd.Series([12.0, np.nan]))
    # cell 0: tin hieu 85, CQI 100 -> (0.4*85 + 0.2*100) / 0.6
    assert q.loc[0, "quality"] == pytest.approx((0.4 * 85 + 0.2 * 100) / 0.6)
    # cell 1: chi co tin hieu
    assert q.loc[1, "quality"] == pytest.approx(100 * (0.2 + 0.5 * 0.3))


def _det(flags, dates=None, bypass=None):
    dates = dates or pd.date_range("2026-03-02", periods=len(flags))
    idx = pd.MultiIndex.from_tuples([("C1", d) for d in dates], names=["cell_id", "date"])
    d = pd.DataFrame({"is_anomaly": flags}, index=idx)
    if bypass is not None:
        d["outage_bypass"] = bypass
    return d


def test_persistence_two_of_three_days():
    d = _det([True, False, True, True, False, False, True])
    _apply_special_and_persistence(d, CFSCDConfig(persistence_days=2))
    # ngay 3: 2 trong 3 ngay (1, 3) -> canh bao; ngay 1 va ngay 7 don le -> khong
    assert d["is_anomaly"].tolist() == [False, False, True, True, False, False, False]
    assert d["is_anomaly_raw"].sum() == 4


def test_persistence_outage_bypass_and_special_day():
    days = pd.date_range("2026-03-02", periods=3)
    d = _det([True, True, True], bypass=[True, False, False])
    cfg = CFSCDConfig(persistence_days=2, special_dates=frozenset({days[1]}))
    _apply_special_and_persistence(d, cfg)
    assert d["is_anomaly"].tolist() == [True, False, True]
    assert d["special_day"].tolist() == [False, True, False]


def test_weekday_weekend_window_uses_same_day_type():
    dates = pd.date_range("2026-03-02", periods=30).to_numpy()  # bat dau thu Hai
    dt = _day_type(dates)
    excl = np.zeros(30, dtype=bool)
    cfg = CFSCDConfig(baseline_day_type="weekday_weekend")
    i = 27  # 2026-03-29 Chu nhat
    idx = _window_idx(dates, i, excl, dt, cfg)
    assert len(idx) >= 3 and (dt[idx] == 1).all()
    i = 26 - 2  # thu Sau
    idx = _window_idx(dates, i, excl, dt, cfg)
    assert (dt[idx] == 0).all() and len(idx) == cfg.baseline_window_days


def test_real_data_config_enables_group_d():
    c = real_data_config()
    assert c.baseline_day_type == "weekday_weekend" and c.persistence_days == 2 and c.chs_quality_mode == "time_share"
    assert CFSCDConfig().persistence_days == 1 and CFSCDConfig().baseline_day_type == "all"


def _row(**kw):
    base = dict(rsrp_drop_db=0.0, radius_change_signed=0.0, sample_drop_pct=0.0, ssi=0.99)
    base.update(kw)
    return base


def test_rca_neighbor_change_when_bins_stable():
    # UE rut vao trong (mat do o xa giam) va mat 30% mau nhung RSRP tung o khong doi
    row = _row(rsrp_drop_db=-2.0, radius_change_signed=-0.05, sample_drop_pct=0.3,
               _ctx=dict(bin_abs_delta_db=0.8, mean_dist_shift=-0.12, mass_shift=0.2))
    s = _score_patterns(row, 30.0, 3.0, 0.0, 0.25, "own")
    raw = s.pop("_raw")
    assert max(raw, key=raw.get) == "NEIGHBOR_CHANGE"


def test_rca_tilt_not_neighbor_when_bins_degrade():
    row = _row(rsrp_drop_db=5.0, radius_change_signed=-0.3, sample_drop_pct=0.1,
               _ctx=dict(bin_abs_delta_db=6.0, mean_dist_shift=-0.15, mass_shift=0.2))
    s = _score_patterns(row, 0.0, 0.0, 0.1, 0.0, "own")
    raw = s.pop("_raw")
    assert max(raw, key=raw.get) == "TILT_POWER_DRIFT"


def test_rca_ul_interference_from_kpi():
    row = _row(rsrp_drop_db=0.5, sample_drop_pct=0.05, ssi=0.98,
               _ctx=dict(ul_restrict_delta=0.2, pusch_sinr_delta=-5.0))
    s = _score_patterns(row, 0.0, 0.0, 0.0, 0.0, "own")
    raw = s.pop("_raw")
    assert max(raw, key=raw.get) == "UL_INTERFERENCE"


def _alerts():
    d = pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-10", "2026-03-04"])
    return pd.DataFrame({"cell_id": ["A", "A", "A", "B"], "date": d, "chs": [40.0, 35.0, 60.0, 55.0],
                         "top_cause": ["SHADOWING", "SHADOWING", "OUTAGE", "NEIGHBOR_CHANGE"]})


def test_feedback_roundtrip(tmp_path):
    ep = alert_episodes(_alerts())
    assert len(ep) == 3  # A: 2 dot (cach 7 ngay), B: 1 dot
    path = tmp_path / "fb.xlsx"
    write_feedback_template(_alerts(), str(path))
    # ky su dien file
    from openpyxl import load_workbook
    wb = load_workbook(path)
    ws = wb["Phan hoi"]
    hdr = [c.value for c in ws[1]]
    col = {h: i + 1 for i, h in enumerate(hdr)}
    answers = {}
    for r in range(2, ws.max_row + 1):
        cell, start = ws.cell(r, col["Cell"]).value, ws.cell(r, col["Từ ngày"]).value
        start = pd.Timestamp(start)
        if cell == "A" and start == pd.Timestamp("2026-03-02"):
            ws.cell(r, col["Kết quả xác minh"]).value = VERDICT_TRUE
            ws.cell(r, col["Nguyên nhân thực tế"]).value = "Che chắn"
            ws.cell(r, col["Ngày kết thúc sự cố"]).value = pd.Timestamp("2026-03-05").to_pydatetime()
        elif cell == "A":
            ws.cell(r, col["Kết quả xác minh"]).value = VERDICT_FALSE
        else:
            ws.cell(r, col["Kết quả xác minh"]).value = VERDICT_INTENDED
        answers[(cell, start)] = True
    wb.save(path)
    fb = read_feedback([str(path)])
    assert len(fb) == 3
    eff = feedback_effects(fb)
    assert eff.confirmed_incident_dates["A"] == set(pd.date_range("2026-03-02", "2026-03-05"))
    assert eff.rebaseline_from["B"] == pd.Timestamp("2026-03-04")
    summ = feedback_summary(fb).set_index("Nguyên nhân dự đoán")
    assert summ.loc["Che chắn", "ty_le_rca_dung"] == 1.0
    assert summ.loc["Mất sóng", "ty_le_bao_dong_gia"] == 1.0
    # xuat lai giu cau tra loi cu
    ep2 = write_feedback_template(_alerts(), str(tmp_path / "fb2.xlsx"), previous=fb)
    assert (ep2["Kết quả xác minh"] != "").sum() == 3


def test_kpi_and_radio_partials_finalize():
    cfg = CFSCDConfig(weight_col="weight_s", calls_col="call_index")
    d = pd.Timestamp("2026-03-02")
    ue = pd.DataFrame({"cell_id": ["X"] * 4, "site_id": ["S"] * 4, "date": [d] * 4, "distance_m": [100.0, 200, 300, 400],
                       "bearing_deg": [10.0, 20, 30, 40], "rsrp_dbm": [-90.0, -95, -100, -105], "weight_s": [1.0] * 4,
                       "call_index": [1, 1, 2, 2]})
    p = partial_fingerprint(ue, cfg)
    kpi = pd.DataFrame({"cell_id": ["X"] * 4, "date": [d] * 4,
                        "record_type": ["CQI", "CQI", "UL Pwr Restrict Rate", "DROP"],
                        "value0": [10.0, 8.0, 0.3, np.nan], "weight": [3.0, 1.0, 2.0, 1.0]})
    power = pd.DataFrame({"cell_id": ["X"] * 4, "date": [d] * 4, "active_status": ["ACTIVE"] * 4,
                          "call_index": [1, 1, 2, 3]})
    p.kpi = partial_kpi(kpi, power)
    p.radio = partial_radio(ue.assign(rsrp_dbm=-100.0), cfg)
    sc = finalize(p, cfg).scalar.loc[("X", d)]
    assert sc["cqi_mean"] == pytest.approx(9.5)
    assert sc["ul_pwr_restrict_rate_mean"] == pytest.approx(0.3)
    assert sc["serving_calls"] == 3 and sc["drop_count"] == 1
    assert np.isnan(sc["drop_per_100_calls"])  # < 30 cuoc goi
    assert sc["radio_sample_count"] == 4 and sc["radio_rsrp_mean"] == pytest.approx(-100.0)


def test_alert_episodes_groups_consecutive_days():
    import pandas as pd
    from coverage_intelligence.dashboard import alert_episodes
    a = pd.DataFrame({
        "cell_id": ["A", "A", "A", "A", "B", "A"],
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-20", "2026-01-02", "2026-01-21"]),
    })
    ep = alert_episodes(a)
    assert ep.nunique() == 3
    assert ep.iloc[0] == ep.iloc[1] == ep.iloc[2]
    assert ep.iloc[3] == ep.iloc[5] != ep.iloc[0]
