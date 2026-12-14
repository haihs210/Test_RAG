import gzip

import numpy as np
import pandas as pd
import pytest

from coverage_intelligence.config import real_data_ring_edges
from coverage_intelligence.loader_cell_config import load_cell_config_xlsx
from coverage_intelligence.mentor_log import (
    CleaningRules,
    HotspotRules,
    clean_measurements,
    flag_hotspot_points,
    limit_hotspots,
    read_mentor_power_log,
)

_HEADER = [
    "Call Index", "Record Type", "Timestamp", "Technology", "Value 0", "Weight",
    "Location Profile", "Is Static", "X", "Y", "Number Of Legs",
]
_SLOT = ["Sector Carrier_{i}", "EC\\IO_{i}", "EC_{i}", "ACTIVE_{i}", "Color Code_{i}"]


def _row(call, rtype, ts, weight, x, y, legs, profile="Roads (Outdoor)", value0="2006"):
    rec = [str(call), rtype, str(ts), "LTE", value0, str(weight), profile, "0", str(x), str(y), str(len(legs))]
    for i in range(3):
        if i < len(legs):
            cell, rsrq, rsrp, role, pci = legs[i]
            rec += [cell, str(rsrq), str(rsrp), role, str(pci)]
        else:
            rec += ["", "", "", "", ""]
    return "\t".join(rec)


def _write_log(path, rows, gz=False):
    header = list(_HEADER)
    for i in range(3):
        header += [c.format(i=i) for c in _SLOT]
    text = "\n".join(["\t".join(header)] + rows) + "\n"
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


@pytest.fixture
def sample_log(tmp_path):
    rows = [
        # ACTIVE + SECONDARY hop le + CANDIDATE
        _row(1, "POWER", 1771650000000, 2.5, 100, 200, [
            ("4G-Q01136M12-HCM", -9, -92, "ACTIVE", 407),
            ("4G-Q01136M52-HCM", -12, -95, "SECONDARY", 407),
            ("4G-Q01034M53-HCM", -15, -96, "CANDIDATE", 223),
        ]),
        # SECONDARY o san RSRQ -20 (bi loai) + cell Unidentified (bi loai)
        _row(1, "POWER", 1771650001000, 1.0, 101, 200, [
            ("4G-Q01136M12-HCM", -10, -93, "ACTIVE", 407),
            ("4G-Q01136M51-HCM", -20, -125, "SECONDARY", 405),
            ("Unidentified", -16, -110, "CANDIDATE", "N/A"),
        ]),
        # ban tin Weight = 0 (bi loai)
        _row(1, "POWER", 1771650001000, 0, 101, 200, [("4G-Q01136M12-HCM", -10, -93, "ACTIVE", 407)]),
        # leg NR (bi loai)
        _row(2, "POWER", 1771650002000, 0.5, 300, 400, [
            ("4G-Q01136M13-HCM", -8, -85, "ACTIVE", 408),
            ("452-2-6102717-12", -11, -90, "NR_PRIMARY", "N/A"),
        ], value0="2005"),
        # ban ghi khong phai POWER -> bo qua
        _row(2, "DISTANCE", 1771650002500, 1, 300, 400, [("4G-Q01136M13-HCM", "N/A", "N/A", "ACTIVE", "N/A")]),
    ]
    path = tmp_path / "log.txt.gz"
    _write_log(path, rows, gz=True)
    return path


def test_read_power_log_long_format(sample_log):
    m = read_mentor_power_log(str(sample_log), chunksize=2)  # chunk nho de kiem tra ghep khoi
    assert len(m) == 9  # 3 + 3 + 1 + 2 phep do tu 4 ban tin POWER
    assert set(m["active_status"].astype(str)) == {"ACTIVE", "SECONDARY", "CANDIDATE", "NR_PRIMARY"}
    first = m[(m["call_index"] == 1) & (m["slot"] == 0)].iloc[0]
    assert first["weight_s"] == pytest.approx(2.5)
    assert first["report_type"] == "2006"
    assert first["site_id"] == "4G-Q01136-HCM"
    assert first["location_profile"] == "Roads (Outdoor)"
    # gio dia phuong UTC+7: 05:00 UTC -> 12:00
    assert m["timestamp"].min() == pd.Timestamp(1771650000000, unit="ms") + pd.Timedelta(hours=7)
    assert isinstance(m["cell_id"].dtype, pd.CategoricalDtype)


def test_clean_measurements_applies_each_rule_once(sample_log):
    m = read_mentor_power_log(str(sample_log))
    clean, report = clean_measurements(m, CleaningRules())
    removed = dict(zip(report["quy_tac"], report["so_phep_do_bi_loai"]))
    assert removed["Weight = 0 (ban tin trung moc thoi gian)"] == 1
    assert removed["Cell 'Unidentified'"] == 1
    assert removed["Leg NR (NR_PRIMARY/SECONDARY/CANDIDATE)"] == 1
    assert removed["SECONDARY co RSRQ <= -19.5 dB"] == 1
    assert len(clean) == 9 - 4
    assert report["con_lai"].iloc[-1] == len(clean)
    assert "Unidentified" not in set(clean["cell_id"].astype(str))
    assert not clean["active_status"].astype(str).str.startswith("NR_").any()
    # SECONDARY co RSRQ hop le duoc giu lai
    assert ((clean["active_status"] == "SECONDARY") & (clean["ecio_db"] == -12)).sum() == 1


def test_clean_measurements_rules_can_be_disabled(sample_log):
    m = read_mentor_power_log(str(sample_log))
    clean, _ = clean_measurements(m, CleaningRules(
        drop_unidentified=False, drop_nr=False, secondary_rsrq_floor_db=None,
        drop_zero_weight=False, keep_roles=None))
    assert len(clean) == len(m)


def _hotspot_frame(n_hot_calls=60, n_other=10):
    rows = []
    for c in range(n_hot_calls):
        rows.append({"call_index": c, "cell_id": "A", "ue_x_m": 1.0, "ue_y_m": 1.0, "rsrp_dbm": -90.0})
    for c in range(n_other):
        rows.append({"call_index": 1000 + c, "cell_id": "A", "ue_x_m": 50.0 + c, "ue_y_m": 2.0, "rsrp_dbm": -95.0})
    df = pd.DataFrame(rows)
    df["cell_id"] = df["cell_id"].astype("category")
    return df


def test_flag_hotspot_points_counts_distinct_calls():
    hot = flag_hotspot_points(_hotspot_frame(), min_calls=50)
    assert len(hot) == 1
    assert hot.iloc[0]["n_calls"] == 60


def test_limit_hotspots_cap_keeps_max_calls_per_point_and_cell():
    df = _hotspot_frame()
    out, hot, summary = limit_hotspots(df, HotspotRules(min_calls=50, policy="cap", max_calls_per_point_cell=5))
    assert summary["so_diem_hut"] == 1
    assert summary["phep_do_tai_diem_hut"] == 60
    assert out["is_hotspot"].sum() == 5
    assert (~out["is_hotspot"]).sum() == 10
    assert summary["phep_do_bi_bo"] == 55


@pytest.mark.parametrize("policy,expected", [("flag", 70), ("drop", 10)])
def test_limit_hotspots_flag_and_drop(policy, expected):
    out, _, _ = limit_hotspots(_hotspot_frame(), HotspotRules(min_calls=50, policy=policy))
    assert len(out) == expected


def test_real_data_ring_edges_fine_then_coarse():
    edges = real_data_ring_edges()
    assert edges[:3] == [0, 50, 100]
    assert edges[30] == 1500
    assert edges[31:] == [2000.0, 3000.0, 5000.0]
    assert all(b > a for a, b in zip(edges, edges[1:]))


def test_cell_config_new_format_and_quality_report(tmp_path):
    cols = ["Tên trên hệ thống", "Longtitude", "Latitude", "TAC", "PhyCellID", "LcrID", "Băng tần",
            "ANTENNA_GAIN", "ANTENNA_HIGH", "MECHANICAL_TILT", "Electrical tilt", "TOTAL_TILT",
            "AZIMUTH", "Trạng thái hoạt động"]
    rows = [
        ["4G-Q12174M11-HCM", 106.61636, 10.85486, 6120, 261, 11, "L1800", 18, 21, 0, 9, 9, 340, "OnAir"],
        ["4G-Q12174M12-HCM", 106.61636, 10.85486, 6120, 263, 12, "L1800", 17, 21, 0, 9, 9, None, "OnAir"],
        ["4G-Q12174M12-HCM", 106.61636, 10.85486, 6120, 263, 12, "L1800", 17, 21, 0, 9, 9, 100, "OnAir"],
        ["4G-Q99999M11-HCM", None, None, 6120, 1, 11, "L900", 15, 30, 2, 4, 6, 20, "OffAir"],
    ]
    path = tmp_path / "cells.xlsx"
    pd.DataFrame(rows, columns=cols).to_excel(path, index=False)

    cfg = load_cell_config_xlsx(str(path))
    assert len(cfg) == 3  # ten trung giu dong dau
    r = cfg.set_index("cell_id").loc["4G-Q12174M11-HCM"]
    assert r["pci"] == 261 and r["azimuth_deg"] == 340 and r["antenna_height_m"] == 21
    assert r["status"] == "OnAir"
    q = cfg.attrs["quality_report"].set_index("van_de")["so_cell"]
    assert q["Tên cell trùng (giữ dòng đầu tiên)"] == 1
    assert q["Thiếu tọa độ"] == 1
    assert q["Thiếu azimuth"] == 1
    assert q["Không ở trạng thái OnAir"] == 1


def test_cell_config_missing_required_column_raises(tmp_path):
    path = tmp_path / "bad.xlsx"
    pd.DataFrame({"Tên trên hệ thống": ["A"], "Latitude": [10.0]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="Longtitude"):
        load_cell_config_xlsx(str(path))
