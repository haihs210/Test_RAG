import numpy as np
import pandas as pd

from coverage_intelligence.azimuth_audit import AzimuthAuditConfig, audit_azimuth, estimate_serving_direction


def _ue(cell, center_deg, n_calls=60, spread=20.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_calls):
        b = (center_deg + rng.normal(0, spread)) % 360
        for _ in range(3):
            rows.append({"cell_id": cell, "call_index": c, "active_status": "ACTIVE", "bearing_deg": b,
                         "distance_m": 400.0, "location_profile": "Roads (Outdoor)"})
    return rows


def _cells():
    return pd.DataFrame({
        "cell_id": ["4G-S1M11-HCM", "4G-S1M12-HCM", "4G-S1M13-HCM", "4G-S1M51-HCM"],
        "site_id": ["4G-S1-HCM"] * 4,
        "band": ["L1800", "L1800", "L1800", "L2100"],
        "azimuth_deg": [0.0, 120.0, 240.0, 0.0],
        "antenna_height_m": [25.0] * 4,
    })


def test_estimate_recovers_center_and_ignores_filtered_rows():
    rows = _ue("A", 350.0) + [{"cell_id": "A", "call_index": 999, "active_status": "CANDIDATE", "bearing_deg": 180.0,
                                "distance_m": 400.0, "location_profile": "Roads (Outdoor)"}]
    est = estimate_serving_direction(pd.DataFrame(rows)).set_index("cell_id").loc["A"]
    assert abs(((est["est_azimuth_deg"] - 350 + 180) % 360) - 180) < 8
    assert est["n_calls"] == 60
    assert est["concentration_R"] > 0.8


def test_audit_flags_deviation_swap_and_cross_band():
    ue = pd.DataFrame(
        _ue("4G-S1M11-HCM", 5, seed=1)        # dung
        + _ue("4G-S1M12-HCM", 238, seed=2)    # trung azimuth cua M13 -> nghi khai bao nham
        + _ue("4G-S1M13-HCM", 330, seed=3)    # lech ~90 do
        + _ue("4G-S1M51-HCM", 80, seed=4)     # L2100 sector 1 lech ~80 do, L1800 sector 1 dung
    )
    res = audit_azimuth(estimate_serving_direction(ue), _cells()).set_index("cell_id")
    assert res.loc["4G-S1M11-HCM", "ket_luan"] == "Phù hợp"
    assert res.loc["4G-S1M12-HCM", "ket_luan"] == "Nghi khai báo nhầm với 4G-S1M13-HCM"
    assert res.loc["4G-S1M13-HCM", "ket_luan"] == "Lệch lớn"
    assert res.loc["4G-S1M51-HCM", "doi_chieu_bang"] == "Chỉ băng này lệch"


def test_audit_insufficient_samples():
    ue = pd.DataFrame(_ue("4G-S1M11-HCM", 0, n_calls=10))
    res = audit_azimuth(estimate_serving_direction(ue), _cells(), AzimuthAuditConfig(min_calls=30))
    assert res.iloc[0]["ket_luan"] == "Không đủ mẫu"
