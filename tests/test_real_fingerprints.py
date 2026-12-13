import numpy as np
import pandas as pd
import pytest

from coverage_intelligence.config import CFSCDConfig, real_data_config
from coverage_intelligence.features import compute_fingerprints
from coverage_intelligence.real_fingerprints import (
    attach_ta_distance,
    build_fingerprint_layers,
    kpi_bin_table,
    kpi_cell_features,
    pathloss_fit,
    physical_features,
    select_layer,
    serving_direction,
)

DAY = pd.Timestamp("2026-02-21")


def _ue(n_calls=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_calls):
        d = float(rng.uniform(60, 1400))
        b = float((90 + rng.normal(0, 25)) % 360)
        rsrp = -80.0 - 35.0 * np.log10(d / 100.0) + rng.normal(0, 2)  # n = 3.5
        for role, prof, dr in [("ACTIVE", "Roads (Outdoor)", 0.0), ("SECONDARY", "Lower floors", -3.0),
                               ("CANDIDATE", "Roads (Outdoor)", -6.0)]:
            rows.append({"cell_id": "C1", "site_id": "S1", "date": DAY, "call_index": c,
                         "timestamp": DAY + pd.Timedelta(seconds=c), "active_status": role,
                         "location_profile": prof, "distance_m": d, "bearing_deg": b,
                         "rsrp_dbm": rsrp + dr, "weight_s": 1.0 + (c % 3)})
    return pd.DataFrame(rows)


def test_layers_select_roles_and_profiles():
    ue = _ue()
    assert set(select_layer(ue, "serving")["active_status"]) == {"ACTIVE", "SECONDARY"}
    so = select_layer(ue, "serving_outdoor")
    assert set(so["active_status"]) == {"ACTIVE"}  # SECONDARY o day la indoor
    assert len(select_layer(ue, "radio")) == len(ue)
    layers = build_fingerprint_layers(ue, real_data_config())
    assert set(layers) == {"serving", "serving_outdoor", "radio"}
    assert layers["radio"].scalar.loc[("C1", DAY), "sample_count"] == len(ue)


def test_weighted_fingerprint_uses_time_weights_and_call_confidence():
    ue = pd.DataFrame({
        "cell_id": ["A"] * 3, "date": [DAY] * 3, "call_index": [1, 1, 2],
        "distance_m": [100.0, 110.0, 120.0], "bearing_deg": [10.0, 12.0, 14.0],
        "rsrp_dbm": [-90.0, -90.0, -100.0], "weight_s": [1.0, 1.0, 8.0],
    })
    cfg = real_data_config(weight_cap_s=100.0)
    fp = compute_fingerprints(ue, cfg)
    sc = fp.scalar.loc[("A", DAY)]
    assert sc["rsrp_mean"] == pytest.approx((-90 * 2 - 100 * 8) / 10)  # trung binh theo thoi gian
    assert sc["pct_poor"] == pytest.approx(0.0)
    assert sc["n_calls"] == 2
    assert sc["weight_sum_s"] == pytest.approx(10.0)
    rd = fp.ring_direction.loc[("A", DAY)]
    assert rd["rd_24_calls"] == 2 and rd["rd_24_count"] == 3  # ring 2 (100-150 m) x 12 huong + huong 0
    assert rd["rd_24_confidence"] == pytest.approx(2 / (2 + cfg.confidence_half_count))


def test_weight_cap_limits_long_static_record():
    ue = pd.DataFrame({
        "cell_id": ["A"] * 2, "date": [DAY] * 2, "call_index": [1, 2], "distance_m": [100.0, 100.0],
        "bearing_deg": [0.0, 0.0], "rsrp_dbm": [-80.0, -100.0], "weight_s": [1.0, 1000.0],
    })
    fp = compute_fingerprints(ue, real_data_config(weight_cap_s=1.0))
    assert fp.weight_cap_s == 1.0
    assert fp.scalar.loc[("A", DAY), "rsrp_mean"] == pytest.approx(-90.0)


def test_sparse_grid_follows_ring_step_and_drops_outside():
    ue = pd.DataFrame({
        "cell_id": ["A"] * 3, "date": [DAY] * 3, "call_index": [1, 2, 3],
        "distance_m": [75.0, 75.0, 4000.0], "bearing_deg": [90.0, 90.0, 0.0],
        "rsrp_dbm": [-80.0, -82.0, -110.0], "weight_s": [1.0, 1.0, 1.0],
    })
    cfg = real_data_config(fine_step_m=50.0, fine_until_m=1500.0)
    fp = compute_fingerprints(ue, cfg)
    assert cfg.grid_cell_m == 50.0 and fp.n_grid_x == 60
    g = fp.grid_long
    assert len(g) == 1  # mau o 4 km nam ngoai luoi -> bi bo, khong don vao vien
    assert g.iloc[0]["count"] == 2
    # x = +75 m (huong Dong) -> o thu (1500 + 75) // 50 = 31; y = 0 -> o 30
    assert (g.iloc[0]["grid_x"], g.iloc[0]["grid_y"]) == (31, 30)
    assert fp.grid_matrix("A")[31, 30] == pytest.approx(-81.0)
    # ring van tinh mau 4 km
    assert fp.scalar.loc[("A", DAY), "sample_count"] == 3


def test_default_config_unchanged_for_synthetic_path():
    cfg = CFSCDConfig()
    assert cfg.weight_col is None and cfg.calls_col is None and not cfg.grid_sparse and cfg.grid_outside == "clip"


def test_real_data_config_direction_step():
    assert real_data_config(direction_step_deg=20).n_direction_sectors == 18
    with pytest.raises(ValueError):
        real_data_config(direction_step_deg=25)


def test_pathloss_fit_recovers_exponent():
    ue = select_layer(_ue(n_calls=200), "serving_outdoor")
    pl = pathloss_fit(ue, real_data_config()).loc[("C1", DAY)]
    assert pl["pathloss_exponent"] == pytest.approx(3.5, abs=0.2)
    assert pl["rsrp_at_100m_dbm"] == pytest.approx(-80.0, abs=1.0)
    assert pl["pathloss_r2"] > 0.9


def test_serving_direction_and_physical_features():
    ue = _ue(n_calls=80)
    sd = serving_direction(ue).loc[("C1", DAY)]
    assert abs(((sd["est_azimuth_deg"] - 90 + 180) % 360) - 180) < 10
    cells = pd.DataFrame({"cell_id": ["C1"], "azimuth_deg": [60.0]})
    phys = physical_features(select_layer(ue, "serving_outdoor"), real_data_config(), cells).loc[("C1", DAY)]
    assert phys["azimuth_deviation_deg"] == pytest.approx(30.0, abs=10)


def _kpi():
    t = DAY + pd.Timedelta(seconds=1)
    rows = [
        {"record_type": "CQI", "value0": 10.0, "value1": np.nan, "weight": 30.0},
        {"record_type": "CQI", "value0": 14.0, "value1": np.nan, "weight": 10.0},
        {"record_type": "PUSCH SINR", "value0": 12.0, "value1": 5.0, "weight": 50.0},
        {"record_type": "UL Pwr Restrict Rate", "value0": 0.2, "value1": np.nan, "weight": 100.0},
        {"record_type": "DROP", "value0": np.nan, "value1": np.nan, "weight": 1.0},
        {"record_type": "DISTANCE", "value0": 234.0, "value1": 234.36, "weight": 1.0},
    ]
    df = pd.DataFrame(rows)
    df["call_index"] = 0
    df["timestamp"] = t
    df["date"] = DAY
    df["cell_id"] = "C1"
    df["distance_m"] = 300.0
    df["bearing_deg"] = 95.0
    return df


def test_kpi_cell_and_bin_features():
    kpi = _kpi()
    power = _ue(n_calls=50)
    cell = kpi_cell_features(kpi, power).loc[("C1", DAY)]
    assert cell["cqi_mean"] == pytest.approx((10 * 30 + 14 * 10) / 40)
    assert cell["pusch_sinr_db_mean"] == pytest.approx(12.0)
    assert cell["pusch_value1_mean"] == pytest.approx(5.0)
    assert cell["ul_pwr_restrict_rate_mean"] == pytest.approx(0.2)
    assert cell["drop_count"] == 1 and cell["serving_calls"] == 50
    assert cell["drop_per_100_calls"] == pytest.approx(2.0)
    bins = kpi_bin_table(kpi[kpi["record_type"] != "DISTANCE"], real_data_config())
    assert len(bins) == 1
    b = bins.iloc[0]
    assert b["ring_start_m"] == 300 and b["direction_start_deg"] == 90 and b["drop_count"] == 1


def test_attach_ta_distance_matches_same_call_and_cell():
    power = _ue(n_calls=3)
    kpi = pd.DataFrame({
        "call_index": [1, 1], "timestamp": [DAY + pd.Timedelta(seconds=1, milliseconds=500), DAY + pd.Timedelta(seconds=30)],
        "cell_id": ["C1", "C1"], "record_type": ["DISTANCE", "DISTANCE"], "value0": [156.0, 999.0],
    })
    out = attach_ta_distance(power, kpi)
    assert set(out["active_status"]) == {"ACTIVE"}
    r = out.set_index("call_index")["ta_distance_m"]
    assert r.loc[1] == pytest.approx(156.0)  # ban tin lech 0,5 s; ban tin lech 29 s bi bo
    assert np.isnan(r.loc[0]) and np.isnan(r.loc[2])
