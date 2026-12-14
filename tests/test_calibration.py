import numpy as np
import pandas as pd

from coverage_intelligence.calibration import calibrate_thresholds
from coverage_intelligence.config import CFSCDConfig, real_data_config


def _det(n=1000, noisy=True, seed=0):
    rng = np.random.default_rng(seed)
    scale = 5.0 if noisy else 0.1
    return pd.DataFrame({
        "baseline_source": ["own"] * n,
        "insufficient_data": [False] * n,
        "rsrp_drop_db": rng.normal(0, scale, n),
        "radius_change_pct": np.abs(rng.normal(0, scale / 10, n)),
        "sample_drop_pct": rng.uniform(-1, 0.5 if not noisy else 0.9, n),
        "ssi": rng.uniform(0.5 if noisy else 0.99, 1.0, n),
        "ts_ewma_z": np.abs(rng.normal(0, scale, n)),
        "ts_cusum_abs": np.abs(rng.normal(0, scale * 3, n)),
        "ts_stl_z": np.abs(rng.normal(0, scale, n)),
        "local_drop_db": -np.abs(rng.normal(0, scale * 2, n)),
        "local_n_bins": rng.integers(1, 5, n),
    })


def test_noisy_data_tightens_every_threshold_to_target_rate():
    cfg = real_data_config()
    new, rep = calibrate_thresholds(_det(), cfg, target_rate=0.03)
    assert new.rule_rsrp_drop_db > cfg.rule_rsrp_drop_db
    assert new.ssi_detrended_alert_threshold < cfg.ssi_detrended_alert_threshold
    assert new.cusum_h > cfg.cusum_h
    d = _det()
    assert abs((d["rsrp_drop_db"] >= new.rule_rsrp_drop_db).mean() - 0.01) < 0.006
    assert abs((d["ssi"] < new.ssi_detrended_alert_threshold).mean() - 0.03) < 0.01
    assert set(rep.columns) >= {"tham_so", "gia_tri_cu", "gia_tri_moi"}


def test_clean_data_never_loosens():
    cfg = CFSCDConfig()
    new, _ = calibrate_thresholds(_det(noisy=False), cfg)
    assert new.rule_rsrp_drop_db == cfg.rule_rsrp_drop_db
    assert new.ssi_alert_threshold == cfg.ssi_alert_threshold
    assert new.ewma_z_threshold == cfg.ewma_z_threshold


def test_rows_without_baseline_or_data_are_ignored():
    d = _det()
    d.loc[:, "baseline_source"] = "none"
    cfg = real_data_config()
    new, rep = calibrate_thresholds(d, cfg)
    assert new == cfg and rep["so_cell_ngay_dung_hieu_chuan"].iloc[0] == 0


def test_extreme_noise_hits_limit_and_is_flagged():
    d = _det()
    d["rsrp_drop_db"] = d["rsrp_drop_db"] * 20  # du lieu vo nghia
    new, rep = calibrate_thresholds(d, real_data_config())
    assert new.rule_rsrp_drop_db == 15.0
    row = rep.set_index("tham_so").loc["rule_rsrp_drop_db"]
    assert bool(row["cham_gioi_han"]) and "GIOI HAN" in row["ghi_chu"]


def test_drift_thresholds_calibrated_separately():
    d = _det()
    rng = np.random.default_rng(1)
    d["ssi_cusum"] = rng.exponential(3.0, len(d))
    d["ref_ssi"] = 1 - rng.exponential(0.05, len(d))
    cfg = real_data_config()
    new, rep = calibrate_thresholds(d, cfg, target_rate=0.03)
    assert new.ssi_cusum_h > cfg.ssi_cusum_h
    assert new.ref_ssi_alert_threshold is not None and new.ref_ssi_alert_threshold < cfg.ssi_detrended_alert_threshold
    assert abs((d["ref_ssi"] < new.ref_ssi_alert_threshold).mean() - 0.01) < 0.006


def test_group_f_thresholds_calibrated():
    import numpy as np
    import pandas as pd
    from coverage_intelligence import CFSCDConfig
    from coverage_intelligence.calibration import calibrate_thresholds
    rng = np.random.default_rng(0)
    n = 2000
    d = pd.DataFrame({"baseline_source": "own", "radial_inner_db": rng.normal(0, 2.5, n),
                      "radial_outer_db": rng.normal(0, 2.5, n), "radial_slope_db": rng.normal(0, 2.5, n),
                      "shift_mass_lost": rng.uniform(0, 0.4, n), "shift_rsrp_delta_db": 0.0})
    cfg = CFSCDConfig(radial_profile=True, sample_shift=True)
    new, rep = calibrate_thresholds(d, cfg, target_rate=0.02)
    assert new.radial_min_drop_db > cfg.radial_min_drop_db
    assert new.shift_min_mass > cfg.shift_min_mass
    assert {"radial_min_drop_db", "shift_min_mass"} <= set(rep["tham_so"])
