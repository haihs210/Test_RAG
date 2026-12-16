"""Tu hieu chuan nguong phat hien tren chinh du lieu dang chay (tam thoi,
cho toi khi co Ground Truth tu ky su xac nhan).

Ly do: cac nguong mac dinh (SSI 0,985 / 0,965, ban kinh doi 30%...) duoc
hieu chuan tren du lieu MO PHONG. Tren log Mentor that, nhieu lon hon nhieu
(RSRP giua cac cuoc goi trong cung mot o chenh ~9 dB, sai so dinh vi ~76 m),
nen dung nguyen nguong se canh bao hang loat.

Cach lam: chay phat hien mot lan, lay phan phoi diem so lien tuc cua tung bo
phat hien tren cac (cell, ngay) co baseline hop le va du du lieu, roi dat
nguong sao cho moi bo phat hien chi bat khoang ``target_rate`` cell-ngay
(chia deu cho cac phep thu con trong cung bo). Nguyen tac: CHI SIET CHAT
nguong so voi gia tri hien tai, khong bao gio noi long - du lieu sach thi
giu nguyen nguong mac dinh.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import numpy as np
import pandas as pd

from .config import CFSCDConfig


def _q(s: pd.Series, q: float) -> float:
    if s is None:
        return np.nan
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(np.quantile(s, q)) if len(s) else np.nan


# Gioi han siet nguong: vuot qua nghia la du lieu qua nhieu de hieu chuan
# (vd. ngay gia 6 phut, qua it mau), khong phai mang that su dao dong nhu vay.
LIMITS = {
    "rule_rsrp_drop_db": 15.0,
    "rule_radius_change_pct": 1.0,
    "rule_sample_drop_pct": 0.95,
    "ssi_alert_threshold": 0.80,
    "ssi_detrended_alert_threshold": 0.50,
    "ref_ssi_alert_threshold": 0.40,
    "ewma_z_threshold": 8.0,
    "cusum_h": 20.0,
    "stl_z_threshold": 8.0,
    "local_min_drop_db": 10.0,
    "ref_local_min_drop_db": 12.0,
    "ssi_cusum_h": 25.0,
    "radial_min_drop_db": 10.0,
    "shift_min_mass": 0.5,
    "trend_min_total_db": 10.0,
}


def calibrate_thresholds(
    detection: pd.DataFrame, cfg: CFSCDConfig, target_rate: float = 0.02
) -> Tuple[CFSCDConfig, pd.DataFrame]:
    """Tra ve ``(cfg_moi, bao_cao)``.

    ``detection`` la ``PipelineResult.detection`` cua lan chay dau. Chi dung
    cac dong co baseline (``baseline_source`` khac "none") va khong bi danh
    dau ``insufficient_data``.
    """
    d = detection
    if "baseline_source" in d:
        d = d[d["baseline_source"].astype(str) != "none"]
    if "insufficient_data" in d:
        d = d[~d["insufficient_data"].astype(bool)]
    rows, new = [], {}

    def tighten(param, current, proposed, higher_is_stricter, note):
        limit = LIMITS.get(param)
        capped = False
        if np.isnan(proposed):
            value = current
        else:
            value = max(current, proposed) if higher_is_stricter else min(current, proposed)
            if limit is not None and ((higher_is_stricter and value > limit) or (not higher_is_stricter and value < limit)):
                # Du lieu qua nhieu (vd. qua it mau/ngay): khong siet vuot gioi han
                # hop ly - bao de ky su xem lai thay vi dat nguong vo nghia.
                value, capped = limit, True
        new[param] = value
        rows.append({"tham_so": param, "gia_tri_cu": current, "de_xuat_theo_du_lieu": proposed,
                     "gia_tri_moi": value, "cham_gioi_han": capped,
                     "ghi_chu": note + (" - CHAM GIOI HAN: du lieu qua nhieu, can xem lai" if capped else "")})

    # Rule-based: 3 phep thu OR -> moi phep thu ~ target/3
    t3 = target_rate / 3
    tighten("rule_rsrp_drop_db", cfg.rule_rsrp_drop_db, _q(d.get("rsrp_drop_db"), 1 - t3), True,
            "RSRP trung binh giam (dB)")
    tighten("rule_radius_change_pct", cfg.rule_radius_change_pct, _q(d.get("radius_change_pct"), 1 - t3), True,
            "Ban kinh hieu dung doi (ty le)")
    tighten("rule_sample_drop_pct", cfg.rule_sample_drop_pct, min(_q(d.get("sample_drop_pct"), 1 - t3), 0.95), True,
            "So mau sut (ty le)")
    # SSI: thap la bat thuong
    ssi_param = "ssi_detrended_alert_threshold" if cfg.ssi_mode == "detrended" else "ssi_alert_threshold"
    tighten(ssi_param, getattr(cfg, ssi_param), _q(d.get("ssi"), target_rate), False, f"SSI ({cfg.ssi_mode})")
    # Time-series: 3 phep thu OR
    tighten("ewma_z_threshold", cfg.ewma_z_threshold, _q(d.get("ts_ewma_z"), 1 - t3), True, "|z| EWMA")
    tighten("cusum_h", cfg.cusum_h, _q(d.get("ts_cusum_abs"), 1 - t3), True, "CUSUM")
    tighten("stl_z_threshold", cfg.stl_z_threshold, _q(d.get("ts_stl_z"), 1 - t3), True, "|z| STL-lite")
    # Cum cuc bo: muc giam toi thieu (dB, so duong)
    if cfg.local_change and "local_drop_db" in d:
        score = (-d["local_drop_db"]).where(d["local_n_bins"] >= cfg.local_min_cluster_bins).fillna(0.0)
        tighten("local_min_drop_db", cfg.local_min_drop_db, _q(score, 1 - target_rate), True,
                "Muc giam trung binh cua cum (dB)")

    # Kenh so voi tham chieu 4 tuan (nhom E): nguong rieng
    if cfg.drift_detection:
        if "ssi_cusum" in d:
            tighten("ssi_cusum_h", cfg.ssi_cusum_h, _q(d["ssi_cusum"].fillna(0), 1 - t3), True, "CUSUM tren SSI")
        if "ref_ssi" in d:
            cur = cfg.ref_ssi_alert_threshold if cfg.ref_ssi_alert_threshold is not None else getattr(cfg, ssi_param)
            tighten("ref_ssi_alert_threshold", cur, _q(d["ref_ssi"], t3), False, "SSI so voi 4 tuan truoc")
        if "ref_local_drop_db" in d:
            cur = cfg.ref_local_min_drop_db if cfg.ref_local_min_drop_db is not None else cfg.local_min_drop_db
            score = (-d["ref_local_drop_db"]).where(d["ref_local_n_bins"] >= cfg.local_min_cluster_bins).fillna(0.0)
            tighten("ref_local_min_drop_db", cur, _q(score, 1 - t3), True, "Cum suy giam so voi 4 tuan truoc (dB)")

    # Nhom F: dung chung nguong cho so sanh hang ngay va so voi 4 tuan truoc
    def _radial_score(prefix):
        cols = [f"{prefix}radial_inner_db", f"{prefix}radial_outer_db", f"{prefix}radial_slope_db"]
        if not all(c in d for c in cols):
            return None
        return pd.concat([-d[cols[0]], -d[cols[1]], d[cols[2]].abs()], axis=1).max(axis=1).fillna(0.0)

    if cfg.radial_profile:
        props = [_q(_radial_score(""), 1 - target_rate)] if _radial_score("") is not None else []
        if cfg.drift_detection and _radial_score("ref_") is not None:
            props.append(_q(_radial_score("ref_"), 1 - t3))
        if props:
            tighten("radial_min_drop_db", cfg.radial_min_drop_db, float(np.nanmax(props)), True,
                    "Ho so theo khoang cach: RSRP vung gan/xa doi (dB)")

    def _shift_score(prefix):
        if f"{prefix}shift_mass_lost" not in d:
            return None
        ok = d[f"{prefix}shift_rsrp_delta_db"] > -cfg.shift_max_rsrp_drop_db
        return d[f"{prefix}shift_mass_lost"].where(ok).fillna(0.0)

    if cfg.sample_shift and _shift_score("") is not None:
        props = [_q(_shift_score(""), 1 - target_rate)]
        if cfg.drift_detection and _shift_score("ref_") is not None:
            props.append(_q(_shift_score("ref_"), 1 - t3))
        tighten("shift_min_mass", cfg.shift_min_mass, float(np.nanmax(props)), True,
                "Dich chuyen mau: ty trong mau baseline cua cum mat mau")

    # Nhom H4: phieu xu huong - tong thay doi cua cum trong cua so
    if cfg.trend_detection and "trend_total_db" in d:
        score = (-d["trend_total_db"]).where(d["trend_n_bins"] >= cfg.local_min_cluster_bins).fillna(0.0)
        tighten("trend_min_total_db", cfg.trend_min_total_db, _q(score, 1 - target_rate), True,
                "Xu huong: tong thay doi cua cum trong cua so (dB)")

    report = pd.DataFrame(rows)
    report["ty_le_muc_tieu"] = target_rate
    report["so_cell_ngay_dung_hieu_chuan"] = len(d)
    return replace(cfg, **new), report
