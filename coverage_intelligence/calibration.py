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
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(np.quantile(s, q)) if len(s) else np.nan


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
        if np.isnan(proposed):
            value = current
        else:
            value = max(current, proposed) if higher_is_stricter else min(current, proposed)
        new[param] = value
        rows.append({"tham_so": param, "gia_tri_cu": current, "de_xuat_theo_du_lieu": proposed,
                     "gia_tri_moi": value, "ghi_chu": note})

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

    report = pd.DataFrame(rows)
    report["ty_le_muc_tieu"] = target_rate
    report["so_cell_ngay_dung_hieu_chuan"] = len(d)
    return replace(cfg, **new), report
