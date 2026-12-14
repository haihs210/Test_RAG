"""Danh gia ket qua pipeline tren du lieu mo phong (co nhan kich ban that)."""

from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ["OUTAGE", "SHADOWING", "TILT_POWER_DRIFT", "AZIMUTH_DRIFT", "OVERSHOOT", "NEIGHBOR_CHANGE",
         "AZIMUTH_CREEP", "SHADOW_GROWTH"]
# RCA "dung" cho kich ban troi dan = nguyen nhan cung ban chat
RCA_OK = {"AZIMUTH_CREEP": {"AZIMUTH_DRIFT"}, "SHADOW_GROWTH": {"SHADOWING"}}


def _in_arc(bearing, start, end):
    width = (end - start) % 360 or 360
    return ((bearing - start) % 360) <= width


def score(result, cells, scenarios, n_days, warmup=15):
    det = result.detection.reset_index()
    min_date = det["date"].min()
    det["day"] = (det["date"] - min_date).dt.days
    alerts = result.alerts.copy()
    alerts["day"] = (alerts["date"] - min_date).dt.days if not alerts.empty else []
    scen = {s.cell_id: s for s in scenarios}
    row = {}
    for kind in KINDS:
        specs = [s for s in scenarios if s.kind == kind]
        if not specs:
            continue
        days_hit, days_tot, cells_hit, rca_ok, rca_n = 0, 0, 0, 0, 0
        first = []
        for s in specs:
            d = det[(det.cell_id == s.cell_id) & (det.day >= s.start_day)]
            days_tot += len(d)
            days_hit += int(d["is_anomaly"].sum())
            a = alerts[(alerts.cell_id == s.cell_id) & (alerts.day >= s.start_day)] if not alerts.empty else alerts
            cells_hit += int(len(a) >= 3)
            first.append(float(a["day"].min() - s.start_day) if len(a) else np.nan)
            if len(a) and "top_cause" in a:
                rca_ok += int(a["top_cause"].isin(RCA_OK.get(kind, {kind})).sum())
                rca_n += len(a)
        row[f"det_days_{kind}"] = days_hit / days_tot if days_tot else np.nan
        row[f"det_cells_{kind}"] = cells_hit / len(specs)
        row[f"rca_{kind}"] = rca_ok / rca_n if rca_n else np.nan
        if kind in RCA_OK:
            # so ngay tu khi bat dau troi den canh bao dau tien (trung vi; NaN = khong bat duoc)
            row[f"first_day_{kind}"] = float(np.nanmedian(first)) if np.isfinite(first).any() else np.nan
    normal = det[~det.cell_id.isin(scen) & (det.day >= warmup)]
    row["fpr"] = float(normal["is_anomaly"].mean()) if len(normal) else np.nan
    we = normal["date"].dt.dayofweek >= 5
    row["fpr_weekend"] = float(normal.loc[we, "is_anomaly"].mean()) if we.any() else np.nan
    # Dinh vi che chan
    if "local_flag" in alerts.columns and not alerts.empty:
        hits, n = 0, 0
        for s in [s for s in scenarios if s.kind == "SHADOWING"]:
            a = alerts[(alerts.cell_id == s.cell_id) & (alerts.day >= s.start_day) & alerts["local_n_bins"].notna()]
            for _, r in a.iterrows():
                n += 1
                hits += int(_in_arc(s.params["center_bearing"], r["local_dir_start_deg"], r["local_dir_end_deg"]))
        row["shadow_loc"] = hits / n if n else np.nan
    return row
