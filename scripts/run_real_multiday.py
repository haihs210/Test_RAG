"""Chay day du CF-SCD (Buoc 1-6) tren NHIEU file log Mentor that.

Moi file log chi doc MOT lan va duoc tom thanh thong ke cong don
(``aggregate.partial_fingerprint``) luu trong ``--cache-dir``; lan chay sau
(them file moi) chi doc file moi. Cac file cung ngay duoc cong lai roi tinh
Fingerprint theo ngay, sau do chay Baseline -> Phat hien -> RCA -> CHS.

Cach dung:
    python scripts/run_real_multiday.py "D:/CIP/log mentor/*.txt.gz" \\
        --cell-config "D:/CIP/Cell data/cell 4G.xlsx" --out out_real_multiday/

    # them alarm (CSV: cell_id, alarm_type, raised_at, cleared_at):
    python scripts/run_real_multiday.py logs/*.gz --cell-config cell.xlsx --alarms alarms.csv

    # nhom D: chi lay khung gio 17-21h moi ngay, ngay le, lich su thay doi
    # cau hinh ENM (CSV: cell_id, changed_at, parameter[, old_value, new_value]),
    # file phan hoi cua ky su tu lan chay truoc:
    python scripts/run_real_multiday.py logs/*.gz --cell-config cell.xlsx --hours 17-21 \
        --special-dates 2026-04-30 2026-05-01 --cm-changes cm.csv --feedback phan_hoi_canh_bao.xlsx

Ket qua trong --out:
    alerts.csv / alerts.xlsx   - canh bao (sap xep CHS tang dan) kem vi tri cum suy giam
    detection_all.csv          - co phat hien cua moi (cell, ngay)
    chs.csv                    - Coverage Health Score moi (cell, ngay)
    fingerprint_daily_scalar.csv
    dashboard.html
    phan_hoi_canh_bao.xlsx     - file phan hoi cho ky su (dien roi truyen vao --feedback lan sau)
    thong_ke_phan_hoi.csv      - ty le bao dong gia / RCA dung theo nguyen nhan (neu co --feedback)
    run_summary.txt
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coverage_intelligence.aggregate import (  # noqa: E402
    PartialFingerprint,
    finalize,
    merge,
    partial_fingerprint,
    partial_kpi,
    partial_radio,
    select_cells,
    to_float32,
)
from coverage_intelligence.calibration import calibrate_thresholds  # noqa: E402
from coverage_intelligence.config import real_data_config  # noqa: E402
from coverage_intelligence.dashboard import build_dashboard  # noqa: E402
from coverage_intelligence.feedback import (  # noqa: E402
    feedback_effects,
    feedback_summary,
    read_feedback,
    write_feedback_template,
)
from coverage_intelligence.loader_cell_config import attach_geometry, load_cell_config_xlsx  # noqa: E402
from coverage_intelligence.mentor_log import (  # noqa: E402
    CleaningRules,
    HotspotRules,
    clean_measurements,
    limit_hotspots,
    read_mentor_log,
)
from coverage_intelligence.pipeline import CoverageIntelligencePipeline  # noqa: E402
from coverage_intelligence.real_fingerprints import select_layer  # noqa: E402


def build_cells_table(cell_config: pd.DataFrame) -> pd.DataFrame:
    """Bang ``cells`` cho pipeline tu file cell: toa do tram, azimuth, bang
    tan; nhom peer = bang tan (dung cho cell moi chua co lich su)."""
    c = cell_config.dropna(subset=["site_x_m", "site_y_m"]).copy()
    out = pd.DataFrame({
        "cell_id": c["cell_id"].astype(str),
        "site_id": c["site_id"].astype(str),
        "x_m": c["site_x_m"].astype(float),
        "y_m": c["site_y_m"].astype(float),
        "azimuth_deg": c["azimuth_deg"],
        "band": c["band"].fillna("NA").astype(str),
        "tech": "LTE",
        "vendor": "NA",
        "province": c["cell_id"].astype(str).str.rsplit("-", n=1).str[-1],
        "antenna_height_m": c["antenna_height_m"],
    })
    out["peer_group"] = out["band"] + "_" + out["tech"]
    return out.drop_duplicates("cell_id").reset_index(drop=True)


def _cache_key(path: str, settings: dict) -> str:
    st = os.stat(path)
    raw = json.dumps({"name": os.path.basename(path), "size": st.st_size, "mtime": int(st.st_mtime), **settings},
                     sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def process_file(path, cell_config, cfg, args, log):
    """Doc + lam sach + gioi han diem hut + hinh hoc + partial cho MOT file."""
    t0 = time.time()
    m, kpi = read_mentor_log(path, with_kpi=True)
    if args.hours:
        # D3: chi giu khung gio co dinh moi ngay (so sanh cung dieu kien su dung)
        h0, h1 = args.hours
        m = m[(m["timestamp"].dt.hour >= h0) & (m["timestamp"].dt.hour < h1)]
        kpi = kpi[(kpi["timestamp"].dt.hour >= h0) & (kpi["timestamp"].dt.hour < h1)] if kpi is not None else None
    if args.simulate_days_minutes:
        # CHI DE KIEM THU: coi moi khoang N phut la mot "ngay" khac nhau.
        t_min = m["timestamp"].min()
        for t in [m] + ([kpi] if kpi is not None else []):
            k = ((t["timestamp"] - t_min).dt.total_seconds() // (60 * args.simulate_days_minutes)).astype(int)
            t["date"] = t["date"] + pd.to_timedelta(k, unit="D")
    if m.empty:
        log(f"      {os.path.basename(path)}: khong con phep do nao (khung gio {args.hours})")
        return None
    hours = max((m["timestamp"].max() - m["timestamp"].min()).total_seconds() / 3600.0, 1.0)
    m, rep = clean_measurements(m, CleaningRules())
    min_calls = int(math.ceil(args.hotspot_min_calls_per_hour * hours))
    m, _, hs = limit_hotspots(m, HotspotRules(min_calls=min_calls, max_calls_per_point_cell=args.hotspot_max_calls))
    ue = attach_geometry(select_layer(m, args.layer), cell_config)
    p = partial_fingerprint(ue, cfg)
    if kpi is not None and len(kpi):
        p.kpi = partial_kpi(kpi, m)
    # Lop radio (phuc vu + ung vien): chi so tong, dung cho RCA (D2)
    p.radio = partial_radio(select_layer(m, "radio"), cfg)
    log(f"      {os.path.basename(path)}: {len(m):,} phep do sau lam sach, {hours:.1f} gio, "
        f"diem hut >= {min_calls} cuoc goi: {hs['so_diem_hut']}; lop {args.layer}: {len(ue):,} phep do, "
        f"{ue['cell_id'].nunique()} cell, {sorted(ue['date'].dt.strftime('%Y-%m-%d').unique())} ({time.time() - t0:.0f} s)")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="File log Mentor (.txt/.txt.gz), chap nhan mau glob")
    ap.add_argument("--cell-config", required=True)
    ap.add_argument("--out", default="out_real_multiday")
    ap.add_argument("--cache-dir", default=None, help="Mac dinh <out>/cache")
    ap.add_argument("--alarms", default=None, help="CSV alarm: cell_id, alarm_type, raised_at, cleared_at")
    ap.add_argument("--layer", choices=["serving", "serving_outdoor", "radio"], default="serving",
                    help="Lop Fingerprint dung de phat hien bien dong")
    ap.add_argument("--ring-step", type=float, default=50.0)
    ap.add_argument("--ring-fine-until", type=float, default=1500.0)
    ap.add_argument("--direction-step", type=float, default=30.0)
    ap.add_argument("--weight-cap", type=float, default=36.0, help="Tran trong so (giay), CO DINH giua cac file")
    ap.add_argument("--hotspot-min-calls-per-hour", type=float, default=50.0,
                    help="Nguong diem hut = gia tri nay x so gio cua file")
    ap.add_argument("--hotspot-max-calls", type=int, default=20)
    ap.add_argument("--baseline-window-days", type=int, default=14)
    ap.add_argument("--min-baseline-days", type=int, default=5)
    ap.add_argument("--min-calls", type=int, default=30, help="Khong danh gia (cell, ngay) it hon so cuoc goi nay")
    ap.add_argument("--no-auto-calibrate", action="store_true",
                    help="Tat tu hieu chuan nguong theo phan vi (mac dinh BAT, chi siet chat nguong)")
    ap.add_argument("--target-rate", type=float, default=0.02,
                    help="Ty le cell-ngay muc tieu moi bo phat hien duoc bat khi tu hieu chuan")
    ap.add_argument("--hours", type=lambda v: tuple(int(x) for x in v.split("-")), default=None,
                    help="Chi lay khung gio moi ngay, vd 17-21 (17h den truoc 21h)")
    ap.add_argument("--special-dates", nargs="*", default=[],
                    help="Ngay le/su kien (YYYY-MM-DD): khong dua vao baseline, khong canh bao")
    ap.add_argument("--cm-changes", default=None,
                    help="CSV lich su thay doi cau hinh: cell_id, changed_at, parameter[, old_value, new_value]")
    ap.add_argument("--feedback", nargs="*", default=[], help="File phan hoi da dien tu cac lan chay truoc")
    ap.add_argument("--no-day-type", action="store_true", help="Baseline khong tach ngay thuong/cuoi tuan")
    ap.add_argument("--batch-size", type=int, default=400,
                    help="So cell moi lo khi chay ca mang (~5 MB bo nho/cell voi 56 ngay); 0 = khong chia lo")
    ap.add_argument("--no-drift", action="store_true",
                    help="Tat phat hien thay doi hinh dang tu tu (so voi 4 tuan truoc, CUSUM tren SSI)")
    ap.add_argument("--persistence-days", type=int, default=2,
                    help="Canh bao khi bat thuong >= so ngay lien tiep nay (1 = canh bao ngay)")
    ap.add_argument("--simulate-days-minutes", type=float, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cache = args.cache_dir or os.path.join(args.out, "cache")
    os.makedirs(cache, exist_ok=True)
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    paths = sorted({p for pat in args.logs for p in (glob.glob(pat) or [pat])})
    cfg = real_data_config(
        fine_step_m=args.ring_step, fine_until_m=args.ring_fine_until, direction_step_deg=args.direction_step,
        weight_cap_s=args.weight_cap, baseline_window_days=args.baseline_window_days,
        min_baseline_days=args.min_baseline_days, min_calls_for_detection=args.min_calls,
        persistence_days=args.persistence_days,
        drift_detection=not args.no_drift,
        baseline_day_type="all" if args.no_day_type else "weekday_weekend",
        special_dates=frozenset(pd.Timestamp(d) for d in args.special_dates),
    )
    settings = {k: getattr(args, k) for k in ["layer", "ring_step", "ring_fine_until", "direction_step", "weight_cap",
                                               "hotspot_min_calls_per_hour", "hotspot_max_calls", "simulate_days_minutes",
                                               "hours"]}
    settings["version"] = 2  # 2: them KPI va lop radio vao partial

    log(f"[1/4] {len(paths)} file log; doc file cell {args.cell_config}")
    cell_config = load_cell_config_xlsx(args.cell_config)
    partials = []
    for path in paths:
        prefix = os.path.join(cache, _cache_key(path, settings))
        if os.path.exists(prefix + ".scalar.parquet"):
            partials.append(PartialFingerprint.load(prefix))
            log(f"      {os.path.basename(path)}: dung cache")
            continue
        p = process_file(path, cell_config, cfg, args, log)
        if p is None:
            continue
        p.save(prefix)
        partials.append(p)

    log("[2/4] Cong cac file theo ngay va tinh Fingerprint...")
    merged = merge(partials)
    del partials
    all_cells = merged.scalar["cell_id"].astype(str).unique()
    days = sorted(pd.to_datetime(merged.scalar["date"]).unique())
    log(f"      -> {len(days)} ngay ({days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}), {len(all_cells)} cell")
    batched = args.batch_size > 0 and len(all_cells) > args.batch_size
    if batched:
        # Ca mang (vd. ~26 nghin cell HCM x 30-60 ngay) khong vua bo nho neu
        # tinh mot lan: Fingerprint duoc tinh theo lo cell, khi can.
        def provider(ids):
            return to_float32(finalize(select_cells(merged, ids), cfg))
        fp = None
        log(f"      chay theo lo {args.batch_size} cell (vung dia ly lien tuc)")
    else:
        fp = to_float32(finalize(merged, cfg))
    if len(days) < args.min_baseline_days + 1:
        log(f"      CANH BAO: chi co {len(days)} ngay, can it nhat {args.min_baseline_days + 1} ngay de co "
            f"baseline rieng; cac cell se chi dung baseline nhom peer hoac khong duoc danh gia.")

    log("[3/4] Baseline -> Phat hien -> RCA -> CHS...")
    cells = build_cells_table(cell_config)
    cells = cells[cells["cell_id"].isin(all_cells)].reset_index(drop=True)
    alarms = None
    if args.alarms:
        alarms = pd.read_csv(args.alarms, parse_dates=["raised_at", "cleared_at"])
        if "alarm_id" not in alarms:
            alarms["alarm_id"] = np.arange(len(alarms))
        if "severity" not in alarms:
            alarms["severity"] = "NA"
    cm = None
    if args.cm_changes:
        cm = pd.read_csv(args.cm_changes)
        log(f"      lich su thay doi cau hinh: {len(cm)} dong")
    fb = read_feedback(args.feedback) if args.feedback else None
    eff = feedback_effects(fb)
    if fb is not None:
        log(f"      phan hoi: {len(fb)} dot da xac minh; {len(eff.confirmed_incident_dates)} cell co su co bi loai "
            f"khoi baseline; {len(eff.rebaseline_from)} cell lay chuan moi")
    run_kw = dict(confirmed_incident_dates=eff.confirmed_incident_dates, cm_changes=cm,
                  rebaseline_from=eff.rebaseline_from)
    def run(cfg_):
        pipe = CoverageIntelligencePipeline(cfg_)
        if batched:
            return pipe.run_batched(provider, cells, alarms, batch_size=args.batch_size, log=log, **run_kw)
        return pipe.run_from_fingerprints(fp, cells, alarms, **run_kw)

    res = run(cfg)
    if not args.no_auto_calibrate:
        cfg, calib = calibrate_thresholds(res.detection, cfg, args.target_rate)
        calib.to_csv(os.path.join(args.out, "calibration_report.csv"), index=False, encoding="utf-8-sig")
        before = int(res.detection["is_anomaly"].sum())
        res = run(cfg)
        log(f"      tu hieu chuan nguong (muc tieu {args.target_rate:.0%} cell-ngay moi bo phat hien): "
            f"canh bao {before} -> {int(res.detection['is_anomaly'].sum())}")
        for _, r in calib.iterrows():
            if r["gia_tri_moi"] != r["gia_tri_cu"]:
                log(f"         - {r['tham_so']}: {r['gia_tri_cu']:.3f} -> {r['gia_tri_moi']:.3f}"
                    + ("  (CHAM GIOI HAN - du lieu qua nhieu, can xem lai)" if r.get("cham_gioi_han") else ""))
    if "drift_alert" in res.detection:
        n_dr = int(res.detection["drift_alert"].sum())
        log(f"      kenh so voi 4 tuan truoc: {n_dr} canh bao "
            f"({n_dr / max(len(res.detection), 1):.2%} cell-ngay); can >= {cfg.reference_lag_days + cfg.min_baseline_days} "
            f"ngay du lieu moi hoat dong")

    log("[4/4] Xuat ket qua...")
    res.fingerprints.scalar.reset_index().to_csv(os.path.join(args.out, "fingerprint_daily_scalar.csv"), index=False)
    res.detection.reset_index().to_csv(os.path.join(args.out, "detection_all.csv"), index=False)
    res.chs.reset_index().to_csv(os.path.join(args.out, "chs.csv"), index=False)
    alerts = res.alerts
    alerts.to_csv(os.path.join(args.out, "alerts.csv"), index=False)
    if not alerts.empty:
        cols = [c for c in ["cell_id", "date", "chs", "chs_class", "top_cause", "second_cause", "recommendation",
                            "spatial_scope", "votes", "rule_flag", "ssi", "ssi_flag", "local_flag", "ts_flag",
                            "rsrp_drop_db", "radius_change_pct", "sample_drop_pct", "local_n_bins", "local_drop_db",
                            "local_ring_start_m", "local_ring_end_m", "local_dir_start_deg", "local_dir_end_deg",
                            "rsrp_mean", "sample_count", "dist_p90", "baseline_source", "band", "site_id",
                            "chs_quality", "chs_change", "anomaly_run_days", "cm_changes", "new_neighbor_cells",
                            "radio_sample_ratio", "alert_kind", "ssi_cusum", "ref_ssi"]
                if c in alerts.columns]
        alerts[cols].to_excel(os.path.join(args.out, "alerts.xlsx"), index=False)
    write_feedback_template(alerts, os.path.join(args.out, "phan_hoi_canh_bao.xlsx"), previous=fb)
    if fb is not None and len(fb):
        feedback_summary(fb).to_csv(os.path.join(args.out, "thong_ke_phan_hoi.csv"), index=False, encoding="utf-8-sig")
    try:
        build_dashboard(res, cfg, os.path.join(args.out, "dashboard.html"))
    except Exception as exc:  # dashboard la phu tro - khong de no lam hong ca lan chay
        log(f"      (khong dung duoc dashboard: {exc})")
    ev = res.detection[~res.detection["insufficient_data"]]
    per_day = ev.groupby(level="date")["is_anomaly"].agg(["sum", "size"])
    log(f"      -> {len(alerts)} canh bao; theo ngay: "
        + ", ".join(f"{d:%m-%d}: {int(r['sum'])}/{int(r['size'])}" for d, r in per_day.iterrows()))
    with open(os.path.join(args.out, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
