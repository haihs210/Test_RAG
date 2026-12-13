"""So sanh cac bien the phat hien (nhom C) tren du lieu mo phong.

Moi bien the chay toan bo pipeline 7 buoc tren cung bo du lieu mo phong (5
kich ban: OUTAGE, SHADOWING, TILT_POWER_DRIFT, AZIMUTH_DRIFT, OVERSHOOT) va
do:
  * det_days_<KIND>  - ty le ngay su co (tu ngay bat dau) co canh bao
  * det_cells_<KIND> - ty le cell su co co >= 3 canh bao
  * rca_<KIND>       - ty le canh bao trong thoi gian su co co top_cause dung
  * fpr              - canh bao tren cell binh thuong sau 15 ngay khoi dong / so cell-ngay
  * shadow_loc       - ty le canh bao SHADOWING co cum cuc bo ma huong che
                       chan nam trong khoang huong cua cum

Cach dung:
    python scripts/eval_detection_variants.py --seeds 3 4 5 --out out/detection_variants.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coverage_intelligence import CFSCDConfig, CoverageIntelligencePipeline  # noqa: E402
from coverage_intelligence.synthetic import generate_demo_dataset  # noqa: E402

VARIANTS = {
    "V0_hien_tai": {},
    "V1_ssi_bo_xu_huong": {"ssi_mode": "detrended"},
    "V2_cum_cuc_bo": {"local_change": True},
    "V3_bo_xu_huong_va_cum": {"ssi_mode": "detrended", "local_change": True},
    "V4_V3_va_outage_di_thang": {"ssi_mode": "detrended", "local_change": True, "outage_bypass_sample_drop": 0.8},
    "V5_V3_bo_phieu_2_tren_4": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate"},
    "V6_V2_bo_phieu_2_tren_4": {"local_change": True, "shape_votes": "separate"},
}
KINDS = ["OUTAGE", "SHADOWING", "TILT_POWER_DRIFT", "AZIMUTH_DRIFT", "OVERSHOOT"]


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
        for s in specs:
            d = det[(det.cell_id == s.cell_id) & (det.day >= s.start_day)]
            days_tot += len(d)
            days_hit += int(d["is_anomaly"].sum())
            a = alerts[(alerts.cell_id == s.cell_id) & (alerts.day >= s.start_day)] if not alerts.empty else alerts
            cells_hit += int(len(a) >= 3)
            if len(a) and "top_cause" in a:
                rca_ok += int((a["top_cause"] == kind).sum())
                rca_n += len(a)
        row[f"det_days_{kind}"] = days_hit / days_tot if days_tot else np.nan
        row[f"det_cells_{kind}"] = cells_hit / len(specs)
        row[f"rca_{kind}"] = rca_ok / rca_n if rca_n else np.nan
    normal = det[~det.cell_id.isin(scen) & (det.day >= warmup)]
    row["fpr"] = float(normal["is_anomaly"].mean()) if len(normal) else np.nan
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5])
    p.add_argument("--n-cells", type=int, default=80)
    p.add_argument("--n-days", type=int, default=35)
    p.add_argument("--samples", type=int, default=1500)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--out", default="out/detection_variants.csv")
    args = p.parse_args()
    rows = []
    for seed in args.seeds:
        cells, scenarios, ue, alarms = generate_demo_dataset(
            n_cells=args.n_cells, n_days=args.n_days, base_samples_per_cell_day=args.samples, seed=seed)
        for name in args.variants:
            cfg = CFSCDConfig(**VARIANTS[name])
            res = CoverageIntelligencePipeline(cfg).run(ue, cells, alarms)
            r = score(res, cells, scenarios, args.n_days)
            r.update(variant=name, seed=seed)
            rows.append(r)
            print(f"seed {seed} {name}: fpr={r['fpr']:.4f} "
                  + " ".join(f"{k}={r.get('det_days_' + k, np.nan):.2f}" for k in KINDS), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = df.drop(columns="seed").groupby("variant", sort=False).mean()
    pd.set_option("display.width", 250)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
