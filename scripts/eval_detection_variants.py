"""So sanh cac bien the phat hien (nhom C) tren du lieu mo phong.

Moi bien the chay toan bo pipeline 7 buoc tren cung bo du lieu mo phong (5
kich ban: OUTAGE, SHADOWING, TILT_POWER_DRIFT, AZIMUTH_DRIFT, OVERSHOOT) va
do:
  * det_days_<KIND>  - ty le ngay su co (tu ngay bat dau) co canh bao
  * det_cells_<KIND> - ty le cell su co co >= 3 canh bao
  * rca_<KIND>       - ty le canh bao trong thoi gian su co co top_cause dung
  * det_days_sig_<KIND>, first_day_sig_<KIND> - kich ban tu tu: tinh tu khi
                       thay doi du lon (vat can >= 6 dB, anten xoay >= 15 do)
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
from coverage_intelligence.evaluation import KINDS, score  # noqa: E402
from coverage_intelligence.synthetic import generate_demo_dataset  # noqa: E402

VARIANTS = {
    "V0_hien_tai": {},
    "V1_ssi_bo_xu_huong": {"ssi_mode": "detrended"},
    "V2_cum_cuc_bo": {"local_change": True},
    "V3_bo_xu_huong_va_cum": {"ssi_mode": "detrended", "local_change": True},
    "V4_V3_va_outage_di_thang": {"ssi_mode": "detrended", "local_change": True, "outage_bypass_sample_drop": 0.8},
    "V5_V3_bo_phieu_2_tren_4": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate"},
    "V6_V2_bo_phieu_2_tren_4": {"local_change": True, "shape_votes": "separate"},
    "V7_V5_khong_phieu_hinh_dang_khi_peer": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                                             "peer_shape_votes": False},
    # Nhom D
    "V8_V5_xac_nhan_2_ngay": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                              "persistence_days": 2},
    "V9_V5_baseline_loai_ngay": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                                 "baseline_day_type": "weekday_weekend"},
    "V10_V8_va_V9": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                     "persistence_days": 2, "baseline_day_type": "weekday_weekend"},
    # Nhom E (tren nen V10)
    "V11_V10_gop_3_ngay": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                           "persistence_days": 2, "baseline_day_type": "weekday_weekend", "local_pool_days": 3},
    "V12_V10_troi_dan": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                         "persistence_days": 2, "baseline_day_type": "weekday_weekend", "drift_detection": True},
    "V13_V10_nhom_E": {"ssi_mode": "detrended", "local_change": True, "shape_votes": "separate",
                       "persistence_days": 2, "baseline_day_type": "weekday_weekend", "drift_detection": True,
                       "local_pool_days": 3},
    # Nhom F (tren nen V13)
    "V14_V13_ho_so_khoang_cach": {**dict(ssi_mode="detrended", local_change=True, shape_votes="separate",
                                         persistence_days=2, baseline_day_type="weekday_weekend",
                                         drift_detection=True, local_pool_days=3), "radial_profile": True},
    "V15_V13_dich_chuyen_mau": {**dict(ssi_mode="detrended", local_change=True, shape_votes="separate",
                                       persistence_days=2, baseline_day_type="weekday_weekend",
                                       drift_detection=True, local_pool_days=3), "sample_shift": True},
    "V16_V13_nhom_F": {**dict(ssi_mode="detrended", local_change=True, shape_votes="separate",
                              persistence_days=2, baseline_day_type="weekday_weekend",
                              drift_detection=True, local_pool_days=3),
                       "radial_profile": True, "sample_shift": True, "peer_persistence_bypass_radius": 0.5},
}
_F = VARIANTS["V16_V13_nhom_F"]
VARIANTS.update({
    "V17_F_G1_dong_bang": {**_F, "incident_freeze_days": 30},
    "V18_F_G1G2": {**_F, "incident_freeze_days": 30, "rca_reference_fallback_conf": 0.5},
    "V19_F_nhom_G": {**_F, "incident_freeze_days": 30, "rca_reference_fallback_conf": 0.5, "rca_min_confidence": 0.3},
})
VARIANTS["V20_G_nhom_H"] = {**VARIANTS["V19_F_nhom_G"], "ts_robust": True, "strong_votes_bypass": 2,
                            "combined_votes_required": 2, "sustained_votes_days": 4, "trend_detection": True}
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5])
    p.add_argument("--n-cells", type=int, default=80)
    p.add_argument("--n-days", type=int, default=35)
    p.add_argument("--samples", type=int, default=1500)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--out", default="out/detection_variants.csv")
    p.add_argument("--extra-kinds", nargs="*", default=[], help="Kich ban them, vd NEIGHBOR_CHANGE")
    p.add_argument("--weekend-effect", action="store_true",
                   help="T7/CN UE xa tram hon 15%% va them 2 dB suy hao tren moi cell (khong phai su co)")
    args = p.parse_args()
    rows = []
    for seed in args.seeds:
        cells, scenarios, ue, alarms = generate_demo_dataset(
            n_cells=args.n_cells, n_days=args.n_days, base_samples_per_cell_day=args.samples, seed=seed,
            extra_kinds=tuple(args.extra_kinds),
            weekend_effect={"distance_scale": 1.15, "extra_loss_db": 2.0} if args.weekend_effect else None)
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
