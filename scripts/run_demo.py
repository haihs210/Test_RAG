#!/usr/bin/env python3
"""Script demo: chay TRON VEN pipeline CF-SCD tren DU LIEU TONG HOP
(synthetic), ghi ra file CSV danh sach canh bao + mot dashboard HTML.

Vi du:
    python scripts/run_demo.py --n-cells 200 --n-days 35 \\
        --samples-per-cell-day 1500 --out out/

De chay voi quy mo "du lieu mau lon" (hang trieu dong UE Report):
    python scripts/run_demo.py --n-cells 500 --n-days 30 \\
        --samples-per-cell-day 3000 --out out/
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import pandas as pd

# Chen thu muc GOC cua repo vao dau sys.path, de script nay chay duoc
# TRUC TIEP (vi du `python scripts/run_demo.py`) ma khong can cai dat
# package `coverage_intelligence` truoc, du chay tu BAT KY thu muc lam viec nao.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coverage_intelligence import CFSCDConfig, CoverageIntelligencePipeline  # noqa: E402
from coverage_intelligence.dashboard import CAUSE_LABELS, build_dashboard  # noqa: E402
from coverage_intelligence.evaluation import KINDS, score  # noqa: E402
from coverage_intelligence.synthetic import generate_demo_dataset  # noqa: E402


# Ket qua danh gia 4 seed (scripts/eval_detection_variants.py), xem CLAUDE.md
EVAL_NOTE = ("Đây là một bộ dữ liệu (1 seed). Đánh giá 4 seed, 56 ngày, có trạm mới chiếm vùng, anten xoay dần, "
             "vật cản lớn dần và hiệu ứng cuối tuần, cấu hình gốc → cải tiến C+D+E+F: che chắn 31% → 97%, tilt/công suất "
             "24% → 97%, lệch azimuth 22% → 96%, overshoot 100% → 100%, trạm mới chiếm vùng 6% → 96%, anten xoay dần "
             "48% → 81% (97% từ khi xoay ≥ 15°), vật cản lớn dần 0% → 57% (85% từ khi suy hao ≥ 6 dB), báo động giả "
             "0,1% → 0,0%. Nhóm G (RCA), F → F+G: mất sóng 70% → 100%, che chắn 90% → 98%, anten xoay dần "
             "73% → 78% (87% trên cảnh báo có kết luận, 10% “Chưa xác định”), vật cản lớn dần 84% → 88%. Nhóm H, G → H: phát hiện mất sóng/che chắn/tilt/lệch azimuth 96–97% → 100%, "
             "vật cản lớn dần 61% → 73% (99% từ 6 dB), anten xoay dần 82% → 86% (100% từ 15°); RCA lệch azimuth "
             "89% → 98%, anten xoay dần 78% → 98%, vật cản lớn dần 88% → 99%, “Chưa xác định” ≤ 0,5%. Với kịch bản thay đổi từ từ, những ngày đầu thay đổi còn nhỏ hơn dao động bình thường nên "
             "không thể và không nên báo.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-cells", type=int, default=200)
    parser.add_argument("--n-days", type=int, default=35)
    parser.add_argument("--samples-per-cell-day", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="out")
    parser.add_argument("--improved", action="store_true",
                        help="Dung cau hinh phat hien cai tien (V5: SSI bo xu huong + cum cuc bo, bo phieu 2/4)")
    parser.add_argument("--realistic", action="store_true",
                        help="Them kich ban tram moi chiem vung, anten xoay dan, vat can lon dan va hieu ung cuoi tuan "
                             "(nen chay >= 49 ngay de co tham chieu 4 tuan)")
    parser.add_argument("--compare", action="store_true",
                        help="Chay them cau hinh goc tren cung du lieu va dua bang so sanh vao dashboard")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ===== Buoc 1/3: Sinh du lieu tong hop =====
    print(f"[1/3] Generating synthetic UE Report / RF config / Alarm data "
          f"({args.n_cells} cells x {args.n_days} days x ~{args.samples_per_cell_day} samples/cell/day)...")
    t0 = time.time()
    cells, scenarios, ue_reports, alarms = generate_demo_dataset(
        n_cells=args.n_cells,
        n_days=args.n_days,
        base_samples_per_cell_day=args.samples_per_cell_day,
        seed=args.seed,
        extra_kinds=("NEIGHBOR_CHANGE", "AZIMUTH_CREEP", "SHADOW_GROWTH") if args.realistic else (),
        weekend_effect={"distance_scale": 1.15, "extra_loss_db": 2.0} if args.realistic else None,
    )
    print(f"      -> {len(ue_reports):,} UE Report rows, {len(cells)} cells, {len(alarms)} alarms "
          f"({time.time() - t0:.1f}s)")

    # Ghi ra file cau hinh cell day du, va MOT PHAN NHO (5000 dong dau)
    # cua UE Report lam ban xem truoc - KHONG ghi toan bo UE Report ra
    # CSV, vi voi quy mo lon (hang trieu dong) file se qua nang ne.
    cells.to_csv(os.path.join(args.out, "cells.csv"), index=False)
    ue_reports.head(5000).to_csv(os.path.join(args.out, "ue_reports_preview.csv"), index=False)

    # ===== Buoc 2/3: Chay toan bo pipeline CF-SCD (6 buoc dau) =====
    print("[2/3] Running the CF-SCD pipeline (feature extraction -> baseline -> "
          "detection -> RCA -> Coverage Health Score)...")
    t0 = time.time()
    # Nhom C (V5) + nhom D: baseline theo loai ngay, xac nhan 2 trong 3 ngay.
    # (CHS "time_share" khong dung cho mo phong: muc RSRP tuyet doi khong thuc te.)
    improved = dict(ssi_mode="detrended", local_change=True, shape_votes="separate",
                    baseline_day_type="weekday_weekend", persistence_days=2,
                    drift_detection=True, local_pool_days=3,
                    radial_profile=True, sample_shift=True, peer_persistence_bypass_radius=0.5,
                    incident_freeze_days=30, rca_reference_fallback_conf=0.5, rca_min_confidence=0.3,
                    ts_robust=True, strong_votes_bypass=2, combined_votes_required=2,
                    sustained_votes_days=4, trend_detection=True)
    pipeline = CoverageIntelligencePipeline(CFSCDConfig(**improved) if args.improved else CFSCDConfig())
    result = pipeline.run(ue_reports, cells, alarms)
    compare_html = ""
    if args.compare:
        base = CoverageIntelligencePipeline(CFSCDConfig()).run(ue_reports, cells, alarms)
        s_new, s_old = score(result, cells, scenarios, args.n_days), score(base, cells, scenarios, args.n_days)
        rows = []
        labels = {**CAUSE_LABELS, "AZIMUTH_CREEP": "Anten xoay dần (2°/ngày)", "SHADOW_GROWTH": "Vật cản lớn dần (0,4 dB/ngày)"}

        def pc(v):
            return "–" if pd.isna(v) else f"{v:.0%}"

        sig_lab = {"AZIMUTH_CREEP": "– tính từ khi xoay ≥ 15°", "SHADOW_GROWTH": "– tính từ khi suy hao ≥ 6 dB"}
        for k in KINDS:
            if f"det_days_{k}" in s_new:
                rows.append(f"<tr><td>{labels.get(k, k)}</td>"
                            f"<td>{pc(s_old[f'det_days_{k}'])}</td><td><b>{pc(s_new[f'det_days_{k}'])}</b></td>"
                            f"<td>{pc(s_old[f'rca_{k}'])}</td><td><b>{pc(s_new[f'rca_{k}'])}</b></td>"
                            f"<td>{pc(s_new.get(f'rca_und_{k}'))}</td></tr>")
            if f"det_days_sig_{k}" in s_new:
                rows.append(f"<tr><td style='padding-left:24px;color:#616161'>{sig_lab[k]}</td>"
                            f"<td>{pc(s_old[f'det_days_sig_{k}'])}</td><td><b>{pc(s_new[f'det_days_sig_{k}'])}</b></td>"
                            "<td></td><td></td><td></td></tr>")
        rows.append(f"<tr><td>Báo động giả (cell-ngày bình thường)</td><td>{s_old['fpr']:.2%}</td>"
                    f"<td><b>{s_new['fpr']:.2%}</b></td><td></td><td></td><td></td></tr>")
        rows.append(f"<tr><td>Báo động giả – riêng thứ 7, CN</td><td>{s_old['fpr_weekend']:.2%}</td>"
                    f"<td><b>{s_new['fpr_weekend']:.2%}</b></td><td></td><td></td><td></td></tr>")
        compare_html = ("<section><h2>So sánh trước và sau cải tiến (cùng bộ dữ liệu, nhãn kịch bản thật)</h2>"
                        '<table class="alerts-table"><thead><tr><th>Kịch bản</th><th>Phát hiện – trước</th>'
                        "<th>Phát hiện – sau</th><th>RCA đúng – trước</th><th>RCA đúng – sau</th>"
                        "<th>Chưa xác định – sau</th></tr></thead><tbody>"
                        + "".join(rows) + "</tbody></table>"
                        '<p style="font-size:12.5px;color:#616161">Phát hiện = tỷ lệ ngày sự cố có cảnh báo. '
                        "RCA đúng = tỷ lệ cảnh báo trong thời gian sự cố có nguyên nhân hàng đầu đúng kịch bản. "
                        "Cảnh báo “Chưa xác định” (điểm nguyên nhân hàng đầu < 0,3) tính là không đúng. "
                        "“Trước” là cấu hình gốc; RCA đã sửa lỗi xếp hạng ở cả hai cột. "
                        + EVAL_NOTE + "</p></section>")
    print(f"      -> {len(result.alerts)} alerts on {result.fingerprints.scalar.index.get_level_values('cell_id').nunique()} cells "
          f"({time.time() - t0:.1f}s)")

    alerts_path = os.path.join(args.out, "alerts.csv")
    result.alerts.to_csv(alerts_path, index=False)
    print(f"      -> alerts written to {alerts_path}")

    # ===== Buoc 3/3: Xuat dashboard HTML =====
    print("[3/3] Building HTML dashboard...")
    dash_path = os.path.join(args.out, "dashboard.html")
    sub = ("CF-SCD – dữ liệu mô phỏng – chương trình đã cải tiến (nhóm C: SSI bỏ xu hướng, cụm suy giảm cục bộ, "
           "bỏ phiếu 2/4; nhóm D: baseline theo loại ngày, xác nhận 2/3 ngày, RCA mới; nhóm E: phát hiện thay đổi từ từ; "
           "nhóm F: hồ sơ theo khoảng cách, dịch chuyển mẫu, trạm mới báo ngay; "
           "nhóm G: đóng băng baseline khi sự cố kéo dài, RCA so tham chiếu 4 tuần, “Chưa xác định”)"
           if args.improved else "CF-SCD – dữ liệu mô phỏng (demo)")
    if args.realistic:
        sub += " – có trạm mới chiếm vùng, anten xoay dần, vật cản lớn dần và hiệu ứng cuối tuần"
    build_dashboard(result, pipeline.cfg, dash_path, subtitle=sub, extra_sections_html=compare_html)
    from coverage_intelligence.feedback import write_feedback_template
    write_feedback_template(result.alerts, os.path.join(args.out, "phan_hoi_canh_bao.xlsx"))
    print(f"      -> dashboard written to {dash_path}")

    # In nhanh 10 canh bao NGHIEM TRONG NHAT (CHS thap nhat) ra man hinh
    # console, de nguoi dung thay ket qua ngay ma khong can mo file dashboard.
    if not result.alerts.empty:
        print("\nTop 10 most critical alerts:")
        cols = [c for c in ["date", "cell_id", "province", "band", "chs", "chs_class", "top_cause", "recommendation"] if c in result.alerts.columns]
        print(result.alerts.sort_values("chs")[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
