"""Dashboard cho ket qua du lieu that dang anh chup (mot ky log, chua co lich su).

Cach dung:
    python scripts/run_real_data_demo.py log.txt.gz --cell-config cell.xlsx --out out_real/
    python scripts/azimuth_audit.py log.txt.gz --cell-config cell.xlsx --out out_real/azimuth_audit.xlsx
    python scripts/build_real_dashboard.py out_real/ --azimuth out_real/azimuth_audit.xlsx \\
        --subtitle "Log Mentor 21/02/2026 11:59-13:00, TP.HCM"
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coverage_intelligence.snapshot_dashboard import build_snapshot_dashboard  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", help="Thu muc ket qua cua run_real_data_demo.py (co --cell-config)")
    p.add_argument("--azimuth", default=None, help="File Excel cua azimuth_audit.py")
    p.add_argument("--out", default=None, help="Mac dinh <results_dir>/dashboard_du_lieu_that.html")
    p.add_argument("--subtitle", default="CF-SCD – log Mentor (ảnh chụp)")
    p.add_argument("--min-calls", type=int, default=30)
    args = p.parse_args()
    out = args.out or os.path.join(args.results_dir, "dashboard_du_lieu_that.html")
    d = build_snapshot_dashboard(args.results_dir, out, args.azimuth, subtitle=args.subtitle, min_calls=args.min_calls)
    d.drop(columns=["van_de"]).assign(van_de=d["van_de"].map("; ".join)).to_csv(
        os.path.join(os.path.dirname(out), "diem_chat_luong_cell.csv"), index=False, encoding="utf-8-sig")
    print(d["hang"].value_counts().to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
