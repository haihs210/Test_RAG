"""Xuat danh sach cell nghi lech azimuth tu log Mentor + file cell (Excel).

Cach dung:
    python scripts/azimuth_audit.py path/to/log.txt.gz --cell-config "cell 4G.xlsx" \\
        --out out_real/azimuth_audit.xlsx
    # dung lai bang phep do da lam sach (parquet, chua gioi han diem hut):
    python scripts/azimuth_audit.py --measurements clean.parquet --cell-config "cell 4G.xlsx"

Quy trinh: doc log theo khoi (A1) -> lam sach (A3) -> GAN CO diem hut (A4,
policy="flag", diem hut bi loai khoi danh gia) -> tinh khoang cach/phuong vi
tu toa do tram -> uoc luong huong phuc vu moi cell macro -> so voi azimuth
khai bao (``coverage_intelligence.azimuth_audit``).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from coverage_intelligence.azimuth_audit import AzimuthAuditConfig, audit_azimuth, estimate_serving_direction  # noqa: E402
from coverage_intelligence.loader_cell_config import attach_geometry, load_cell_config_xlsx  # noqa: E402
from coverage_intelligence.mentor_log import (  # noqa: E402
    CleaningRules,
    HotspotRules,
    clean_measurements,
    limit_hotspots,
    load_measurements,
    read_mentor_power_log,
)

FONT = "Arial"
_COLUMNS = [
    ("cell_id", "Cell", 22),
    ("band", "Băng tần", 9),
    ("azimuth_deg", "Azimuth khai báo (°)", 12),
    ("est_azimuth_deg", "Hướng phục vụ ước lượng (°)", 14),
    ("deviation_deg", "Độ lệch (°)", 10),
    ("n_calls", "Số cuộc gọi", 10),
    ("concentration_R", "Độ tập trung R", 10),
    ("median_distance_m", "Khoảng cách trung vị (m)", 12),
    ("total_tilt_deg", "Tilt tổng (°)", 9),
    ("antenna_height_m", "Cao anten (m)", 9),
    ("ket_luan", "Kết luận", 34),
    ("doi_chieu_bang", "Đối chiếu băng cùng sector", 30),
    ("other_band_cells", "Cell băng khác cùng sector", 26),
    ("other_band_deviation_deg", "Độ lệch băng khác (°)", 12),
    ("closest_other_cell", "Cell cùng trạm có azimuth gần nhất", 22),
    ("closest_other_gap_deg", "Cách azimuth cell đó (°)", 12),
    ("ghi_chu", "Ghi chú", 40),
]
_FILL = {
    "Lệch lớn": "F4CCCC",
    "Nghi": "F9E0C7",
    "Cần xem": "FFF2CC",
}


def _write_table(ws, df: pd.DataFrame, start_row: int = 1):
    hdr_font = Font(name=FONT, bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="1F3864")
    for j, (_, title, width) in enumerate(_COLUMNS, start=1):
        c = ws.cell(row=start_row, column=j, value=title)
        c.font, c.fill = hdr_font, hdr_fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[start_row].height = 45
    body = Font(name=FONT)
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        rec = row._asdict()
        verdict = str(rec.get("ket_luan", ""))
        fill_key = "Nghi" if verdict.startswith("Nghi") else verdict
        fill = PatternFill("solid", fgColor=_FILL[fill_key]) if fill_key in _FILL else None
        for j, (col, _, _) in enumerate(_COLUMNS, start=1):
            v = rec.get(col)
            if isinstance(v, float) and pd.isna(v):
                v = None
            c = ws.cell(row=i, column=j, value=v)
            c.font = body
            if col in ("azimuth_deg", "est_azimuth_deg", "deviation_deg", "other_band_deviation_deg",
                       "closest_other_gap_deg", "median_distance_m"):
                c.number_format = "0"
            elif col == "concentration_R":
                c.number_format = "0.00"
            if fill is not None and col == "ket_luan":
                c.fill = fill
    ws.freeze_panes = ws.cell(row=start_row + 1, column=2)
    ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(_COLUMNS))}{start_row + len(df)}"


def write_excel(res: pd.DataFrame, path: str, meta: dict, cfg: AzimuthAuditConfig):
    res = res.copy()
    res["cell_id"] = res["cell_id"].astype(str)
    flagged = res[res["ket_luan"].isin(["Lệch lớn", "Cần xem"]) | res["ket_luan"].str.startswith("Nghi")]

    wb = Workbook()
    ws = wb.active
    ws.title = "Tổng hợp"
    bold = Font(name=FONT, bold=True)
    normal = Font(name=FONT)
    ws["A1"] = "Kiểm tra azimuth khai báo bằng hướng phục vụ thực tế (log Mentor)"
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    info = [
        ("Dữ liệu log", meta.get("log", "")),
        ("Khoảng thời gian", meta.get("span", "")),
        ("File cell", meta.get("cell_config", "")),
        ("Cell macro được đánh giá", None),
    ]
    r = 3
    for k, v in info:
        ws.cell(row=r, column=1, value=k).font = bold
        c = ws.cell(row=r, column=2, value=v)
        c.font = normal
        r += 1
    ws.cell(row=6, column=2, value="=COUNTA('Tất cả cell'!A:A)-1").font = normal

    ws.cell(row=8, column=1, value="Kết luận").font = bold
    ws.cell(row=8, column=2, value="Số cell").font = bold
    ws.cell(row=8, column=3, value="Ý nghĩa").font = bold
    verdicts = [
        ("Lệch lớn", f"|độ lệch| ≥ {cfg.alert_deg:g}°", "Lệch lớn"),
        ("Nghi khai báo nhầm với*", f"|độ lệch| ≥ {cfg.review_deg:g}° và hướng ước lượng cách azimuth của cell khác cùng trạm, cùng băng ≤ {cfg.swap_match_deg:g}°", "Nghi khai báo nhầm"),
        ("Cần xem", f"{cfg.review_deg:g}° ≤ |độ lệch| < {cfg.alert_deg:g}°", "Cần xem"),
        ("Phù hợp", f"|độ lệch| < {cfg.review_deg:g}°", "Phù hợp"),
        ("Phân bố tản mạn", f"Độ tập trung R < {cfg.min_concentration:g}: không kết luận được", "Phân bố tản mạn"),
        ("Không đủ mẫu", f"< {cfg.min_calls} cuộc gọi phục vụ ngoài trời trong {cfg.min_distance_m:g}–{cfg.max_distance_m:g} m", "Không đủ mẫu"),
    ]
    for i, (crit, meaning, label) in enumerate(verdicts, start=9):
        ws.cell(row=i, column=1, value=label).font = normal
        c = ws.cell(row=i, column=2, value=f"=COUNTIF('Tất cả cell'!K:K,\"{crit}\")")
        c.font, c.number_format = normal, "0"
        ws.cell(row=i, column=3, value=meaning).font = normal
    ws.cell(row=15, column=1, value="Tổng").font = bold
    c = ws.cell(row=15, column=2, value="=SUM(B9:B14)")
    c.font, c.number_format = bold, "0"

    ws.cell(row=17, column=1, value="Phân bố độ lệch của cell đủ điều kiện đánh giá").font = bold
    ev = res[~res["ket_luan"].isin(["Không đủ mẫu", "Phân bố tản mạn"])]
    stats = [
        ("Độ lệch có dấu trung vị (°)", float(ev["deviation_deg"].median()) if len(ev) else None),
        ("|Độ lệch| trung vị (°)", float(ev["abs_deviation_deg"].median()) if len(ev) else None),
        ("|Độ lệch| phân vị 75 (°)", float(ev["abs_deviation_deg"].quantile(0.75)) if len(ev) else None),
        ("|Độ lệch| phân vị 90 (°)", float(ev["abs_deviation_deg"].quantile(0.90)) if len(ev) else None),
    ]
    for i, (k, v) in enumerate(stats, start=18):
        ws.cell(row=i, column=1, value=k).font = normal
        c = ws.cell(row=i, column=2, value=v)
        c.font, c.number_format = normal, "0.0"
    ws.cell(row=22, column=1, value=(
        "Ghi chú: các giá trị phân bố được tính trong Python lúc xuất file (cell đủ mẫu và không tản mạn). "
        "Độ lệch có dấu trung vị gần 0° cho thấy phương pháp không lệch hệ thống; độ lệch ~20° là mức bình "
        "thường do vùng best-server bị các trạm lân cận làm méo.")).font = Font(name=FONT, italic=True)
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 90

    ws2 = wb.create_sheet("Cần kiểm tra")
    _write_table(ws2, flagged)
    ws3 = wb.create_sheet("Tất cả cell")
    _write_table(ws3, res)

    ws4 = wb.create_sheet("Phương pháp")
    lines = [
        "Phương pháp",
        "1. Đọc toàn bộ bản tin POWER của log Mentor; làm sạch: bỏ Weight = 0, cell 'Unidentified', leg NR, SECONDARY có RSRQ ≤ −19,5 dB.",
        "2. Bỏ các 'điểm hút' (tọa độ có ≥ 50 cuộc gọi khác nhau trong file; 95% là UE đứng yên được gán về một điểm).",
        f"3. Chỉ dùng phép đo ACTIVE (cell đang phục vụ), Location Profile ngoài trời, cách trạm {cfg.min_distance_m:g}–{cfg.max_distance_m:g} m.",
        f"4. Chỉ đánh giá cell macro (cao anten ≥ {cfg.min_antenna_height_m:g} m) có tọa độ và azimuth trong file cell.",
        "5. Mỗi cuộc gọi đóng góp một vectơ đơn vị theo hướng trạm → UE; hướng phục vụ ước lượng là trung bình vòng của các vectơ đó.",
        "   R (0–1) là độ tập trung: gần 1 = UE dồn về một hướng, gần 0 = rải đều quanh trạm.",
        "6. Độ lệch = hướng ước lượng − azimuth khai báo, quy về −180°…+180° (dương = lệch theo chiều kim đồng hồ).",
        "7. 'Đối chiếu băng cùng sector' so với cell băng khác có cùng số sector (ví dụ M11 và M51): lệch cùng chiều ở mọi băng gợi ý anten dùng chung bị lệch vật lý; chỉ một băng lệch gợi ý khai báo hoặc feeder riêng của băng đó.",
        "",
        "Hạn chế",
        "• Dữ liệu chỉ 1 giờ; nên chạy lại trên nhiều ngày trước khi đi kiểm tra hiện trường.",
        "• Vùng best-server bị các trạm lân cận làm méo, nên cell đúng azimuth vẫn có thể lệch 20–30°.",
        "• Hướng có ít người dùng (sông, công viên) có ít mẫu, kéo hướng ước lượng về phía khu đông dân.",
        "• Tọa độ UE do Mentor định vị theo mạng (không có GPS/MDT).",
    ]
    for i, t in enumerate(lines, start=1):
        c = ws4.cell(row=i, column=1, value=t)
        c.font = Font(name=FONT, bold=t in ("Phương pháp", "Hạn chế"))
    ws4.column_dimensions["A"].width = 150
    wb.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mentor_log", nargs="?", default=None, help="Log Mentor (.txt hoac .txt.gz)")
    p.add_argument("--measurements", default=None, help="Bang phep do da lam sach (parquet) thay cho log")
    p.add_argument("--cell-config", required=True)
    p.add_argument("--out", default="out_real/azimuth_audit.xlsx")
    p.add_argument("--min-calls", type=int, default=30)
    args = p.parse_args()
    if not args.mentor_log and not args.measurements:
        p.error("can mentor_log hoac --measurements")

    if args.measurements:
        m = load_measurements(args.measurements)
    else:
        m, _ = clean_measurements(read_mentor_power_log(args.mentor_log), CleaningRules())
    span = f"{m['timestamp'].min():%Y-%m-%d %H:%M} – {m['timestamp'].max():%H:%M} (UTC)"
    m, _, hs = limit_hotspots(m, HotspotRules(policy="flag"))
    active = m[m["active_status"].astype(str) == "ACTIVE"]
    cell_config = load_cell_config_xlsx(args.cell_config)
    ue = attach_geometry(active, cell_config)

    cfg = AzimuthAuditConfig(min_calls=args.min_calls)
    res = audit_azimuth(estimate_serving_direction(ue, cfg), cell_config, cfg)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {"log": os.path.basename(args.mentor_log or args.measurements), "span": span,
            "cell_config": os.path.basename(args.cell_config)}
    write_excel(res, args.out, meta, cfg)
    print(res["ket_luan"].str.replace(r" với .*", " với ...", regex=True).value_counts().to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
