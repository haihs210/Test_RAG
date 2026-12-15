"""Buoc 7 tren thuc te (D4): file phan hoi cho ky su va doc lai cho lan chay sau.

Quy trinh:
1. Sau moi lan chay, ``write_feedback_template`` xuat file Excel: moi dong la
   MOT dot canh bao cua mot cell (cac ngay canh bao cach nhau <= 3 ngay duoc
   gop), kem nguyen nhan du doan, CHS thap nhat, vi tri suy giam, va cac cot
   de ky su dien: ket qua xac minh (danh sach chon), nguyen nhan thuc te, ngay
   bat dau / ket thuc su co, ghi chu.
2. Lan chay sau truyen cac file da dien vao (``read_feedback``):
   * "Dung - su co": cac ngay su co bi loai khoi baseline (khong de su co
     thanh "binh thuong moi");
   * "Thay doi co chu dich": trang thai moi duoc chap nhan lam chuan - baseline
     cua cell chi tinh tu ngay thay doi, va khong canh bao trong
     ``min_baseline_days`` ngay dau (dang tich luy chuan moi);
   * "Sai - bao dong gia": chi dung de thong ke ty le bao dong gia theo
     nguyen nhan (``feedback_summary``) - can cu chinh nguong/luat RCA.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

VERDICT_TRUE = "Đúng - sự cố"
VERDICT_FALSE = "Sai - báo động giả"
VERDICT_INTENDED = "Thay đổi có chủ đích"
VERDICT_UNKNOWN = "Chưa rõ"
VERDICTS = [VERDICT_TRUE, VERDICT_FALSE, VERDICT_INTENDED, VERDICT_UNKNOWN]

CAUSE_VI = {
    "OUTAGE": "Mất sóng",
    "SHADOWING": "Che chắn",
    "TILT_POWER_DRIFT": "Sai lệch tilt/công suất",
    "AZIMUTH_DRIFT": "Lệch azimuth",
    "OVERSHOOT": "Overshoot (phủ quá xa)",
    "NEIGHBOR_CHANGE": "Cell lân cận/trạm mới chiếm vùng",
    "UL_INTERFERENCE": "Nhiễu uplink",
    "UNDETERMINED": "Chưa xác định",
}
CAUSE_FROM_VI = {v: k for k, v in CAUSE_VI.items()}
REAL_CAUSES = list(CAUSE_VI.values()) + ["Thay đổi tham số (CM)", "Truyền dẫn/nguồn", "Khác"]

COLS = ["Mã đợt", "Cell", "Từ ngày", "Đến ngày", "Số ngày cảnh báo", "Nguyên nhân dự đoán", "CHS thấp nhất",
        "Vị trí suy giảm", "Thay đổi CM / cell mới gần đó", "Kết quả xác minh", "Nguyên nhân thực tế",
        "Ngày bắt đầu sự cố", "Ngày kết thúc sự cố", "Ghi chú"]


def alert_episodes(alerts: pd.DataFrame, gap_days: int = 3) -> pd.DataFrame:
    """Gop canh bao cung cell, cac ngay cach nhau <= ``gap_days``, thanh dot."""
    if alerts is None or alerts.empty:
        return pd.DataFrame(columns=COLS)
    a = alerts.copy()
    a["date"] = pd.to_datetime(a["date"])
    a = a.sort_values(["cell_id", "date"])
    new = a.groupby("cell_id")["date"].diff().dt.days.fillna(gap_days + 1) > gap_days
    a["_ep"] = new.cumsum()

    def loc(r):
        if pd.isna(r.get("local_ring_start_m")):
            return ""
        return (f"{r['local_ring_start_m']:.0f}–{r['local_ring_end_m']:.0f} m, "
                f"{r['local_dir_start_deg']:.0f}–{r['local_dir_end_deg']:.0f}°")

    rows = []
    for _, g in a.groupby("_ep"):
        worst = g.loc[g["chs"].idxmin()] if "chs" in g else g.iloc[0]
        cause = g["top_cause"].value_counts().idxmax() if "top_cause" in g and g["top_cause"].notna().any() else ""
        extra = []
        for c in ["cm_changes", "new_neighbor_cells"]:
            if c in g:
                vals = [v for v in g[c].dropna().astype(str).unique() if v]
                if vals:
                    extra.append(("Cell mới: " if c == "new_neighbor_cells" else "") + "; ".join(vals))
        rows.append({
            "Cell": g["cell_id"].iloc[0],
            "Từ ngày": g["date"].min().date(),
            "Đến ngày": g["date"].max().date(),
            "Số ngày cảnh báo": len(g),
            "Nguyên nhân dự đoán": CAUSE_VI.get(cause, cause),
            "CHS thấp nhất": round(float(worst.get("chs", np.nan)), 1),
            "Vị trí suy giảm": next((t for t in g.iloc[::-1].apply(loc, axis=1) if t), ""),
            "Thay đổi CM / cell mới gần đó": " | ".join(extra),
        })
    ep = pd.DataFrame(rows).sort_values(["CHS thấp nhất", "Số ngày cảnh báo"], ascending=[True, False])
    ep.insert(0, "Mã đợt", [f"{r['Cell']}_{r['Từ ngày']:%Y%m%d}" for _, r in ep.iterrows()])
    for c in COLS:
        if c not in ep:
            ep[c] = ""
    return ep[COLS].reset_index(drop=True)


def write_feedback_template(alerts: pd.DataFrame, path: str, previous: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Xuat file Excel phan hoi. ``previous`` (ket qua ``read_feedback``):
    dot da duoc dien truoc do (cung Mã đợt) giu nguyen cau tra loi."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    ep = alert_episodes(alerts)
    if previous is not None and len(previous):
        prev = previous.set_index("Mã đợt")
        for c in ["Kết quả xác minh", "Nguyên nhân thực tế", "Ngày bắt đầu sự cố", "Ngày kết thúc sự cố", "Ghi chú"]:
            if c in prev:
                ep[c] = ep["Mã đợt"].map(prev[c]).fillna(ep[c]) if len(ep) else ep[c]

    wb = Workbook()
    ws = wb.active
    ws.title = "Phan hoi"
    head_fill = PatternFill("solid", fgColor="1F4E79")
    input_fill = PatternFill("solid", fgColor="FFF2CC")
    ws.append(COLS)
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for _, r in ep.iterrows():
        ws.append([None if (isinstance(v, float) and np.isnan(v)) or v == "" else v for v in r.tolist()])
    n = len(ep) + 1
    input_cols = range(10, 15)  # J..N
    for row in ws.iter_rows(min_row=1, max_row=max(n, 2)):
        for c in row:
            if c.row > 1:
                c.font = Font(name="Arial", size=10)
                if c.column in input_cols:
                    c.fill = input_fill
    for col, wdt in zip("ABCDEFGHIJKLMN", [24, 20, 11, 11, 9, 26, 9, 24, 30, 20, 26, 13, 13, 30]):
        ws.column_dimensions[col].width = wdt
    for col in "CDLM":
        for c in ws[col][1:]:
            c.number_format = "yyyy-mm-dd"
    last = max(n, 200)
    dv1 = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"' + ",".join(REAL_CAUSES) + '"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"J2:J{last}")
    dv2.add(f"K2:K{last}")
    ws.freeze_panes = "C2"

    g = wb.create_sheet("Huong dan")
    guide = [
        ("Cách điền", ""),
        ("Mỗi dòng", "Một đợt cảnh báo của một cell (các ngày cảnh báo cách nhau ≤ 3 ngày được gộp)."),
        ("Ô màu vàng", "Kỹ sư điền: Kết quả xác minh, Nguyên nhân thực tế, Ngày bắt đầu/kết thúc sự cố, Ghi chú."),
        (VERDICT_TRUE, "Sự cố thật. Các ngày sự cố (mặc định Từ ngày..Đến ngày nếu để trống) bị loại khỏi baseline ở lần chạy sau."),
        (VERDICT_FALSE, "Báo động giả. Chỉ dùng để thống kê tỷ lệ báo động giả theo nguyên nhân, làm căn cứ chỉnh ngưỡng/luật."),
        (VERDICT_INTENDED, "Thay đổi có chủ đích (tối ưu, trạm mới...). Trạng thái mới được chấp nhận làm chuẩn từ "
                           "'Ngày bắt đầu sự cố' (hoặc Từ ngày); không cảnh báo trong thời gian tích lũy chuẩn mới."),
        (VERDICT_UNKNOWN, "Chưa xác minh được - không ảnh hưởng lần chạy sau."),
        ("Lần chạy sau", "run_real_multiday.py ... --feedback \"<file này>\" (có thể truyền nhiều file)."),
        ("Ví dụ", "4G-Q01064M41-HCM | Đúng - sự cố | Sai lệch tilt/công suất | 2026-02-21 | 2026-02-24 | RET lỗi, đã thay"),
    ]
    for r in guide:
        g.append(list(r))
    g.column_dimensions["A"].width = 24
    g.column_dimensions["B"].width = 110
    for row in g.iter_rows():
        for c in row:
            c.font = Font(name="Arial", size=10, bold=(c.column == 1))
    wb.save(path)
    return ep


def read_feedback(paths: Iterable[str]) -> pd.DataFrame:
    """Doc mot hoac nhieu file phan hoi da dien; bo dong chua co ket qua.
    File sau ghi de file truoc khi trung Mã đợt."""
    frames = []
    for p in paths:
        df = pd.read_excel(p, sheet_name="Phan hoi")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLS)
    fb = pd.concat(frames, ignore_index=True)
    fb = fb[fb["Kết quả xác minh"].isin(VERDICTS)].drop_duplicates("Mã đợt", keep="last")
    fb["Cell"] = fb["Cell"].astype(str)
    for c in ["Từ ngày", "Đến ngày", "Ngày bắt đầu sự cố", "Ngày kết thúc sự cố"]:
        fb[c] = pd.to_datetime(fb[c], errors="coerce")
    return fb.reset_index(drop=True)


@dataclass
class FeedbackEffects:
    confirmed_incident_dates: Dict[str, Set] = field(default_factory=dict)
    rebaseline_from: Dict[str, pd.Timestamp] = field(default_factory=dict)


def feedback_effects(fb: pd.DataFrame) -> FeedbackEffects:
    """Chuyen phan hoi thanh tac dong len lan chay sau."""
    eff = FeedbackEffects()
    if fb is None or fb.empty:
        return eff
    for _, r in fb.iterrows():
        start = r["Ngày bắt đầu sự cố"] if pd.notna(r["Ngày bắt đầu sự cố"]) else r["Từ ngày"]
        end = r["Ngày kết thúc sự cố"] if pd.notna(r["Ngày kết thúc sự cố"]) else r["Đến ngày"]
        if r["Kết quả xác minh"] == VERDICT_TRUE and pd.notna(start):
            end = end if pd.notna(end) else start
            eff.confirmed_incident_dates.setdefault(r["Cell"], set()).update(
                pd.date_range(start.normalize(), end.normalize(), freq="D"))
        elif r["Kết quả xác minh"] == VERDICT_INTENDED and pd.notna(start):
            prev = eff.rebaseline_from.get(r["Cell"])
            eff.rebaseline_from[r["Cell"]] = max(prev, start.normalize()) if prev is not None else start.normalize()
    return eff


def feedback_summary(fb: pd.DataFrame) -> pd.DataFrame:
    """Ty le xac minh theo nguyen nhan du doan: so dot, dung, sai, co chu
    dich, ty le bao dong gia, ty le RCA dung (khi su co that co ghi nguyen
    nhan thuc te)."""
    if fb is None or fb.empty:
        return pd.DataFrame()
    f = fb.copy()
    f["rca_dung"] = np.where(f["Kết quả xác minh"] == VERDICT_TRUE,
                             (f["Nguyên nhân thực tế"] == f["Nguyên nhân dự đoán"]).astype(float), np.nan)
    f.loc[(f["Kết quả xác minh"] == VERDICT_TRUE) & f["Nguyên nhân thực tế"].isna(), "rca_dung"] = np.nan
    g = f.groupby("Nguyên nhân dự đoán")
    out = pd.DataFrame({
        "so_dot": g.size(),
        "dung_su_co": g["Kết quả xác minh"].apply(lambda s: int((s == VERDICT_TRUE).sum())),
        "bao_dong_gia": g["Kết quả xác minh"].apply(lambda s: int((s == VERDICT_FALSE).sum())),
        "co_chu_dich": g["Kết quả xác minh"].apply(lambda s: int((s == VERDICT_INTENDED).sum())),
        "chua_ro": g["Kết quả xác minh"].apply(lambda s: int((s == VERDICT_UNKNOWN).sum())),
        "ty_le_rca_dung": g["rca_dung"].mean(),
    })
    decided = out["dung_su_co"] + out["bao_dong_gia"] + out["co_chu_dich"]
    out["ty_le_bao_dong_gia"] = out["bao_dong_gia"] / decided.where(decided > 0)
    return out.reset_index()
