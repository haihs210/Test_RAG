"""Xay dung dashboard HTML doc lap (self-contained) - "Lop hien thi va ho
tro dieu hanh" (Visualization & Operation Layer) cua thuat toan.

Hien thi Coverage Health Score theo tung cap phan cap (tinh/thanh, toan
mang...), danh sach canh bao kem de xuat xu ly, va ban do Coverage
Fingerprint (Ring x Direction) cho thay mot cell bat thuong TRUOC/SAU khi
xay ra bien dong - vi du mot mau hinh lech huong anten cuc bo.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import CFSCDConfig
from .pipeline import PipelineResult

# Mau sac dung thong nhat xuyen suot dashboard cho tung muc phan hang CHS
# (Excellent=xanh dam, Good=xanh nhat, Warning=vang, Critical=do).
CLASS_COLORS = {
    "Excellent": "#2e7d32",
    "Good": "#8bc34a",
    "Warning": "#f9a825",
    "Critical": "#c62828",
}


EPISODE_GAP_DAYS = 3


def alert_episodes(alerts: pd.DataFrame, gap_days: int = EPISODE_GAP_DAYS) -> pd.Series:
    """Gan ma dot su co cho moi canh bao (cell-ngay). Cac ngay canh bao cua
    cung cell cach nhau <= ``gap_days`` ngay thuoc cung mot dot (vd nghi 1-2
    ngay do khong du xac nhan van la mot dot). Tra ve Series cung index voi
    ``alerts``, gia tri "cell_id#k"."""
    if alerts.empty:
        return pd.Series(dtype=object)
    d = pd.to_datetime(alerts["date"])
    order = np.lexsort((d.to_numpy(), alerts["cell_id"].to_numpy()))
    a = pd.DataFrame({"cell": alerts["cell_id"].to_numpy()[order], "d": d.to_numpy()[order]})
    new = (a["cell"] != a["cell"].shift()) | ((a["d"] - a["d"].shift()).dt.days > gap_days)
    k = new.astype(int).groupby(a["cell"]).cumsum()
    ep = (a["cell"].astype(str) + "#" + k.astype(str)).to_numpy()
    out = np.empty(len(alerts), dtype=object)
    out[order] = ep
    return pd.Series(out, index=alerts.index)


def _kpi_cards_html(res: PipelineResult, show_quality: bool = False) -> str:
    """Sinh HTML cho hang the chi so (KPI card) o dau dashboard: CHS toan
    mang, so luong cell, so canh bao dang hoat dong, va so cell o tung
    muc phan hang (Excellent/Good/Warning/Critical) - tat ca tinh tren
    NGAY GAN NHAT co du lieu.
    """
    chs = res.chs.join(res.fingerprints.scalar[["sample_count"]])
    latest_date = res.fingerprints.scalar.index.get_level_values("date").max()
    latest = chs.xs(latest_date, level="date")
    counts = latest["chs_class"].value_counts()
    n_cells = res.cells["cell_id"].nunique()
    n_alerts = 0 if res.alerts.empty else len(res.alerts)
    # CHS toan mang = trung binh CO TRONG SO THEO LUU LUONG (sample_count)
    # cua tat ca cell trong ngay gan nhat.
    network_chs = (latest["chs"] * latest["sample_count"]).sum() / max(latest["sample_count"].sum(), 1)

    cards = [
        ("CHS toàn mạng", f"{network_chs:.1f}", "#37474f"),
    ]
    if "chs_quality" in latest:
        # CHS tach doi: chat luong hien tai (thanh phan chat luong tin hieu)
        # va on dinh/bien dong (4 thanh phan con lai) - luon hien thi.
        wq = latest["sample_count"]
        cards += [("Chất lượng hiện tại", f"{(latest['chs_quality'] * wq).sum() / max(wq.sum(), 1):.1f}", "#37474f"),
                  ("Ổn định / biến động", f"{(latest['chs_change'] * wq).sum() / max(wq.sum(), 1):.1f}", "#37474f")]
    n_alert_cells = 0 if res.alerts.empty else res.alerts["cell_id"].nunique()
    n_episodes = n_info = 0
    if not res.alerts.empty:
        ep = alert_episodes(res.alerts)
        n_episodes = ep.nunique()
        if "alert_class" in res.alerts:
            # dot "thong tin": moi ngay cua dot deu la tram moi chiem vung
            cls = res.alerts["alert_class"].groupby(ep).agg(lambda s: (s == "info").all())
            n_info = int(cls.sum())
    cards += [
        ("Số cell", f"{n_cells}", "#37474f"),
        ("Cell có cảnh báo", f"{n_alert_cells}", "#37474f"),
        ("Đợt sự cố", f"{n_episodes - n_info}", "#37474f"),
    ]
    if n_info:
        cards.append(("Đợt thông tin (trạm khác chiếm vùng)", f"{n_info}", "#7cb342"))
    cards += [
        ("Cell-ngày cảnh báo", f"{n_alerts}", "#78909c"),
    ]
    for cls in ["Excellent", "Good", "Warning", "Critical"]:
        cards.append((cls, str(int(counts.get(cls, 0))), CLASS_COLORS[cls]))

    cells_html = "".join(
        f'<div class="kpi-card"><div class="kpi-value" style="color:{color}">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>'
        for label, value, color in cards
    )
    note = ""
    if n_alerts:
        n_days = res.fingerprints.scalar.index.get_level_values("date").nunique()
        note = (f'<p class="note">Một <b>cell-ngày cảnh báo</b> = một cell bị cảnh báo trong một ngày: cell bị sự cố '
                f"kéo dài 30 ngày được đếm 30 lần. <b>Đợt sự cố</b> gộp các ngày cảnh báo liên tiếp của cùng cell "
                f"(nghỉ ≤ {EPISODE_GAP_DAYS} ngày vẫn tính là một đợt). Kỳ dữ liệu: {n_cells} cell × {n_days} ngày; "
                "không tính các ngày khởi động baseline.</p>")
    return f'<div class="kpi-row">{cells_html}</div>{note}'


def _fig_chs_trend(res: PipelineResult, level_col: str) -> go.Figure:
    """Ve bieu do duong: xu huong CHS THEO THOI GIAN, mot duong rieng cho
    moi gia tri cua ``level_col`` (vi du: moi tinh/thanh mot duong). Nen
    bieu do duoc to 3 dai mau (do/vang/xanh) ung voi 3 vung phan hang
    Critical/Warning/Good-Excellent, giup nguoi xem nhan dien nhanh muc
    do nghiem trong ma khong can doc so.
    """
    agg = res.aggregate(level_col).reset_index()
    fig = go.Figure()
    for level, sub in agg.groupby(level_col):
        sub = sub.sort_values("date")
        fig.add_trace(go.Scatter(x=sub["date"], y=sub["chs"], mode="lines+markers", name=str(level)))
    fig.update_layout(
        title=f"Xu hướng Coverage Health Score theo {level_col}",
        xaxis_title="Ngày",
        yaxis_title="CHS (0-100)",
        template="plotly_white",
        height=420,
    )
    fig.add_hrect(y0=0, y1=50, fillcolor=CLASS_COLORS["Critical"], opacity=0.06, line_width=0)
    fig.add_hrect(y0=50, y1=70, fillcolor=CLASS_COLORS["Warning"], opacity=0.06, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor=CLASS_COLORS["Good"], opacity=0.06, line_width=0)
    return fig


def _fig_chs_split_trend(res: PipelineResult) -> Optional[go.Figure]:
    """CHS toan mang tach doi theo ngay (trung binh trong so luu luong):
    CHS tong, chat luong hien tai (chs_quality) va on dinh/bien dong
    (chs_change). Giup phan biet mang kem SAN hay vua THAY DOI."""
    c = res.chs
    if "chs_quality" not in c:
        return None
    if "sample_count" not in c:
        c = c.join(res.fingerprints.scalar[["sample_count"]])
    c = c.reset_index()
    w = c["sample_count"].fillna(0).clip(lower=0)
    rows = []
    for d, g in c.assign(_w=w).groupby("date"):
        tw = max(g["_w"].sum(), 1)
        rows.append({"date": d, **{k: (g[k] * g["_w"]).sum() / tw for k in ("chs", "chs_quality", "chs_change")}})
    t = pd.DataFrame(rows).sort_values("date")
    fig = go.Figure()
    for col, name, dash, color in [("chs", "CHS tổng", "solid", "#37474f"),
                                   ("chs_quality", "Chất lượng hiện tại", "dash", "#1565c0"),
                                   ("chs_change", "Ổn định / biến động", "dot", "#ef6c00")]:
        fig.add_trace(go.Scatter(x=t["date"], y=t[col], mode="lines", name=name, line=dict(dash=dash, color=color, width=2)))
    fig.update_layout(title="CHS toàn mạng tách đôi: chất lượng hiện tại và ổn định / biến động",
                      xaxis_title="Ngày", yaxis_title="Điểm (0-100)", template="plotly_white", height=380)
    fig.add_hrect(y0=0, y1=50, fillcolor=CLASS_COLORS["Critical"], opacity=0.06, line_width=0)
    fig.add_hrect(y0=50, y1=70, fillcolor=CLASS_COLORS["Warning"], opacity=0.06, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor=CLASS_COLORS["Good"], opacity=0.06, line_width=0)
    return fig


def _split_note(cfg: CFSCDConfig) -> str:
    w = cfg.chs_weights
    wq = w.get("signal_quality", 0.3) / max(sum(w.values()), 1e-9)
    q = ("tỷ lệ thời gian sóng tốt/kém, CQI, giới hạn công suất uplink và tỷ lệ rớt cuộc gọi"
         if cfg.chs_quality_mode == "time_share" else "mức RSRP trung bình quy đổi về thang 0–100")
    return ('<p class="note"><b>CHS tách đôi.</b> <b>Chất lượng hiện tại</b> = thành phần chất lượng tín hiệu (' + q + '): '
            'thấp nghĩa là cell <b>kém sẵn</b>, dù có thay đổi hay không. <b>Ổn định / biến động</b> = 4 thành phần còn lại '
            '(ổn định vân tay, mức biến động, nguyên nhân RCA, ảnh hưởng): thấp nghĩa là cell <b>vừa thay đổi</b> so với bình thường. '
            f'CHS tổng = {wq:.0%} chất lượng + {1 - wq:.0%} ổn định/biến động.'
            + ('' if cfg.chs_quality_mode == "time_share" else
               ' <b>Lưu ý:</b> ở chế độ này (dữ liệu mô phỏng), mức RSRP tuyệt đối không phản ánh mạng thật nên '
               '"Chất lượng hiện tại" chỉ có ý nghĩa so sánh tương đối giữa các ngày; nên đọc chủ yếu phần ổn định / biến động.')
            + '</p>')


def _fig_chs_histogram(res: PipelineResult) -> go.Figure:
    """Bieu do histogram (chong lop theo mau) cho thay PHAN BO CHS cua
    TOAN MANG tai ngay gan nhat - moi mau tuong ung mot muc phan hang,
    giup nhanh chong thay duoc ty le cell o tung muc chat luong."""
    latest_date = res.fingerprints.scalar.index.get_level_values("date").max()
    latest = res.chs.xs(latest_date, level="date")
    fig = go.Figure()
    for cls, color in CLASS_COLORS.items():
        vals = latest.loc[latest["chs_class"] == cls, "chs"]
        fig.add_trace(go.Histogram(x=vals, name=cls, marker_color=color, opacity=0.85))
    fig.update_layout(
        barmode="stack",
        title=f"Phân bố Coverage Health Score toàn mạng ({latest_date.date()})",
        xaxis_title="CHS",
        yaxis_title="Số cell",
        template="plotly_white",
        height=380,
    )
    return fig


def _fig_cell_timeline(res: PipelineResult, cfg: CFSCDConfig, cell_id: str) -> Optional[go.Figure]:
    """Bieu do 2 truc tung (dual-axis) cho MOT cell cu the: duong RSRP
    trung binh thuc te (truc trai) chong len duong CHS (truc phai, net
    dut) theo thoi gian - giup thay ro moi lien he giua su sut giam tin
    hieu va diem suc khoe vung phu giam tuong ung."""
    scalar = res.fingerprints.scalar
    if cell_id not in scalar.index.get_level_values("cell_id"):
        return None
    sub = scalar.loc[cell_id].sort_index()
    chs_sub = res.chs.loc[cell_id].sort_index() if cell_id in res.chs.index.get_level_values(0) else None

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=sub.index, y=sub["rsrp_mean"], mode="lines+markers", name="RSRP trung bình", line=dict(color="#1565c0")),
        secondary_y=False,
    )
    if chs_sub is not None:
        fig.add_trace(
            go.Scatter(x=chs_sub.index, y=chs_sub["chs"], mode="lines", name="Coverage Health Score", line=dict(color="#c62828", dash="dot")),
            secondary_y=True,
        )
    fig.update_layout(
        title=f"Cell {cell_id}: RSRP trung bình và Coverage Health Score theo ngày",
        template="plotly_white",
        height=380,
    )
    fig.update_yaxes(title_text="RSRP trung bình (dBm)", secondary_y=False)
    fig.update_yaxes(title_text="CHS (0-100)", range=[0, 100], secondary_y=True)
    return fig


def _ring_direction_matrix(row: pd.Series, cfg: CFSCDConfig, metric: str = "mean") -> np.ndarray:
    """Doi MOT hang cua bang ring_direction (dang "phang", moi o la mot
    cot rieng ten "rd_{chi_so}_{metric}") thanh MA TRAN 2 CHIEU (so_vong x
    so_huong) - dang du lieu Plotly Heatmap can de ve."""
    n_rings, n_dirs = len(cfg.ring_edges_m), cfg.n_direction_sectors
    mat = np.full((n_rings, n_dirs), np.nan)
    for r in range(n_rings):
        for d in range(n_dirs):
            col = f"rd_{r * n_dirs + d}_{metric}"
            if col in row.index:
                mat[r, d] = row[col]
    return mat


def _fig_fingerprint_heatmap(res: PipelineResult, cfg: CFSCDConfig, cell_id: str, alert_date, cause: str) -> Optional[go.Figure]:
    """Ve 2 heatmap canh nhau: ban do Ring x Direction CUA CELL nay TRUOC
    (khoang 8 ngay truoc ngay canh bao - "truoc") va VAO NGAY canh bao
    ("sau") - cho phep nguoi xem so sanh TRUC QUAN hinh dang vung phu da
    thay doi NHU THE NAO, ung voi nguyen nhan da duoc chan doan (``cause``).
    """
    rd = res.fingerprints.ring_direction
    if cell_id not in rd.index.get_level_values("cell_id"):
        return None
    sub = rd.loc[cell_id].sort_index()
    dates = sub.index
    before_candidates = dates[dates < alert_date]
    if len(before_candidates) == 0:
        return None
    # Lay ngay "truoc" la ngay xa nhat trong toi da 8 ngay gan day TRUOC
    # ngay canh bao (hoac ngay dau tien neu lich su ngan hon 8 ngay) - du
    # xa de thay ro su khac biet, nhung van trong pham vi lich su gan
    # (tranh so sanh voi mot thoi diem qua xa, khong con lien quan).
    before_date = before_candidates[max(0, len(before_candidates) - 8)]

    before_mat = _ring_direction_matrix(sub.loc[before_date], cfg)
    after_mat = _ring_direction_matrix(sub.loc[alert_date], cfg)

    ring_labels = [f"{int(cfg.ring_edges_m[i])}-{'inf' if i + 1 == len(cfg.ring_edges_m) else int(cfg.ring_edges_m[i+1])}m" for i in range(len(cfg.ring_edges_m))]
    dir_labels = [f"{int(i * 360 / cfg.n_direction_sectors)}" for i in range(cfg.n_direction_sectors)]

    fig = make_subplots(
        rows=1, cols=2, subplot_titles=(f"Trước ({before_date.date()})", f"Ngày cảnh báo – nghi {cause} ({alert_date.date()})")
    )
    # Dung CHUNG mot thang mau (zmin/zmax tinh tu ca 2 ma tran) cho CA HAI
    # heatmap, de mau sac co the so sanh truc tiep giua "truoc" va "sau"
    # (neu de rieng, moi heatmap se tu dong chuan hoa thang mau rieng,
    # lam sai lech cam nhan ve muc do thay doi thuc su).
    zmin = np.nanmin([before_mat, after_mat])
    zmax = np.nanmax([before_mat, after_mat])
    fig.add_trace(
        go.Heatmap(z=before_mat, x=dir_labels, y=ring_labels, colorscale="RdYlGn", zmin=zmin, zmax=zmax, coloraxis="coloraxis"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Heatmap(z=after_mat, x=dir_labels, y=ring_labels, colorscale="RdYlGn", zmin=zmin, zmax=zmax, coloraxis="coloraxis"),
        row=1, col=2,
    )
    fig.update_layout(
        title=f"Cell {cell_id}: Coverage Fingerprint (vòng × hướng, RSRP trung bình dBm)",
        coloraxis=dict(colorscale="RdYlGn", cmin=zmin, cmax=zmax, colorbar=dict(title="dBm")),
        template="plotly_white",
        height=420,
    )
    fig.update_xaxes(title_text="Hướng (độ)")
    fig.update_yaxes(title_text="Vòng bán kính")
    return fig


CAUSE_LABELS = {
    "OUTAGE": "Mất sóng",
    "SHADOWING": "Che chắn",
    "TILT_POWER_DRIFT": "Sai lệch tilt/công suất",
    "AZIMUTH_DRIFT": "Lệch azimuth",
    "OVERSHOOT": "Overshoot (phủ quá xa)",
    "NEIGHBOR_CHANGE": "Cell lân cận/trạm mới chiếm vùng",
    "UL_INTERFERENCE": "Nhiễu uplink",
    "UNDETERMINED": "Chưa xác định",
}
CAUSE_COLORS = {
    "OUTAGE": "#b71c1c", "SHADOWING": "#6a1b9a", "TILT_POWER_DRIFT": "#ef6c00",
    "AZIMUTH_DRIFT": "#1565c0", "OVERSHOOT": "#00838f", "NEIGHBOR_CHANGE": "#7cb342",
    "UL_INTERFERENCE": "#5d4037", "UNDETERMINED": "#9e9e9e",
}
CAUSE_ACTIONS = {
    "OUTAGE": "Kiểm tra nguồn, RRU, truyền dẫn tại trạm; xử lý khẩn cấp.",
    "SHADOWING": "Khảo sát vật cản mới (công trình, cây) theo hướng và khoảng cách của cụm suy giảm.",
    "TILT_POWER_DRIFT": "Kiểm tra tilt (RET), công suất phát, VSWR/feeder; đối chiếu lịch thay đổi cấu hình.",
    "AZIMUTH_DRIFT": "Kiểm tra hướng anten thực tế và khai báo azimuth; nghi xoay anten hoặc đấu nhầm sector.",
    "OVERSHOOT": "Kiểm tra uptilt/công suất tăng ngoài kế hoạch; đánh giá nhiễu sang vùng cell lân cận.",
    "NEIGHBOR_CHANGE": "Sóng của cell không yếu đi, vùng xa chuyển sang cell khác: kiểm tra trạm mới, CIO/handover/neighbor "
                       "vừa thay đổi; nếu có chủ đích thì xác nhận làm chuẩn mới.",
    "UL_INTERFERENCE": "Kiểm tra nhiễu uplink (RSSI/PUSCH interference), nguồn nhiễu ngoài, tham số p0/alpha.",
    "UNDETERMINED": "Chưa đủ bằng chứng kết luận nguyên nhân: xem nguyên nhân dự đoán, vị trí suy giảm và lịch sử cell; "
                    "kiểm tra tại chỗ nếu cảnh báo kéo dài.",
}


def _cause_label(c) -> str:
    return CAUSE_LABELS.get(c, str(c)) if isinstance(c, str) else ""


def _fmt_location(r) -> str:
    """Vi tri cum suy giam cuc bo (neu co): '150-350 m, 60-120°, -9.8 dB'."""
    if not r.get("local_flag", False) or pd.isna(r.get("local_ring_start_m", np.nan)):
        shift = bool(r.get("shift_flag", False)) or (bool(r.get("drift_alert", False)) and bool(r.get("ref_shift_flag", False)))
        if shift and not pd.isna(r.get("shift_ring_start_m", np.nan)):
            end = r["shift_ring_end_m"]
            end_txt = "∞" if not np.isfinite(end) else f"{end:.0f}"
            return (f'mất {r["shift_loss"]:.0%} mẫu: {r["shift_ring_start_m"]:.0f}–{end_txt} m, '
                    f'{r["shift_dir_start_deg"]:.0f}–{r["shift_dir_end_deg"]:.0f}°')
        return ""
    end = r["local_ring_end_m"]
    end_txt = "∞" if not np.isfinite(end) else f"{end:.0f}"
    return (f'{r["local_ring_start_m"]:.0f}–{end_txt} m, '
            f'{r["local_dir_start_deg"]:.0f}–{r["local_dir_end_deg"]:.0f}°, {r["local_drop_db"]:+.1f} dB')


def _votes_txt(r) -> str:
    parts = []
    for col, lab in [("rule_flag", "Quy tắc"), ("ssi_flag", "SSI"), ("local_flag", "Cụm"), ("ts_flag", "Chuỗi TG"),
                     ("radial_flag", "Hồ sơ k/c"), ("shift_flag", "Dịch chuyển mẫu"), ("trend_flag", "Xu hướng")]:
        if bool(r.get(col, False)):
            parts.append(lab)
    if bool(r.get("outage_bypass", False)):
        parts.append("Mất mẫu")
    if bool(r.get("peer_bypass", False)):
        parts.append("Trạm mới phủ xa (báo ngay)")
    if bool(r.get("strong_bypass", False)):
        parts.append("Bằng chứng mạnh (báo ngay)")
    if bool(r.get("combined_alert", False)):
        parts.append("Ghép kênh ngày + 4 tuần")
    if bool(r.get("sustained_alert", False)):
        parts.append("Tín hiệu kéo dài")
    return ", ".join(parts)


def _table_html(df: pd.DataFrame, color_col: Optional[str] = None, colors: Optional[dict] = None) -> str:
    header = "".join(f"<th>{c}</th>" for c in df.columns if c != "_color")
    rows = []
    for _, r in df.iterrows():
        color = r.get("_color") if "_color" in df.columns else (colors or {}).get(r.get(color_col), "#ccc")
        cells = "".join(f"<td>{'' if pd.isna(r[c]) else r[c]}</td>" for c in df.columns if c != "_color")
        rows.append(f'<tr style="border-left:4px solid {color}">{cells}</tr>')
    return f'<table class="alerts-table"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _alerts_table_html(res: PipelineResult, top_n: int = 40) -> str:
    """Bang canh bao (CHS thap nhat truoc): nguyen nhan, cac bo phat hien da
    bo phieu, VI TRI cum suy giam (khoang cach, huong, muc giam) va khuyen nghi."""
    if res.alerts.empty:
        return "<p>Không có cảnh báo nào.</p>"
    a = res.alerts.sort_values("chs").head(top_n)
    view = pd.DataFrame({
        "Ngày": pd.to_datetime(a["date"]).dt.strftime("%Y-%m-%d"),
        "Cell": a["cell_id"],
        "Băng": a.get("band", ""),
        "CHS": a["chs"].round(1),
        "Chất lượng": a["chs_quality"].round(1) if "chs_quality" in a else "",
        "Ổn định/biến động": a["chs_change"].round(1) if "chs_change" in a else "",
        "Hạng": a["chs_class"],
        "Nguyên nhân": a["top_cause"].map(_cause_label) if "top_cause" in a else "",
        "Loại": a["alert_class"].map({"info": "Thông tin", "incident": "Sự cố"}) if "alert_class" in a else "",
        "Tin cậy": a["top_confidence"].round(2) if "top_confidence" in a else "",
        "Nguyên nhân 2": a["second_cause"].map(_cause_label) if "second_cause" in a else "",
        "Phạm vi": a["spatial_scope"].map({"localized": "Riêng cell", "wide-area": "Diện rộng"}) if "spatial_scope" in a else "",
        "So với": (np.where(a["drift_alert"].fillna(False).astype(bool), "4 tuần trước",
                            a["baseline_source"].map({"own": "Lịch sử cell", "peer": "Nhóm peer*"}))
                   if "drift_alert" in a else a["baseline_source"].map({"own": "Lịch sử cell", "peer": "Nhóm peer*"}))
        if "baseline_source" in a else "",
        "Bộ phát hiện": a.apply(_votes_txt, axis=1),
        "Vị trí suy giảm": a.apply(_fmt_location, axis=1),
        "Khuyến nghị": a["top_cause"].map(CAUSE_ACTIONS) if "top_cause" in a else "",
    })
    view["_color"] = a["chs_class"].map(CLASS_COLORS).fillna("#999").to_numpy()
    return _table_html(view)


def _priority_cells_html(res: PipelineResult, top_n: int = 50) -> str:
    """Cell can uu tien xu ly: gop canh bao theo cell."""
    if res.alerts.empty:
        return "<p>Không có cảnh báo nào.</p>"
    a = res.alerts.copy()
    a["date"] = pd.to_datetime(a["date"])
    a["_ep"] = alert_episodes(a)
    g = a.sort_values("date").groupby("cell_id")
    view = pd.DataFrame({
        "Số ngày cảnh báo": g.size(),
        "Số đợt": g["_ep"].nunique(),
        "CHS thấp nhất": g["chs"].min().round(1),
        "Chất lượng (TB)": g["chs_quality"].mean().round(1) if "chs_quality" in a else "",
        "Ổn định/biến động thấp nhất": g["chs_change"].min().round(1) if "chs_change" in a else "",
        "Nguyên nhân chính": g["top_cause"].agg(lambda s: _cause_label(s.value_counts().idxmax())),
        "Loại": g["top_cause"].agg(lambda s: "Thông tin" if s.value_counts().idxmax() == "NEIGHBOR_CHANGE" else "Sự cố"),
        "Lần đầu": g["date"].min().dt.strftime("%Y-%m-%d"),
        "Gần nhất": g["date"].max().dt.strftime("%Y-%m-%d"),
        "Vị trí suy giảm (gần nhất)": g.apply(lambda x: next((t for t in x.iloc[::-1].apply(_fmt_location, axis=1) if t), "")),
        "So 4 tuần trước": g["drift_alert"].agg(lambda s: "Có" if s.fillna(False).astype(bool).any() else "")
        if "drift_alert" in a else "",
        "So với": g["baseline_source"].agg(lambda s: "Nhóm peer*" if (s == "peer").all() else (
            "Lịch sử cell" if (s == "own").all() else "Cả hai")) if "baseline_source" in a else "",
    })
    n_all = len(view)
    view = view.sort_values(["CHS thấp nhất", "Số ngày cảnh báo"], ascending=[True, False]).head(top_n)
    view = view.reset_index().rename(columns={"cell_id": "Cell"})
    view["_color"] = view["CHS thấp nhất"].map(
        lambda v: CLASS_COLORS["Critical"] if v < 50 else CLASS_COLORS["Warning"] if v < 70 else CLASS_COLORS["Good"])
    head = (f'<p class="note">Hiển thị {len(view)}/{n_all} cell có cảnh báo, xếp theo CHS thấp nhất.</p>'
            if n_all > len(view) else "")
    return head + _table_html(view)


def _chronic_cells_html(res: PipelineResult, cfg: CFSCDConfig, days: int = 7, threshold: float = 50.0,
                        top_n: int = 20) -> str:
    """D1: cell kem KINH NIEN - chat luong hien tai (chs_quality) thap trong
    ``days`` ngay gan nhat, du khong co bien dong (khong co canh bao). Chi khi
    ``chs_quality_mode="time_share"`` (du lieu that: muc RSRP tuyet doi co y
    nghia; du lieu mo phong co muc RSRP khong thuc te)."""
    if "chs_quality" not in res.chs or cfg.chs_quality_mode != "time_share":
        return ""
    c = res.chs.reset_index()
    last = c["date"].max()
    c = c[c["date"] > last - pd.Timedelta(days=days)]
    g = c.groupby("cell_id").agg(q=("chs_quality", "mean"), ch=("chs_change", "mean"), n=("date", "size"))
    for col, name in [("q_signal", "sig"), ("q_cqi", "cqi"), ("q_uplink", "ul"), ("q_drop", "drop")]:
        if col in c:
            g[name] = c.groupby("cell_id")[col].mean()
    alerted = set(res.alerts["cell_id"]) if not res.alerts.empty else set()
    g = g[(g["q"] < threshold) & (g["n"] >= min(3, days))].sort_values("q").head(top_n)
    if g.empty:
        return ""
    view = pd.DataFrame({
        "Cell": g.index, "Chất lượng hiện tại (TB)": g["q"].round(1), "Ổn định/biến động (TB)": g["ch"].round(1),
        "Số ngày": g["n"].astype(int),
        "Có cảnh báo biến động": ["Có" if x in alerted else "Không" for x in g.index],
    })
    labels = {"sig": "Tín hiệu", "cqi": "CQI", "ul": "Uplink", "drop": "Giữ cuộc gọi"}
    for k, lab in labels.items():
        if k in g:
            view[lab] = g[k].round(0)
    view["_color"] = CLASS_COLORS["Critical"]
    return ("<section><h2>Cell kém kinh niên (chất lượng hiện tại thấp)</h2>"
            f"<p style='font-size:13px'>Điểm <b>chất lượng hiện tại</b> trung bình {days} ngày gần nhất &lt; {threshold:.0f}. "
            "Các cell này thường ổn định nên không phát sinh cảnh báo biến động, nhưng vẫn cần tối ưu.</p>"
            f"<div class='scroll'>{_table_html(view.reset_index(drop=True))}</div></section>")


def _fig_alerts_by_cause(res: PipelineResult) -> Optional[go.Figure]:
    if res.alerts.empty:
        return None
    a = res.alerts.copy()
    a["date"] = pd.to_datetime(a["date"])
    t = a.groupby(["date", "top_cause"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for c in t.columns:
        fig.add_trace(go.Bar(x=t.index, y=t[c], name=_cause_label(c), marker_color=CAUSE_COLORS.get(c)))
    fig.update_layout(barmode="stack", template="plotly_white", height=360,
                      title="Số cell có cảnh báo mỗi ngày, theo nguyên nhân chẩn đoán",
                      xaxis_title="Ngày", yaxis_title="Số cell", legend_title="Nguyên nhân")
    return fig


def _fig_detector_votes(res: PipelineResult) -> Optional[go.Figure]:
    """Bo phat hien da bo phieu, tinh THEO DOT SU CO: mot bo duoc tinh cho
    dot neu bo phieu o it nhat mot ngay cua dot. Tinh theo cell-ngay se bi
    phong dai boi cac su co keo dai (moi ngay dem mot lan)."""
    if res.alerts.empty:
        return None
    a = res.alerts.copy()
    a["_ep"] = alert_episodes(a)
    n_ep = a["_ep"].nunique()
    labels, vals, cd = [], [], []
    for col, lab in [("rule_flag", "Quy tắc (RSRP/bán kính/số mẫu)"), ("ssi_flag", "SSI (hình dạng)"),
                     ("local_flag", "Cụm suy giảm cục bộ"), ("ts_flag", "Chuỗi thời gian (EWMA/CUSUM/STL)"),
                     ("radial_flag", "Hồ sơ theo khoảng cách (nhóm F)"), ("shift_flag", "Dịch chuyển mẫu (nhóm F)"),
                     ("trend_flag", "Xu hướng 14 ngày (nhóm H)"), ("combined_alert", "Ghép kênh ngày + 4 tuần (nhóm H)"),
                     ("sustained_alert", "Tín hiệu yếu kéo dài (nhóm H)")]:
        if col in a:
            f = a[col].fillna(False).astype(bool)
            labels.append(lab)
            vals.append(int(a.loc[f, "_ep"].nunique()))
            cd.append(int(f.sum()))
    if "drift_alert" in a and a["drift_alert"].fillna(False).astype(bool).any():
        f = a["drift_alert"].fillna(False).astype(bool)
        labels.append("Kênh so 4 tuần trước (nhóm E)")
        vals.append(int(a.loc[f, "_ep"].nunique()))
        cd.append(int(f.sum()))
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color="#546e7a",
                           text=[f"{v} đợt ({v / n_ep:.0%})" for v in vals], textposition="auto",
                           customdata=cd,
                           hovertemplate="%{y}: %{x} đợt; %{customdata} cell-ngày<extra></extra>"))
    fig.update_layout(template="plotly_white", height=170 + 38 * len(labels), uniformtext=dict(minsize=11, mode="show"),
                      title=f"Bộ phát hiện đã tham gia, tính theo đợt sự cố (tổng {n_ep} đợt)",
                      xaxis_title="Số đợt sự cố", margin=dict(l=260))
    fig.add_annotation(text="Mỗi cảnh báo cần ≥ 2 bộ đồng ý nên tổng các thanh vượt 100%.",
                       xref="paper", yref="paper", x=0, y=-0.32, showarrow=False, font=dict(size=11, color="#616161"),
                       xanchor="left")
    return fig


def _cluster_shape(row, cfg, xref, yref):
    """Khung chu nhat danh dau cum suy giam tren heatmap Ring x Direction."""
    if not bool(row.get("local_flag", False)) or pd.isna(row.get("local_ring_start_m", np.nan)):
        return None
    edges = list(cfg.ring_edges_m)
    r0 = edges.index(row["local_ring_start_m"]) if row["local_ring_start_m"] in edges else None
    r1 = (edges.index(row["local_ring_end_m"]) - 1) if row["local_ring_end_m"] in edges else len(edges) - 1
    if r0 is None:
        return None
    sector = 360.0 / cfg.n_direction_sectors
    d0 = int(round(row["local_dir_start_deg"] / sector))
    d1 = int(round(row["local_dir_end_deg"] / sector)) - 1
    if d1 < d0:  # cum vat qua huong Bac: danh dau den het truc
        d1 = cfg.n_direction_sectors - 1
    return dict(type="rect", xref=xref, yref=yref, x0=d0 - 0.5, x1=d1 + 0.5, y0=r0 - 0.5, y1=r1 + 0.5,
                line=dict(color="black", width=3))


_PAGE_CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; padding: 0; background: #fafafa; color: #212121; }
header { background: #0d47a1; color: white; padding: 20px 32px; }
header h1 { margin: 0 0 4px 0; font-size: 22px; }
header p { margin: 0; opacity: 0.85; font-size: 13px; }
main { max-width: 1280px; margin: 0 auto; padding: 24px 32px 60px; }
section { background: white; border-radius: 10px; padding: 20px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
h2 { font-size: 16px; color: #37474f; margin-top: 0; }
.kpi-row { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.kpi-card { flex: 1; min-width: 110px; text-align: center; padding: 14px 8px; background: #f5f5f5; border-radius: 8px; }
.kpi-value { font-size: 26px; font-weight: 700; }
.kpi-label { font-size: 12px; color: #616161; margin-top: 4px; }
.note { background: #fff8e1; border-left: 4px solid #f9a825; padding: 10px 14px; font-size: 13px; margin: 0 0 16px 0; }
.scroll { max-height: 560px; overflow-y: auto; }
table.alerts-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
table.alerts-table th { text-align: left; background: #f0f2f5; padding: 8px; position: sticky; top: 0; }
table.alerts-table td { padding: 6px 8px; border-bottom: 1px solid #eee; vertical-align: top; }
"""


def page_html(title: str, subtitle: str, sections: str) -> str:
    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>{subtitle}</p>
</header>
<main>
{sections}
</main>
</body>
</html>"""


class _FigWriter:
    """Nhung plotly.js MOT lan (file chay offline), cac bieu do sau dung chung."""

    def __init__(self):
        self.first = True

    def __call__(self, fig) -> str:
        if fig is None:
            return ""
        html = fig.to_html(full_html=False, include_plotlyjs="inline" if self.first else False)
        self.first = False
        return html


def build_dashboard(res: PipelineResult, cfg: CFSCDConfig, output_path: str, level_col: str = "province",
                    n_examples: int = 4, subtitle: str = "CF-SCD – Coverage Fingerprint / Spatial Change Detection",
                    extra_sections_html: str = "", note_html: str = ""):
    """Dashboard ket qua pipeline (Buoc 1-6): tong quan, xu huong va phan bo
    CHS, canh bao theo ngay/nguyen nhan, bo phat hien da bo phieu, bang canh
    bao co vi tri cum suy giam, cell can uu tien xu ly, va vi du chi tiet
    (timeline + heatmap truoc/sau co khoanh vung cum suy giam)."""
    import dataclasses

    # Giai doan khoi dong: min_baseline_days ngay dau cua ky du lieu, cell cu
    # chua co baseline rieng nen chi so voi nhom peer va CHS chua co thanh
    # phan on dinh -> to mo tren bieu do va khong dua vao bang uu tien.
    # Cell moi xuat hien sau ngay dau (vd tram moi - overshoot) van giu.
    dates = res.fingerprints.scalar.index.get_level_values("date")
    d0 = dates.min()
    warm_end = d0 + pd.Timedelta(days=cfg.min_baseline_days)
    full = res
    n_warm = 0
    if not res.alerts.empty:
        first_seen = res.fingerprints.scalar.reset_index().groupby("cell_id")["date"].min()
        a = res.alerts
        warm = (pd.to_datetime(a["date"]) < warm_end) & (a["cell_id"].map(first_seen) <= d0)
        # so voi nhom peer la co che du kien de bat overshoot (tram moi) -> giu lai
        warm &= a.get("top_cause", pd.Series("", index=a.index)) != "OVERSHOOT"
        n_warm = int(warm.sum())
        res = dataclasses.replace(res, alerts=a[~warm.to_numpy()])

    def _shade(fig):
        if fig is not None:
            fig.add_vrect(x0=d0 - pd.Timedelta(hours=12), x1=warm_end - pd.Timedelta(hours=12), fillcolor="#9e9e9e",
                          opacity=0.15, line_width=0, annotation_text="Khởi động baseline", annotation_position="top left")
        return fig

    fw = _FigWriter()
    trend = fw(_shade(_fig_chs_trend(full, level_col)))
    split = fw(_shade(_fig_chs_split_trend(full)))
    hist = fw(_fig_chs_histogram(full))
    by_cause = fw(_shade(_fig_alerts_by_cause(full)))
    votes = fw(_fig_detector_votes(res))
    warm_note = ""
    if n_warm:
        warm_note = (f'<p class="note">Vùng xám: <b>{cfg.min_baseline_days} ngày khởi động</b> ({d0.date()} – '
                     f'{(warm_end - pd.Timedelta(days=1)).date()}) – cell chưa có baseline lịch sử riêng nên chỉ so với nhóm '
                     f"cell cùng băng và CHS chưa có thành phần ổn định. {n_warm} cảnh báo trong giai đoạn này (trừ Overshoot – "
                     "loại được thiết kế để phát hiện bằng so sánh nhóm) được hiển thị trên biểu đồ nhưng <b>không</b> đưa vào bảng ưu tiên, danh sách cảnh báo và thống kê bộ phát hiện. "
                     "Triển khai thực tế nên nạp sẵn ≥ 14 ngày lịch sử trước kỳ theo dõi.</p>")

    example_html = ""
    if not res.alerts.empty:
        by_cell = res.alerts.sort_values("chs").drop_duplicates(subset=["cell_id"])
        one_per_cause = by_cell.sort_values("chs").drop_duplicates(subset=["top_cause"])
        remaining = n_examples - len(one_per_cause)
        extra = by_cell[~by_cell["cell_id"].isin(one_per_cause["cell_id"])].head(max(remaining, 0))
        examples = pd.concat([one_per_cause, extra]).sort_values("chs").head(max(n_examples, len(one_per_cause)))
        for _, row in examples.iterrows():
            tl = _fig_cell_timeline(res, cfg, row["cell_id"])
            hm = _fig_fingerprint_heatmap(res, cfg, row["cell_id"], row["date"], _cause_label(row.get("top_cause", "?")))
            if hm is not None:
                shape = _cluster_shape(row, cfg, "x2", "y2")
                if shape is not None:
                    hm.add_shape(**shape)
            loc = _fmt_location(row)
            info = (f'<p style="font-size:13px">Bộ phát hiện: <b>{_votes_txt(row)}</b>'
                    + (f' · Cụm suy giảm: <b>{loc}</b> (khung đen trên heatmap)' if loc else "")
                    + f' · Khuyến nghị: {CAUSE_ACTIONS.get(row.get("top_cause"), "")}</p>')
            parts = [fw(tl), fw(hm)]
            example_html += (f'<section><h2>Ví dụ: {row["cell_id"]} – {_cause_label(row.get("top_cause", "?"))}, '
                             f'CHS {row["chs"]:.1f} ({pd.Timestamp(row["date"]).date()})</h2>{info}' + "".join(parts) + "</section>")

    peer_note = ""
    if not res.alerts.empty and "baseline_source" in res.alerts:
        n_peer = int((res.alerts["baseline_source"] == "peer").sum())
        if n_peer:
            peer_note = (f'<p class="note">* {n_peer}/{len(res.alerts)} cell-ngày cảnh báo được so với <b>nhóm peer</b> (cell cùng băng) '
                         "vì cell chưa đủ lịch sử riêng (thường là trạm mới) – đây là cách phát hiện overshoot ở trạm mới.</p>")
        if "drift_alert" in res.alerts and res.alerts["drift_alert"].fillna(False).astype(bool).any():
            fdr = res.alerts["drift_alert"].fillna(False).astype(bool)
            n_dr = int(fdr.sum())
            n_dr_ep = int(alert_episodes(res.alerts)[fdr].nunique())
            peer_note += (f'<p class="note">{n_dr} cell-ngày cảnh báo ({n_dr_ep} đợt) được phát hiện khi <b>so với vân tay của chính cell 4 tuần '
                          "trước</b>: thay đổi diễn ra từ từ, hoặc sự cố đã kéo dài hơn 2 tuần nên baseline 14 ngày đã "
                          "\"quen\" với trạng thái mới.</p>")
    sections = f"""
  <section><h2>Tổng quan mạng</h2>{note_html}{_kpi_cards_html(res, cfg.chs_quality_mode == "time_share")}</section>
  <section><h2>Xu hướng Coverage Health Score</h2>{warm_note}{trend}{split}{_split_note(cfg)}</section>
  <section><h2>Phân bố CHS toàn mạng</h2>{hist}</section>
  <section><h2>Cảnh báo theo ngày và nguyên nhân</h2>{by_cause}{votes}</section>
  <section><h2>Cell cần ưu tiên xử lý</h2>{peer_note}{_priority_cells_html(res)}</section>
  {_chronic_cells_html(full, cfg)}
  <section><h2>Danh sách cảnh báo (ưu tiên CHS thấp nhất)</h2><div class="scroll">{_alerts_table_html(res)}</div></section>
  {extra_sections_html}
  {example_html}"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page_html("Coverage Intelligence Platform", subtitle, sections))
    return output_path
