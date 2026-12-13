"""Dashboard cho du lieu Mentor that khi CHUA co du lich su nhieu ngay
("anh chup" - vi du log 1 gio).

Khong co baseline nen chua phat hien duoc BIEN DONG (Buoc 3-4) va chua tinh
duoc Coverage Health Score day du (2 thanh phan on dinh/bien dong can lich
su). Thay vao do dashboard tinh **Diem chat luong vung phu (anh chup)** tu
cac chi so tuyet doi cua moi cell va chan doan "cell kem" bang luat:

* Diem (0-100) = 40% tin hieu (ty le thoi gian RSRP tot / trung binh / kem)
  + 20% CQI + 20% uplink (ty le gioi han cong suat UL) + 20% giu cuoc goi
  (drop / 100 cuoc goi). Thanh phan thieu du lieu duoc bo va chia lai trong so.
  Hang: Excellent >= 85, Good >= 70, Warning >= 50, Critical < 50.
* Van de (nhieu nhan): vung phu yeu, rot cuoc goi cao, gioi han uplink, chat
  luong DL kem du song tot (nghi nhieu), nghi lech azimuth, phuc vu xa bat
  thuong (nghi overshoot).

Dau vao: thu muc ket qua cua ``scripts/run_real_data_demo.py`` (co
``cell_summary.csv``, ``fingerprint_serving_ring_x_direction.csv``...) va
(tuy chon) file Excel cua ``scripts/azimuth_audit.py``.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import CFSCDConfig, real_data_config
from .dashboard import CLASS_COLORS, _FigWriter, _table_html, page_html

WEIGHTS = {"tin_hieu": 0.4, "cqi": 0.2, "uplink": 0.2, "giu_cuoc_goi": 0.2}

ISSUES = [
    # (ma, nhan, khuyen nghi)
    ("vung_phu_yeu", "Vùng phủ yếu",
     "Kiểm tra tilt/công suất, vật cản; cân nhắc bổ sung trạm hoặc giải pháp indoor cho khu vực RSRP kém."),
    ("rot_cao", "Rớt cuộc gọi cao",
     "Kiểm tra handover/neighbor, vùng biên, nhiễu; đối chiếu counter drop trên ENM."),
    ("gioi_han_ul", "Giới hạn uplink",
     "Kiểm tra nhiễu UL (RSSI/PUSCH interference), tham số p0/alpha, vùng phủ biên chiều lên."),
    ("dl_kem_nghi_nhieu", "CQI kém dù sóng tốt (nghi nhiễu)",
     "Nghi nhiễu/chồng lấn: kiểm tra pilot pollution, PCI mod-3, tilt cell lân cận."),
    ("nghi_lech_azimuth", "Nghi lệch azimuth",
     "Kiểm tra hướng anten thực tế và khai báo azimuth; nghi đấu nhầm sector."),
    ("nghi_overshoot", "Phục vụ xa bất thường (nghi overshoot)",
     "Kiểm tra tilt, độ cao anten; đánh giá nhiễu sang vùng cell lân cận."),
]
ISSUE_LABEL = {k: v for k, v, _ in ISSUES}
ISSUE_ACTION = {k: a for k, _, a in ISSUES}


def snapshot_scores(cs: pd.DataFrame, min_calls: int = 30) -> pd.DataFrame:
    """Diem chat luong (anh chup) + chan doan van de cho moi cell phuc vu."""
    d = cs[cs["serving_n_calls"] >= min_calls].copy()
    good, poor = d["serving_pct_good"], d["serving_pct_poor"]
    comp = pd.DataFrame(index=d.index)
    comp["tin_hieu"] = 100 * (good + 0.5 * (1 - good - poor)).clip(0, 1)
    comp["cqi"] = 100 * ((d["cqi_mean"] - 6) / 6).clip(0, 1)
    comp["uplink"] = 100 * (1 - (d["ul_pwr_restrict_rate_mean"] / 0.4).clip(0, 1))
    drop = d["drop_per_100_calls"].where(d["serving_calls"] >= min_calls)
    comp["giu_cuoc_goi"] = 100 * (1 - (drop / 6).clip(0, 1))
    w = pd.Series(WEIGHTS)
    avail = comp.notna()
    wsum = avail.mul(w, axis=1).sum(axis=1)
    d["diem"] = (comp.fillna(0).mul(w, axis=1).sum(axis=1) / wsum.where(wsum > 0)).round(1)
    for c in comp:
        d[f"diem_{c}"] = comp[c].round(1)
    d["hang"] = pd.cut(d["diem"], [-1, 50, 70, 85, 101], labels=["Critical", "Warning", "Good", "Excellent"],
                       right=False).astype(str)

    flags = pd.DataFrame(index=d.index)
    flags["vung_phu_yeu"] = (d["serving_pct_poor"] >= 0.25) | (d["serving_rsrp_mean"] <= -105)
    flags["rot_cao"] = (d["drop_per_100_calls"] >= 5) & (d["serving_calls"] >= 50)
    flags["gioi_han_ul"] = d["ul_pwr_restrict_rate_mean"] >= 0.35
    flags["dl_kem_nghi_nhieu"] = (d["cqi_mean"] < 8) & (d["serving_rsrp_mean"] > -100)
    flags["nghi_lech_azimuth"] = d.get("azimuth_ket_luan", pd.Series("", index=d.index)).fillna("").astype(str).str.match(
        r"^(Lệch lớn|Nghi)")
    band = d["cell_id"].map(d.set_index("cell_id").get("band", pd.Series(dtype=str))) if "band" in d else None
    ref = d.groupby(band)["serving_dist_p90"].transform("median") if band is not None else d["serving_dist_p90"].median()
    flags["nghi_overshoot"] = (d["serving_dist_p90"] >= np.maximum(2.5 * ref, 800))
    d["van_de"] = flags.apply(lambda r: [ISSUE_LABEL[k] for k in flags.columns if r[k]], axis=1)
    d["van_de_chinh"] = flags.apply(lambda r: next((k for k in flags.columns if r[k]), ""), axis=1)
    d["so_van_de"] = flags.sum(axis=1)
    for k in flags.columns:
        d[f"flag_{k}"] = flags[k]
    return d


def _fig_hist(d):
    fig = go.Figure()
    for cls in ["Critical", "Warning", "Good", "Excellent"]:
        fig.add_trace(go.Histogram(x=d.loc[d["hang"] == cls, "diem"], name=cls, marker_color=CLASS_COLORS[cls],
                                   xbins=dict(start=0, end=100, size=5)))
    fig.update_layout(barmode="stack", template="plotly_white", height=360, title="Phân bố điểm chất lượng vùng phủ (ảnh chụp)",
                      xaxis_title="Điểm (0–100)", yaxis_title="Số cell")
    return fig


def _fig_issues(d):
    counts = [(ISSUE_LABEL[k], int(d[f"flag_{k}"].sum())) for k, _, _ in ISSUES]
    fig = go.Figure(go.Bar(x=[c for _, c in counts], y=[l for l, _ in counts], orientation="h", marker_color="#c62828",
                           text=[f"{c} ({c / len(d):.0%})" for _, c in counts], textposition="auto"))
    fig.update_layout(template="plotly_white", height=320, title="Số cell theo vấn đề (một cell có thể có nhiều vấn đề)",
                      xaxis_title="Số cell", margin=dict(l=280))
    return fig


def _fig_scatter(d):
    fig = go.Figure()
    for cls in ["Excellent", "Good", "Warning", "Critical"]:
        s = d[d["hang"] == cls]
        fig.add_trace(go.Scatter(
            x=s["serving_rsrp_mean"], y=s["cqi_mean"], mode="markers", name=cls,
            marker=dict(color=CLASS_COLORS[cls], size=np.clip(np.sqrt(s["serving_n_calls"]) / 2, 4, 22), opacity=0.75),
            text=s["cell_id"], customdata=np.stack([s["diem"], s["ul_pwr_restrict_rate_mean"].fillna(-1)], axis=1),
            hovertemplate="%{text}<br>RSRP %{x:.1f} dBm<br>CQI %{y:.1f}<br>Điểm %{customdata[0]}<extra></extra>"))
    fig.add_vline(x=-105, line_dash="dot", line_color="#999")
    fig.add_hline(y=8, line_dash="dot", line_color="#999")
    fig.update_layout(template="plotly_white", height=460,
                      title="RSRP trung bình và CQI theo cell (kích thước ∝ số cuộc gọi)",
                      xaxis_title="RSRP trung bình theo thời gian, lớp serving (dBm)", yaxis_title="CQI trung bình")
    return fig


def _fig_cell_heatmap(rd: pd.DataFrame, cfg: CFSCDConfig, cell_id: str, row) -> Optional[go.Figure]:
    sub = rd[rd["cell_id"] == cell_id]
    if sub.empty:
        return None
    n_rings, n_dirs = len(cfg.ring_edges_m), cfg.n_direction_sectors
    # gioi han truc doc o vong chua 98% cuoc goi de cac o khong qua mong
    cum = sub.groupby("ring")["calls"].sum().sort_index().cumsum()
    max_ring = int(min(n_rings - 1, cum.index[np.searchsorted(cum.to_numpy(), 0.98 * cum.iloc[-1])]))
    mat = np.full((max_ring + 1, n_dirs), np.nan)
    conf = np.zeros_like(mat)
    for r in sub.itertuples(index=False):
        if r.ring <= max_ring:
            mat[int(r.ring), int(r.direction)] = r.mean
            conf[int(r.ring), int(r.direction)] = r.calls
    mat = np.where(conf >= 3, mat, np.nan)  # an o qua it cuoc goi
    edges = list(cfg.ring_edges_m) + [np.inf]
    ylab = [f"{edges[i]:.0f}–{edges[i + 1]:.0f} m" if np.isfinite(edges[i + 1]) else f">{edges[i]:.0f} m"
            for i in range(max_ring + 1)]
    xlab = [f"{int(i * 360 / n_dirs)}–{int((i + 1) * 360 / n_dirs)}°" for i in range(n_dirs)]
    fig = go.Figure(go.Heatmap(z=mat, x=xlab, y=ylab, colorscale="RdYlGn", zmin=-120, zmax=-75,
                               colorbar=dict(title="dBm", len=0.8), customdata=conf,
                               hovertemplate="%{y}, hướng %{x}<br>RSRP %{z:.1f} dBm<br>%{customdata} cuộc gọi<extra></extra>"))
    sector = 360.0 / n_dirs
    for val, name, color in [(row.get("azimuth_cfg_deg"), "Azimuth khai báo", "black"),
                             (row.get("est_azimuth_deg"), "Hướng phục vụ ước lượng", "#1565c0")]:
        if pd.notna(val):
            x = (val % 360) / sector - 0.5
            fig.add_shape(type="line", x0=x, x1=x, y0=-0.5, y1=max_ring + 0.5, line=dict(color=color, width=3, dash="dash"))
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"{name} {val:.0f}°",
                                     line=dict(color=color, width=3, dash="dash")))
    fig.update_layout(legend=dict(orientation="h", y=-0.22), template="plotly_white", height=480, title=f"{cell_id}: Coverage Fingerprint lớp serving "
                      "(vòng × hướng, RSRP theo thời gian; ô < 3 cuộc gọi để trống)",
                      xaxis_title="Hướng từ trạm (0° = Bắc)", yaxis_title="Khoảng cách từ trạm")
    return fig


def build_snapshot_dashboard(results_dir: str, output_path: str, azimuth_xlsx: Optional[str] = None,
                             cfg: Optional[CFSCDConfig] = None, subtitle: str = "", n_examples: int = 5,
                             min_calls: int = 30) -> pd.DataFrame:
    """Dung dashboard anh chup; tra ve bang diem/chan doan theo cell."""
    cfg = cfg or real_data_config()
    cs = pd.read_csv(os.path.join(results_dir, "cell_summary.csv"))
    cs["cell_id"] = cs["cell_id"].astype(str)
    if azimuth_xlsx and os.path.exists(azimuth_xlsx):
        az = pd.read_excel(azimuth_xlsx, sheet_name="Tất cả cell")
        az = az.rename(columns={"Cell": "cell_id", "Kết luận": "azimuth_ket_luan", "Băng tần": "band",
                                "Đối chiếu băng cùng sector": "azimuth_doi_chieu"})
        cs = cs.merge(az[["cell_id", "azimuth_ket_luan", "band", "azimuth_doi_chieu"]], on="cell_id", how="left")
    d = snapshot_scores(cs, min_calls)
    rd = pd.read_csv(os.path.join(results_dir, "fingerprint_serving_ring_x_direction.csv"))
    rd["cell_id"] = rd["cell_id"].astype(str)
    clean = pd.read_csv(os.path.join(results_dir, "cleaning_report.csv"))
    quality = pd.read_csv(os.path.join(results_dir, "cell_config_quality.csv"))
    hot = pd.read_csv(os.path.join(results_dir, "hotspot_points.csv"))

    fw = _FigWriter()
    # Hinh dau tien nhung plotly.js -> phai sinh HTML theo dung thu tu trang.
    figs_top = fw(_fig_hist(d)) + fw(_fig_issues(d))
    fig_scatter = fw(_fig_scatter(d))
    w = d["serving_weight_sum_s"]
    net_good = float((d["serving_pct_good"] * w).sum() / w.sum())
    net_poor = float((d["serving_pct_poor"] * w).sum() / w.sum())
    counts = d["hang"].value_counts()
    cards = [("Điểm TB mạng (theo thời gian)", f"{(d['diem'] * w).sum() / w.sum():.1f}", "#37474f"),
             ("Cell được đánh giá", f"{len(d)}", "#37474f"),
             ("Thời gian RSRP ≥ −95 dBm", f"{net_good:.0%}", "#2e7d32"),
             ("Thời gian RSRP ≤ −110 dBm", f"{net_poor:.0%}", "#c62828"),
             ("Cell có ≥ 1 vấn đề", f"{int((d['so_van_de'] > 0).sum())}", "#c62828")]
    cards += [(c, str(int(counts.get(c, 0))), CLASS_COLORS[c]) for c in ["Excellent", "Good", "Warning", "Critical"]]
    kpi = '<div class="kpi-row" style="display:grid;grid-template-columns:repeat(5,1fr)">' + "".join(
        f'<div class="kpi-card"><div class="kpi-value" style="color:{c}">{v}</div><div class="kpi-label">{l}</div></div>'
        for l, v, c in cards) + "</div>"
    note = ('<p class="note"><b>Dữ liệu ảnh chụp (1 kỳ log):</b> chưa có lịch sử nhiều ngày nên chưa phát hiện được '
            "<i>biến động</i> và chưa tính được Coverage Health Score đầy đủ. Điểm ở đây là <b>điểm chất lượng tuyệt "
            "đối</b>: 40% tín hiệu (tỷ lệ thời gian RSRP tốt/kém), 20% CQI, 20% uplink (tỷ lệ giới hạn công suất UL), "
            f"20% giữ cuộc gọi (drop/100 cuộc gọi). Chỉ đánh giá cell phục vụ có ≥ {min_calls} cuộc gọi. "
            "Khi có log nhiều ngày, dùng <code>run_real_multiday.py</code> để có CHS, cảnh báo biến động và RCA.</p>")

    worst = d.sort_values(["diem", "so_van_de"], ascending=[True, False]).head(40)
    tbl = pd.DataFrame({
        "Cell": worst["cell_id"], "Băng": worst.get("band", ""), "Điểm": worst["diem"], "Hạng": worst["hang"],
        "Cuộc gọi": worst["serving_n_calls"].astype(int),
        "RSRP TB (dBm)": worst["serving_rsrp_mean"].round(1),
        "% thời gian kém": (100 * worst["serving_pct_poor"]).round(0).astype(int).astype(str) + "%",
        "CQI": worst["cqi_mean"].round(1),
        "Giới hạn UL": (100 * worst["ul_pwr_restrict_rate_mean"]).round(0).map(lambda v: "" if pd.isna(v) else f"{v:.0f}%"),
        "Drop/100": worst["drop_per_100_calls"].round(1),
        "Bán kính p90 (m)": worst["serving_dist_p90"].round(0),
        "Vấn đề": worst["van_de"].map(lambda l: "; ".join(l)),
        "Khuyến nghị (vấn đề chính)": worst["van_de_chinh"].map(lambda k: ISSUE_ACTION.get(k, "")),
    })
    tbl["_color"] = worst["hang"].map(CLASS_COLORS).to_numpy()

    az_html = ""
    if "azimuth_ket_luan" in d:
        a = d[d["flag_nghi_lech_azimuth"]].sort_values("azimuth_deviation_deg", key=lambda s: -s.abs())
        if len(a):
            at = pd.DataFrame({
                "Cell": a["cell_id"], "Azimuth khai báo": a["azimuth_cfg_deg"].round(0),
                "Hướng ước lượng": a["est_azimuth_deg"].round(0), "Độ lệch (°)": a["azimuth_deviation_deg"].round(0),
                "Độ tập trung R": a["direction_R"].round(2), "Kết luận": a["azimuth_ket_luan"],
                "Đối chiếu băng": a["azimuth_doi_chieu"].fillna(""), "Điểm chất lượng": a["diem"]})
            at["_color"] = "#1565c0"
            az_html = (f"<section><h2>Nghi lệch azimuth ({len(a)} cell)</h2><p style='font-size:13px'>"
                       "Hướng phục vụ ước lượng từ vị trí UE được cell phục vụ, so với azimuth khai báo. Chi tiết và "
                       "phương pháp xem file <i>Kiểm tra azimuth</i>.</p><div class='scroll'>" + _table_html(at) + "</div></section>")

    dq = d[["geo_ta_abs_err_median_m", "geo_ta_corr"]].dropna()
    fig_geo = go.Figure(go.Histogram(x=dq["geo_ta_abs_err_median_m"], xbins=dict(start=0, end=300, size=10),
                                     marker_color="#546e7a"))
    fig_geo.update_layout(template="plotly_white", height=300,
                          title=f"Sai số định vị Mentor theo cell: |khoảng cách theo tọa độ − theo TA| (trung vị "
                                f"{dq['geo_ta_abs_err_median_m'].median():.0f} m)",
                          xaxis_title="m", yaxis_title="Số cell")
    clean_tbl = clean.rename(columns={"quy_tac": "Quy tắc làm sạch", "so_phep_do_bi_loai": "Phép đo bị loại",
                                      "ty_le": "Tỷ lệ", "con_lai": "Còn lại"})
    clean_tbl["Tỷ lệ"] = (100 * clean_tbl["Tỷ lệ"]).round(1).astype(str) + "%"
    clean_tbl["_color"] = "#90a4ae"
    qual = quality.rename(columns={"van_de": "Vấn đề file cell", "so_cell": "Số cell", "vi_du": "Ví dụ"})
    qual["_color"] = "#90a4ae"
    dq_html = ("<section><h2>Chất lượng dữ liệu</h2>" + _table_html(clean_tbl) +
               f"<p style='font-size:13px'>Điểm hút (tọa độ có ≥ 50 cuộc gọi): <b>{len(hot)}</b> điểm, "
               f"nhiều nhất {int(hot['n_calls'].max()) if len(hot) else 0} cuộc gọi tại một tọa độ; mỗi cặp (điểm, cell) "
               "giữ tối đa 20 cuộc gọi.</p>" + fw(fig_geo) + _table_html(qual) + "</section>")

    ex_html = ""
    # vi du: cell kem nhat co du mau (>= 100 cuoc goi) de ban do de doc
    ex_ids = list(worst.loc[worst["serving_n_calls"] >= 100, "cell_id"].head(n_examples))
    if "azimuth_ket_luan" in d:
        az_ex = d[d["flag_nghi_lech_azimuth"] & (d["serving_n_calls"] >= 100)].sort_values("diem")["cell_id"].head(2).tolist()
        ex_ids += [c for c in az_ex if c not in ex_ids]
    for cid in ex_ids:
        row = d.set_index("cell_id").loc[cid]
        fig = _fig_cell_heatmap(rd, cfg, cid, row)
        if fig is None:
            continue
        def _f(v, fmt):
            return "–" if pd.isna(v) else format(v, fmt)
        info = (f"<p style='font-size:13px'>Điểm <b>{row['diem']}</b> ({row['hang']}) · {int(row['serving_n_calls'])} cuộc gọi · "
                f"RSRP TB {_f(row['serving_rsrp_mean'], '.1f')} dBm · thời gian RSRP kém {_f(row['serving_pct_poor'], '.0%')} · "
                f"CQI {_f(row['cqi_mean'], '.1f')} · giới hạn UL {_f(row['ul_pwr_restrict_rate_mean'], '.0%')} · "
                f"drop {_f(row['drop_per_100_calls'], '.1f')}/100 cuộc gọi<br>Vấn đề: <b>{'; '.join(row['van_de']) or 'không'}</b>"
                + (f" · Khuyến nghị: {ISSUE_ACTION.get(row['van_de_chinh'], '')}" if row["van_de_chinh"] else "") + "</p>")
        ex_html += f"<section><h2>Chi tiết: {cid}</h2>{info}{fw(fig)}</section>"

    sections = f"""
  <section><h2>Tổng quan mạng</h2>{note}{kpi}</section>
  <section><h2>Phân bố chất lượng và vấn đề</h2>{figs_top}</section>
  <section><h2>Bản đồ chất lượng theo cell</h2>{fig_scatter}</section>
  <section><h2>Cell kém cần ưu tiên (điểm thấp nhất)</h2><div class="scroll">{_table_html(tbl)}</div></section>
  {az_html}
  {dq_html}
  {ex_html}"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page_html("Coverage Intelligence Platform – dữ liệu thật", subtitle, sections))
    return d
