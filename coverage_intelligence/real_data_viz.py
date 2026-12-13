"""Truc quan hoa 4 panel cho Coverage Fingerprint THAT cua mot cell:

  * Panel 1 - Heatmap Ring x Direction (RSRP trung binh tung o), cung mot
    cach bieu dien duoc dung o noi khac trong pipeline (xem ``dashboard.py``
    - man hinh truoc/sau). Khi di chuot vao se hien them so mau va do tin
    cay cua tung o.
  * Panel 2 - "Coverage rose" (hoa hong vung phu): CUNG MOT du lieu Ring x
    Direction nhung ve lai thanh CAC HINH QUAT GOC THAT (``go.Barpolar`),
    toa ra tu vi tri tram - de hinh dang TRONG GIONG vung phu anten thuc
    te, thay vi mot luoi chi so vong/huong tru tuong. Do mo (opacity) cua
    tung canh quat ty le voi do tin cay (so mau) cua o do, nen cac o it
    mau se MO DI thay vi trong CHAC CHAN nhu cac o nhieu mau.
  * Panel 3 - Cac diem do THO: vi tri UE THAT (tuong doi so voi tram, don
    vi met) to mau theo RSRP THAT - de doi chieu lai xem Panel 1-2 duoc
    xay dung tu nhung mau nao.
  * Panel 4 - Grid Feature: ban do o luoi Descartes co dinh (toa do x,y
    tuong doi so voi tram), bo sung goc nhin "o vuong" ben canh goc nhin
    "vong/huong" cua Panel 1-2 - huu ich khi vung phu thuc te KHONG doi
    xung quanh tram (vi du bi che chan boi cong trinh theo mot huong
    nhat dinh, khong theo dang hinh quat deu).

Module nay danh RIENG cho viec kiem tra qua trinh trich xuat tu DU LIEU
THAT (xem ``scripts/run_real_data_demo.py``); dashboard canh bao cua
pipeline mo phong (``dashboard.py``) co heatmap truoc/sau CUA RIENG NO de
so sanh voi baseline - dieu nay KHONG ap dung o day vi mot file xuat du
lieu that thuong chi la MOT LAT CAT thoi gian duy nhat (khong co baseline
nhieu ngay de so sanh).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import CFSCDConfig
from .features import FingerprintTable


def _ring_direction_matrix(row: pd.Series, cfg: CFSCDConfig, metric: str = "mean") -> np.ndarray:
    """Doi MOT hang cua bang ring_direction (dang "phang") thanh ma tran 2
    chieu (so_vong x so_huong) cho MOT loai thong ke (``metric``: mean/
    count/confidence/density) - dung chung logic voi ham cung ten trong
    ``dashboard.py``."""
    n_rings, n_dirs = len(cfg.ring_edges_m), cfg.n_direction_sectors
    mat = np.full((n_rings, n_dirs), np.nan)
    for r in range(n_rings):
        for d in range(n_dirs):
            col = f"rd_{r * n_dirs + d}_{metric}"
            if col in row.index:
                mat[r, d] = row[col]
    return mat


def _grid_matrix(row: pd.Series, fp: FingerprintTable, metric: str = "mean", cell_id=None) -> np.ndarray:
    """Doi Grid Feature cua MOT cell thanh ma tran 2 chieu (n_grid_x,
    n_grid_y), theo cach ma hoa grid_id = gx * n_grid_y + gy cua
    ``features.py``. Ho tro ca Grid dang thua (``fp.grid_long``) - khi do
    can ``cell_id``."""
    if fp.grid_long is not None and cell_id is not None:
        return fp.grid_matrix(cell_id, metric)
    mat = np.full((fp.n_grid_x, fp.n_grid_y), np.nan)
    n_grid = fp.n_grid_x * fp.n_grid_y
    for i in range(n_grid):
        col = f"grid_{i}_{metric}"
        if row is not None and col in row.index:
            gx, gy = divmod(i, fp.n_grid_y)
            mat[gx, gy] = row[col]
    return mat


def _grid_axis_centers(cfg: CFSCDConfig, n_bins: int) -> list:
    """Toa do (met) tai TAM cua tung o luoi tren MOT truc - phai khop
    CHINH XAC voi cong thuc chia o ``(coord + grid_half_extent_m) //
    grid_cell_m`` trong ``features.py``, neu khong truc toa do hien thi
    se bi lech so voi du lieu thuc."""
    return [(-cfg.grid_half_extent_m + (i + 0.5) * cfg.grid_cell_m) for i in range(n_bins)]


def _ring_labels(cfg: CFSCDConfig) -> list:
    """Nhan hien thi cho tung vong, dang "mep_trong-mep_ngoaim" (vi du
    "200-500m"); vong cuoi cung hien thi la "...-infm" (khong gioi han)."""
    edges = cfg.ring_edges_m
    return [
        f"{int(edges[i])}-{'inf' if i + 1 == len(edges) else int(edges[i + 1])}m" for i in range(len(edges))
    ]


def _ring_display_edges(cfg: CFSCDConfig) -> list:
    """Mep NGOAI cua TUNG vong, de gan cho vong cuoi cung (vong khong gioi
    han ban kinh ve mat logic) MOT do rong HIEN THI huu han, bang dung do
    rong cua vong truoc do - CHI phuc vu muc dich VE BIEU DO (khong anh
    huong logic phan loai du lieu vao vong o features.py)."""
    edges = list(cfg.ring_edges_m)
    last_width = edges[-1] - edges[-2] if len(edges) > 1 else edges[-1]
    return edges + [edges[-1] + last_width]


def _add_ring_direction_heatmap(fig: go.Figure, rd_row: pd.Series, cfg: CFSCDConfig, row: int, col: int, coloraxis: str):
    """Them Panel 1 (heatmap Ring x Direction dang luoi chu nhat) vao
    figure, tai vi tri (row, col) trong luoi subplot. Dung chung
    ``coloraxis`` voi cac panel khac de thang mau (RSRP) duoc DONG BO -
    cung mot mau xanh/do co y nghia GIONG NHAU o moi panel."""
    mean_mat = _ring_direction_matrix(rd_row, cfg, "mean")
    count_mat = _ring_direction_matrix(rd_row, cfg, "count")
    conf_mat = _ring_direction_matrix(rd_row, cfg, "confidence")
    ring_labels = _ring_labels(cfg)
    dir_labels = [f"{int(i * 360 / cfg.n_direction_sectors)}" for i in range(cfg.n_direction_sectors)]

    # customdata: ghep count va confidence thanh mot mang 3 chieu, de
    # hovertemplate co the hien thi CA HAI gia tri nay khi di chuot vao
    # tung o (Plotly cho phep truy cap qua %{customdata[0]}, [1]...).
    customdata = np.dstack([count_mat, conf_mat])
    fig.add_trace(
        go.Heatmap(
            z=mean_mat,
            x=dir_labels,
            y=ring_labels,
            coloraxis=coloraxis,
            customdata=customdata,
            hovertemplate=(
                "huong=%{x} do, vong=%{y}<br>RSRP=%{z:.1f} dBm"
                "<br>so mau (n)=%{customdata[0]:.0f}, do tin cay=%{customdata[1]:.2f}<extra></extra>"
            ),
        ),
        row=row,
        col=col,
    )


def _add_coverage_rose(fig: go.Figure, rd_row: pd.Series, cfg: CFSCDConfig, row: int, col: int, coloraxis: str):
    """Ve tung vong nhu MOT lop go.Barpolar rieng, phu khap tat ca cac
    huong - CHONG CAC LOP NAY LEN NHAU (vong trong ve truoc, vong ngoai ve
    sau, moi lop co ban kinh trong/ngoai khac nhau qua tham so base/r) se
    tao thanh CAC HINH QUAT VANH KHAN THAT SU (dang quat, dinh tai vi tri
    tram), khac voi heatmap dang luoi chi so o Panel 1.
    """
    n_rings, n_dirs = len(cfg.ring_edges_m), cfg.n_direction_sectors
    sector_width = 360.0 / n_dirs
    # Tam goc cua tung huong (sector) - vi du 12 huong moi huong rong 30
    # do thi tam cac huong la 15, 45, 75... do.
    theta_centers = [i * sector_width + sector_width / 2 for i in range(n_dirs)]
    display_edges = _ring_display_edges(cfg)

    for r in range(n_rings):
        means, counts, confs = [], [], []
        for d in range(n_dirs):
            means.append(rd_row.get(f"rd_{r * n_dirs + d}_mean", np.nan))
            counts.append(rd_row.get(f"rd_{r * n_dirs + d}_count", 0.0))
            confs.append(rd_row.get(f"rd_{r * n_dirs + d}_confidence", 0.0))
        means = np.array(means, dtype=float)
        # O nao KHONG CO mau nao (mean la NaN) thi cho VO HINH HOAN TOAN
        # (opacity=0) - thay vi ve mot canh quat "dac" voi mau khong xac
        # dinh, de tranh gay nham lan rang o do CO du lieu. O nao CO du
        # lieu nhung it mau van hien thi mot chut (toi thieu 0.08) de
        # nguoi xem biet la CO mau, chi la it, chu khong bi an hoan toan.
        opacity = [0.0 if np.isnan(m) else max(float(c), 0.08) for m, c in zip(means, confs)]

        fig.add_trace(
            go.Barpolar(
                # r + base: do day (r) va vi tri bat dau tinh tu tam (base)
                # cua lop nay - cung tao thanh mot "vanh khan" tu mep trong
                # den mep ngoai cua vong thu r.
                r=[display_edges[r + 1] - display_edges[r]] * n_dirs,
                base=[display_edges[r]] * n_dirs,
                theta=theta_centers,
                # width nho hon do rong thuc cua sector mot chut (0.92
                # lan) de co KHE HO nho giua cac canh quat, de phan biet
                # bang mat thuong.
                width=[sector_width * 0.92] * n_dirs,
                marker=dict(
                    color=means,
                    coloraxis=coloraxis,
                    opacity=opacity,
                    line=dict(width=0.5, color="white"),
                ),
                customdata=np.stack([counts, confs], axis=-1),
                hovertemplate=(
                    "vong %{base:.0f}-%{r:.0f}m them, huong~%{theta:.0f} do<br>"
                    "so mau (n)=%{customdata[0]:.0f}, do tin cay=%{customdata[1]:.2f}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row,
            col=col,
        )


def build_fingerprint_report(fp: FingerprintTable, cell_id: str, cfg: CFSCDConfig) -> str:
    """Xuat TOAN BO 5 nhom dac trung Coverage Fingerprint (Signal,
    Distance, Ring, Direction, Grid) cua MOT cell thanh mot BAO CAO VAN
    BAN de doc - day du hon nhieu so voi bang scalar (chi Signal+Distance)
    ma phan in top-N cell thuong hien thi.
    """
    scalar_row = fp.scalar.loc[cell_id].iloc[0]
    lines = [f"=== Coverage Fingerprint report: {cell_id} ===", ""]

    # --- Signal Feature: cac chi so tong quat ve chat luong tin hieu ---
    lines.append("-- Signal Feature --")
    lines.append(f"  sample_count = {int(scalar_row['sample_count'])}")
    lines.append(f"  rsrp_mean = {scalar_row['rsrp_mean']:.1f} dBm, rsrp_median = {scalar_row['rsrp_median']:.1f} dBm")
    lines.append(f"  rsrp_p10 = {scalar_row['rsrp_p10']:.1f} dBm, rsrp_p90 = {scalar_row['rsrp_p90']:.1f} dBm")
    lines.append(f"  pct_good (>= {cfg.rsrp_good_dbm:.0f} dBm) = {scalar_row['pct_good'] * 100:.1f}%, "
                 f"pct_poor (<= {cfg.rsrp_poor_dbm:.0f} dBm) = {scalar_row['pct_poor'] * 100:.1f}%")
    lines.append("")

    # --- Distance Feature: tam phu song ---
    lines.append("-- Distance Feature --")
    lines.append(f"  dist_mean = {scalar_row['dist_mean']:.0f} m")
    lines.append(f"  dist_p90 (ban kinh hieu dung / effective radius) = {scalar_row['dist_p90']:.0f} m")
    lines.append("")

    # --- Ring Feature: phan phoi RSRP theo TUNG VONG (gop tat ca huong lai) ---
    lines.append("-- Ring Feature (marginal, gop tat ca huong) --")
    ring_row = fp.ring.loc[cell_id].iloc[0]
    ring_labels = _ring_labels(cfg)
    for i, label in enumerate(ring_labels):
        mean = ring_row.get(f"ring_{i}_mean", np.nan)
        count = ring_row.get(f"ring_{i}_count", 0)
        conf = ring_row.get(f"ring_{i}_confidence", 0.0)
        # Chi in ra cac vong CO du lieu (count > 0) - vong rong khong co
        # thong tin gi de bao cao, in ra chi lam loang bao cao.
        if count > 0:
            lines.append(f"  {label:>12}: RSRP={mean:7.1f} dBm  n={int(count):4d}  do_tin_cay={conf:.2f}")
    lines.append("")

    # --- Direction Feature: phan phoi RSRP theo TUNG HUONG (gop tat ca vong lai) ---
    lines.append("-- Direction Feature (marginal, gop tat ca vong) --")
    dir_row = fp.direction.loc[cell_id].iloc[0]
    for i in range(cfg.n_direction_sectors):
        mean = dir_row.get(f"dir_{i}_mean", np.nan)
        count = dir_row.get(f"dir_{i}_count", 0)
        conf = dir_row.get(f"dir_{i}_confidence", 0.0)
        deg = int(i * 360 / cfg.n_direction_sectors)
        if count > 0:
            lines.append(f"  {deg:3d} do: RSRP={mean:7.1f} dBm  n={int(count):4d}  do_tin_cay={conf:.2f}")
    lines.append("")

    # --- Grid Feature: phan phoi RSRP theo TUNG O LUOI Descartes - chi
    # liet ke CAC O CO DU LIEU, sap xep theo so mau GIAM DAN (o nhieu mau
    # nhat len dau, de nguoi doc thay ngay nhung vi tri "trong tam" cua
    # hoat dong UE truoc). ---
    lines.append("-- Grid Feature (o luoi Descartes co dinh, chi liet ke o co du lieu) --")
    n_grid = fp.n_grid_x * fp.n_grid_y
    grid_hits = []
    if fp.grid_long is not None:
        g = fp.grid_long[fp.grid_long["cell_id"] == cell_id]
        if len(g):
            g = g[g["date"] == g["date"].iloc[0]]
        for r in g.itertuples(index=False):
            grid_hits.append((int(r.grid_id), r.mean, int(r.count), r.confidence))
    else:
        grid_row = fp.grid.loc[cell_id].iloc[0]
        for i in range(n_grid):
            count = grid_row.get(f"grid_{i}_count", 0)
            if count > 0:
                grid_hits.append((i, grid_row.get(f"grid_{i}_mean", np.nan), int(count), grid_row.get(f"grid_{i}_confidence", 0.0)))
    grid_hits.sort(key=lambda t: t[2], reverse=True)
    lines.append(f"  {len(grid_hits)}/{n_grid} o luoi co du lieu")
    for i, mean, count, conf in grid_hits:
        lines.append(f"    grid_{i}: RSRP={mean:7.1f} dBm  n={count:4d}  do_tin_cay={conf:.2f}")

    return "\n".join(lines)


def fig_cell_coverage_report(
    fp: FingerprintTable,
    geometry_df: pd.DataFrame,
    cell_id: str,
    cfg: CFSCDConfig,
) -> go.Figure:
    """Dung figure 4 panel cho MOT cell: heatmap Ring x Direction, coverage
    rose dang canh quat (do mo theo do tin cay), cac diem do thuc te, va
    heatmap Grid Feature (o luoi Descartes).

    ``geometry_df`` phai co, DOI VOI CELL NAY, cac cot ``ue_x_m``/``ue_y_m``
    (vi tri UE tuyet doi), ``site_x_m``/``site_y_m`` (vi tri tram THAT) va
    ``rsrp_dbm`` - tuc la dau ra cua
    ``loader_cell_config.attach_geometry`` / ``attach_bearing``.
    """
    if cell_id not in fp.ring_direction.index.get_level_values("cell_id"):
        raise KeyError(f"{cell_id} has no fingerprint - was it in the UE Report table passed to compute_fingerprints?")
    rd_row = fp.ring_direction.loc[cell_id].iloc[0]
    grid_row = None if fp.grid_long is not None else fp.grid.loc[cell_id].iloc[0]
    scalar_row = fp.scalar.loc[cell_id].iloc[0]
    n_samples = int(scalar_row["sample_count"])

    # Loc ra CAC DIEM DO THUC TE cua rieng cell nay, tinh toa do TUONG
    # DOI so voi tram (dx, dy) - dung lam truc x/y cho Panel 3.
    pts = geometry_df[geometry_df["cell_id"] == cell_id].copy()
    pts["dx_m"] = pts["ue_x_m"] - pts["site_x_m"]
    pts["dy_m"] = pts["ue_y_m"] - pts["site_y_m"]

    # Xac dinh KHOANG GIA TRI RSRP chung (cmin, cmax) tu CA ban do
    # Ring x Direction LAN cac diem do tho - dam bao thang mau DUNG mot
    # cach nhat quan tren TAT CA cac panel (khong de moi panel tu chuan
    # hoa rieng, gay sai lech cam nhan mau sac giua cac panel).
    mean_mat = _ring_direction_matrix(rd_row, cfg, "mean")
    all_rsrp = np.concatenate([mean_mat[~np.isnan(mean_mat)].ravel(), pts["rsrp_dbm"].dropna().to_numpy()])
    cmin, cmax = (float(np.min(all_rsrp)), float(np.max(all_rsrp))) if all_rsrp.size else (-120.0, -60.0)

    # Tao luoi 4 subplot tren CUNG MOT HANG, voi KIEU KHAC NHAU: 3 subplot
    # kieu "xy" (truc Decartes thong thuong) va 1 subplot kieu "polar"
    # (he toa do cuc, bat buoc phai dung rieng cho Barpolar).
    fig = make_subplots(
        rows=1,
        cols=4,
        specs=[[{"type": "xy"}, {"type": "polar"}, {"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Ring x Direction (luoi)",
            "Coverage rose (dang canh quat, do mo = do tin cay)",
            f"Diem do thuc te (n={n_samples})",
            f"Grid Feature (o {cfg.grid_cell_m:.0f}m, Descartes)",
        ),
        column_widths=[0.27, 0.27, 0.24, 0.22],
    )

    # --- Panel 1 + 2 ---
    _add_ring_direction_heatmap(fig, rd_row, cfg, row=1, col=1, coloraxis="coloraxis")
    _add_coverage_rose(fig, rd_row, cfg, row=1, col=2, coloraxis="coloraxis")

    # --- Panel 3: scatter cac diem do thuc te, to mau theo RSRP ---
    fig.add_trace(
        go.Scatter(
            x=pts["dx_m"],
            y=pts["dy_m"],
            mode="markers",
            marker=dict(size=5, color=pts["rsrp_dbm"], coloraxis="coloraxis", line=dict(width=0)),
            text=[f"{r:.0f} dBm" for r in pts["rsrp_dbm"]],
            hovertemplate="dx=%{x:.0f}m, dy=%{y:.0f}m<br>%{text}<extra></extra>",
            name="mau do",
        ),
        row=1,
        col=3,
    )
    # Danh dau VI TRI TRAM bang mot ngoi sao den tai goc toa do (0,0) -
    # vi tat ca toa do pts da duoc tinh TUONG DOI so voi tram.
    fig.add_trace(
        go.Scatter(
            x=[0], y=[0], mode="markers", marker=dict(size=14, color="black", symbol="star"),
            name="vi tri tram (site)", hoverinfo="name",
        ),
        row=1,
        col=3,
    )

    # Neu co thong tin azimuth cau hinh, ve THEM mot duong net dut tu tam
    # ra theo DUNG huong azimuth do - de doi chieu truc quan giua "huong
    # anten theo cau hinh" voi "hinh dang vung phu thuc do duoc".
    az = geometry_df.loc[geometry_df["cell_id"] == cell_id, "azimuth_deg"]
    if not az.empty and pd.notna(az.iloc[0]):
        az_val = float(az.iloc[0])
        r_line = max(float(pts["dx_m"].abs().max()) if len(pts) else 0.0, float(pts["dy_m"].abs().max()) if len(pts) else 0.0, 50.0)
        az_rad = np.radians(az_val)
        fig.add_trace(
            go.Scatter(
                x=[0, r_line * np.sin(az_rad)],
                y=[0, r_line * np.cos(az_rad)],
                mode="lines",
                line=dict(color="black", dash="dash", width=2),
                name=f"azimuth cau hinh ({az_val:.0f} do)",
            ),
            row=1,
            col=3,
        )

    # --- Panel 4: heatmap Grid Feature (o luoi Descartes co dinh) ---
    grid_mean = _grid_matrix(grid_row, fp, "mean", cell_id)
    grid_count = _grid_matrix(grid_row, fp, "count", cell_id)
    grid_conf = _grid_matrix(grid_row, fp, "confidence", cell_id)
    gx_centers = _grid_axis_centers(cfg, fp.n_grid_x)
    gy_centers = _grid_axis_centers(cfg, fp.n_grid_y)
    fig.add_trace(
        go.Heatmap(
            # .T (chuyen vi): grid_mean co dang (n_grid_x, n_grid_y) nhung
            # go.Heatmap doi z co dang (hang=y, cot=x), nen can chuyen vi
            # de truc x/y hien thi dung chieu voi gx_centers/gy_centers.
            z=grid_mean.T,
            x=gx_centers,
            y=gy_centers,
            coloraxis="coloraxis",
            customdata=np.stack([grid_count.T, grid_conf.T], axis=-1),
            hovertemplate="dx=%{x:.0f}m, dy=%{y:.0f}m<br>RSRP=%{z:.1f} dBm<br>n=%{customdata[0]:.0f}, do_tin_cay=%{customdata[1]:.2f}<extra></extra>",
            name="grid feature",
        ),
        row=1,
        col=4,
    )
    # Danh dau vi tri tram (0,0) tren Panel 4 tuong tu Panel 3, nhung AN
    # KHOI CHU THICH (showlegend=False) va khong hien tooltip rieng
    # (hoverinfo="skip") de khong lam roi panel nay (da co chu thich o
    # Panel 3 roi).
    fig.add_trace(
        go.Scatter(
            x=[0], y=[0], mode="markers", marker=dict(size=10, color="black", symbol="star"),
            showlegend=False, hoverinfo="skip",
        ),
        row=1,
        col=4,
    )

    fig.update_xaxes(title_text="Huong (do)", row=1, col=1)
    fig.update_yaxes(title_text="Vong ban kinh", row=1, col=1)
    fig.update_xaxes(title_text="Dong Tay (m)", row=1, col=3)
    # scaleanchor="x3", scaleratio=1: khoa ty le truc x/y BANG NHAU (1 met
    # tren truc x = 1 met tren truc y) - neu khong lam vay, hinh dang vung
    # phu se bi "meo" khi khung hinh khong vuong, gay hieu lam ve khoang cach.
    fig.update_yaxes(title_text="Bac Nam (m)", row=1, col=3, scaleanchor="x3", scaleratio=1)
    fig.update_xaxes(title_text="Dong Tay (m)", row=1, col=4)
    fig.update_yaxes(title_text="Bac Nam (m)", row=1, col=4, scaleanchor="x4", scaleratio=1)

    # Thu hep (zoom) coverage rose ve dung vung co du lieu: tim vong chua
    # 97% tong so mau (tinh luy ke tu vong gan nhat ra xa), roi cong them
    # 1-2 vong de co khoang dem - tranh truong hop CHI mot vai mau "lac"
    # (outlier) o vong RAT XA lam toan bo bieu do bi thu nho lai, don het
    # noi dung chinh ve giua man hinh.
    count_mat = _ring_direction_matrix(rd_row, cfg, "count")
    ring_totals = np.nan_to_num(np.nansum(count_mat, axis=1))
    display_edges = _ring_display_edges(cfg)
    total = ring_totals.sum()
    if total > 0:
        cum_frac = np.cumsum(ring_totals) / total
        cutoff_ring = int(np.searchsorted(cum_frac, 0.97))
    else:
        cutoff_ring = 0
    max_r = display_edges[min(cutoff_ring + 2, len(display_edges) - 1)]

    fig.update_layout(
        title=f"Cell {cell_id}: Coverage Fingerprint tu du lieu Mentor thuc te",
        template="plotly_white",
        height=560,
        width=2050,
        # coloraxis CHUNG cho CA 4 panel - cung mau xanh/vang/do mang
        # CUNG MOT y nghia RSRP o moi noi tren trang.
        coloraxis=dict(colorscale="RdYlGn", cmin=cmin, cmax=cmax, colorbar=dict(title="RSRP dBm", x=1.06)),
        polar=dict(
            radialaxis=dict(title="m", range=[0, max_r]),
            # direction="clockwise", rotation=90: dat goc 0 do o PHIA TREN
            # (huong Bac) va tang DAN THEO CHIEU KIM DONG HO - dung quy
            # uoc goc phuong vi (compass bearing) cua nganh vien thong,
            # khac voi mac dinh cua Plotly (0 do o phia phai, nguoc chieu
            # kim dong ho, theo quy uoc toan hoc).
            angularaxis=dict(direction="clockwise", rotation=90, tickmode="array", tickvals=list(range(0, 360, 30))),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.86),
        margin=dict(t=90, b=100),
    )
    return fig
