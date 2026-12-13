"""Buoc 1-2 cua CF-SCD: Trich xuat dac trung vung phu + xay dung Coverage Fingerprint.

Module nay chuyen cac dong UE Report tho (cell_id, date, distance_m,
bearing_deg, rsrp_dbm - tuc moi dong la mot phep do RSRP cua UE tai mot
khoang cach/huong nao do so voi tram) thanh 5 nhom dac trung ma thuat toan
dinh nghia:

  * Signal Feature    - phan phoi RSRP (trung binh/trung vi/phan vi,
                        ty le mau tot/kem)
  * Distance Feature  - ban kinh hieu dung / tam phu song
  * Ring Feature      - phan phoi RSRP theo tung vong dong tam quanh tram
  * Direction Feature - phan phoi RSRP theo tung cung huong (azimuth)
  * Grid Feature      - phan phoi RSRP theo tung o luoi Descartes co dinh

Rieng Ring x Direction con duoc giu lai duoi dang MA TRAN 2 CHIEU (khong
chi 2 vector 1 chieu rieng le) vi day chinh la "ban do Coverage
Fingerprint" ma Spatial Similarity Index (buoc 4) dem ra so sanh giua cac
chu ky quan sat (hom nay vs baseline) de phat hien bien dong hinh dang
vung phu, ke ca khi gia tri trung binh toan cell khong doi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import CFSCDConfig


@dataclass
class FingerprintTable:
    """Goi toan bo ket qua trich xuat dac trung cua MOT lo UE Report.

    Moi bang (scalar/ring/direction/grid/ring_direction) co cung mot index
    (cell_id, date) - tuc moi hang ung voi MOT cell trong MOT ngay (mot chu
    ky quan sat). Day la buoc "nen du lieu" quan trong: du UE Report dau
    vao co the len toi hang trieu dong/ngay tren toan mang, sau buoc nay
    moi cell/ngay chi con DUY NHAT mot hang du lieu, giup cac buoc sau
    (baseline, detection, rca, health_score) xu ly nhanh va gon nhe.
    """

    scalar: pd.DataFrame          # index (cell_id, date) -> Signal + Distance features
    ring: pd.DataFrame            # index (cell_id, date) -> ring_{i}_mean / _density / _count / _confidence
    direction: pd.DataFrame       # index (cell_id, date) -> dir_{i}_mean / _density / _count / _confidence
    grid: pd.DataFrame            # index (cell_id, date) -> grid_{i}_mean / _density / _count / _confidence
    ring_direction: pd.DataFrame  # index (cell_id, date) -> rd_{r*n_dirs+d}_mean / _density / _count / _confidence
    n_rings: int
    n_directions: int
    n_grid_x: int
    n_grid_y: int
    # Grid dang thua (``cfg.grid_sparse``): cot cell_id, date, grid_id,
    # grid_x, grid_y, mean, density, count, confidence (+ calls, weight_sum).
    # Khi co bang nay, ``grid`` la bang rong RONG (khong co cot).
    grid_long: Optional[pd.DataFrame] = None
    # Tran trong so (giay) da ap dung khi ``cfg.weight_col`` duoc dat.
    weight_cap_s: Optional[float] = None

    def grid_matrix(self, cell_id: str, metric: str = "mean") -> np.ndarray:
        """Ma tran (n_grid_x, n_grid_y) cua mot cell (ngay dau tien co du
        lieu), doc duoc ca Grid dang rong lan dang thua."""
        mat = np.full((self.n_grid_x, self.n_grid_y), np.nan)
        if self.grid_long is not None:
            g = self.grid_long[self.grid_long["cell_id"] == cell_id]
            if len(g):
                g = g[g["date"] == g["date"].iloc[0]]
                mat[g["grid_x"].to_numpy(int), g["grid_y"].to_numpy(int)] = g[metric].to_numpy(float)
            return mat
        if cell_id not in self.grid.index.get_level_values("cell_id"):
            return mat
        row = self.grid.loc[cell_id].iloc[0]
        for i in range(self.n_grid_x * self.n_grid_y):
            col = f"grid_{i}_{metric}"
            if col in row.index:
                gx, gy = divmod(i, self.n_grid_y)
                mat[gx, gy] = row[col]
        return mat

    def full_vector(self) -> pd.DataFrame:
        """Noi tat ca cac nhom dac trung thanh MOT bang fingerprint day du.

        Ket qua la vector dac trung tong hop (Signal + Distance + Ring +
        Direction + Grid) cho moi (cell_id, date) - day chinh la "Coverage
        Fingerprint" hoan chinh cua thuat toan, dung lam dau vao cho buoc
        xay dung baseline (baseline.py) va phat hien bien dong (detection.py).
        """
        return self.scalar.join([self.ring, self.direction, self.grid], how="outer")


def _bin_ue_reports(ue: pd.DataFrame, cfg: CFSCDConfig) -> pd.DataFrame:
    """Gan nhan vong/huong/o-luoi cho tung mau do UE Report.

    ``bearing_deg`` (va moi thu tinh tu no - direction, toa do grid x/y)
    co the bi thieu (NaN) o mot so dong: du lieu Mentor thuc te mang theo
    vi tri tuyet doi cua UE nhung khong phai luc nao cung biet vi tri cua
    tram phat, nen goc phuong vi tu tram den UE chi tinh duoc khi biet vi
    tri tram (xem ``loader_mentor.py``). Nhung dong nay van duoc tinh vao
    Signal/Distance/Ring Feature (chi can distance_m la du); kieu du lieu
    Int64 "nullable" (cho phep gia tri NA) giup cac nhan bin bi NaN duoc
    groupby tu dong bo qua thay vi lam crash chuong trinh khi ep kieu int
    thong thuong (vi int thuong khong co khai niem NaN).
    """
    ue = ue.copy()
    # --- Ring Feature: chia khoang cach thanh cac vong dong tam ---
    # cfg.ring_edges_m la danh sach mep vong, vi du [0,200,500,1000,...];
    # them np.inf lam mep cuoi de vong xa nhat khong gioi han ban kinh.
    ring_bins = list(cfg.ring_edges_m) + [np.inf]
    ue["ring"] = pd.cut(
        ue["distance_m"], bins=ring_bins, labels=range(len(ring_bins) - 1), right=False
    ).astype("Int64")

    # --- Direction Feature: chia 360 do thanh cac cung bang nhau ---
    # Vi du n_direction_sectors=12 => moi cung rong 30 do, cung thu i phu
    # trach khoang [i*30, (i+1)*30) do. Phep % dam bao bearing=360 duoc
    # gop ve cung 0 (tranh loi lech chi so do sai so lam tron).
    sector_width = 360.0 / cfg.n_direction_sectors
    ue["direction"] = ((ue["bearing_deg"] // sector_width) % cfg.n_direction_sectors).astype("Int64")

    # --- Grid Feature: doi khoang cach+huong (toa do cuc) sang toa do
    # Descartes (x,y) tuong doi so voi tram, roi chia luoi o vuong co dinh ---
    x_m = ue["distance_m"] * np.sin(np.radians(ue["bearing_deg"]))
    y_m = ue["distance_m"] * np.cos(np.radians(ue["bearing_deg"]))
    n_bins = int(round(2 * cfg.grid_half_extent_m / cfg.grid_cell_m))
    # clip(0, n_bins-1): mau nam ngoai vung luoi cau hinh (grid_half_extent_m)
    # se bi "dan" ve o bien ngoai cung thay vi bi loai bo hoan toan.
    gx_raw = (x_m + cfg.grid_half_extent_m) // cfg.grid_cell_m
    gy_raw = (y_m + cfg.grid_half_extent_m) // cfg.grid_cell_m
    if cfg.grid_outside == "drop":
        # Du lieu that: mau ngoai pham vi luoi KHONG duoc dua vao Grid
        # Feature (don vao o vien se lam sai gia tri o vien).
        inside = gx_raw.between(0, n_bins - 1) & gy_raw.between(0, n_bins - 1)
        gx = gx_raw.where(inside).astype("Int64")
        gy = gy_raw.where(inside).astype("Int64")
    else:
        gx = gx_raw.clip(0, n_bins - 1).astype("Int64")
        gy = gy_raw.clip(0, n_bins - 1).astype("Int64")
    ue["grid_x"], ue["grid_y"] = gx, gy
    # grid_id: gop toa do 2 chieu (gx, gy) thanh MOT chi so nguyen duy nhat
    # (hang dau tien x n_bins + cot), de co the groupby nhu mot truc don.
    ue["grid_id"] = gx * n_bins + gy
    ue.attrs["n_grid_bins_per_axis"] = n_bins
    return ue


def _bin_stats_long(
    ue: pd.DataFrame, bin_col: str, confidence_half_count: float,
    w_col: Optional[str] = None, calls_col: Optional[str] = None,
) -> pd.DataFrame:
    """Thong ke dang DAI cho moi (cell_id, date, bin): mean, density, count,
    confidence (+ calls, weight_sum khi co).

    * Khong co ``w_col``: mean la trung binh so hoc, density = ty le so dong
      (hanh vi cu).
    * Co ``w_col`` (B1): mean = sum(w*RSRP)/sum(w), density = ty le TONG
      TRONG SO (thoi gian) cua o tren ca cell/ngay.
    * Co ``calls_col`` (B1): them cot ``calls`` = so cuoc goi khac nhau
      trong o, va do tin cay tinh theo ``calls`` thay vi so dong (cac dong
      cung mot cuoc goi khong doc lap voi nhau).
    """
    keys = ["cell_id", "date", bin_col]
    d = ue.dropna(subset=[bin_col])
    if w_col is None:
        g = d.groupby(keys, observed=True)["rsrp_dbm"]
        stats = g.agg(mean="mean", count="size").reset_index()
        weight = stats["count"].astype(float)
    else:
        tmp = d[keys].copy()
        tmp["_w"] = d[w_col].to_numpy(float)
        tmp["_wx"] = tmp["_w"] * d["rsrp_dbm"].to_numpy(float)
        g = tmp.groupby(keys, observed=True)
        stats = g.agg(count=("_w", "size"), weight_sum=("_w", "sum"), _wx=("_wx", "sum")).reset_index()
        stats["mean"] = np.where(stats["weight_sum"] > 0, stats["_wx"] / stats["weight_sum"].where(stats["weight_sum"] > 0), np.nan)
        stats = stats.drop(columns="_wx")
        weight = stats["weight_sum"]
    totals = weight.groupby([stats["cell_id"], stats["date"]], observed=True).transform("sum")
    stats["density"] = np.where(totals > 0, weight / totals.where(totals > 0), 0.0)
    if calls_col is not None and calls_col in d.columns:
        calls = d.groupby(keys, observed=True)[calls_col].nunique().rename("calls").reset_index()
        stats = stats.merge(calls, on=keys, how="left")
        basis = stats["calls"]
    else:
        basis = stats["count"]
    stats["confidence"] = basis / (basis + confidence_half_count)
    return stats


def _mean_density_table(
    ue: pd.DataFrame, bin_col: str, n_bins: int, prefix: str, confidence_half_count: float,
    w_col: Optional[str] = None, calls_col: Optional[str] = None,
) -> pd.DataFrame:
    """Xoay (pivot) thong ke (cell_id, date, bin) thanh bang rong voi cac
    cot ``{prefix}_{i}_{mean|density|count|confidence}`` (+ ``_calls`` khi
    co ``calls_col``).

    ``confidence`` nam trong (0, 1]: ``n / (n + confidence_half_count)``
    voi n la so dong (mac dinh) hoac so cuoc goi khac nhau (B1). Gia tri
    trung binh cua mot o chi co 1-2 mau KHONG dang tin bang o co 50 mau.
    """
    stats = _bin_stats_long(ue, bin_col, confidence_half_count, w_col, calls_col)
    return _pivot_bin_stats(stats, bin_col, n_bins, prefix)


def _pivot_bin_stats(stats: pd.DataFrame, bin_col: str, n_bins: int, prefix: str) -> pd.DataFrame:
    """Bang thong ke dang dai (cell_id, date, bin, mean, density, count,
    confidence[, calls]) -> bang rong ``{prefix}_{i}_{metric}``."""
    metrics = [("mean", np.nan), ("density", 0.0), ("count", 0), ("confidence", 0.0)]
    if "calls" in stats.columns:
        metrics.append(("calls", 0))
    wide_tables = []
    for metric, fill in metrics:
        wide = stats.pivot_table(index=["cell_id", "date"], columns=bin_col, values=metric, fill_value=fill, observed=True)
        wide = wide.reindex(columns=range(n_bins), fill_value=fill)
        wide.columns = [f"{prefix}_{i}_{metric}" for i in wide.columns]
        wide_tables.append(wide)
    return wide_tables[0].join(wide_tables[1:])


def _weighted_quantiles(df: pd.DataFrame, value_col: str, w_col: str, qs) -> pd.DataFrame:
    """Phan vi co trong so cho moi (cell_id, date): gia tri nho nhat ma
    tong trong so tich luy dat >= q."""
    d = df[["cell_id", "date", value_col, w_col]].dropna(subset=[value_col]).sort_values(["cell_id", "date", value_col])
    grp = d.groupby(["cell_id", "date"], observed=True)[w_col]
    frac = grp.cumsum() / grp.transform("sum")
    out = {}
    for q in qs:
        hit = d[frac.to_numpy() >= q - 1e-12]
        out[q] = hit.groupby(["cell_id", "date"], observed=True)[value_col].first()
    return pd.DataFrame(out)


def _scalar_features(ue: pd.DataFrame, cfg: CFSCDConfig, w_col: Optional[str]) -> pd.DataFrame:
    """Signal + Distance Feature cho moi (cell_id, date)."""
    if w_col is None:
        return ue.groupby(["cell_id", "date"], observed=True).agg(
            sample_count=("rsrp_dbm", "size"),          # tong so mau do trong ngay
            rsrp_mean=("rsrp_dbm", "mean"),               # RSRP trung binh
            rsrp_median=("rsrp_dbm", "median"),           # RSRP trung vi
            rsrp_p10=("rsrp_dbm", lambda s: np.percentile(s, 10)),  # phan vi 10% - nhom tin hieu kem nhat
            rsrp_p90=("rsrp_dbm", lambda s: np.percentile(s, 90)),  # phan vi 90% - nhom tin hieu tot nhat
            pct_good=("rsrp_dbm", lambda s: float((s >= cfg.rsrp_good_dbm).mean())),  # ty le mau "tot"
            pct_poor=("rsrp_dbm", lambda s: float((s <= cfg.rsrp_poor_dbm).mean())),  # ty le mau "kem"
            dist_mean=("distance_m", "mean"),             # khoang cach trung binh tu UE den tram
            dist_p90=("distance_m", lambda s: np.percentile(s, 90)),  # "ban kinh hieu dung" cua vung phu
        )
    # B1: moi chi so tinh theo THOI GIAN (trong so w) thay vi so dong:
    # pct_good = ty le thoi gian nguoi dung o vung RSRP >= nguong tot, v.v.
    d = ue[["cell_id", "date", "rsrp_dbm", "distance_m", w_col]].copy()
    d["_w"] = d[w_col].astype(float)
    d["_wx"] = d["_w"] * d["rsrp_dbm"]
    d["_wd"] = d["_w"] * d["distance_m"]
    d["_wg"] = d["_w"] * (d["rsrp_dbm"] >= cfg.rsrp_good_dbm)
    d["_wp"] = d["_w"] * (d["rsrp_dbm"] <= cfg.rsrp_poor_dbm)
    g = d.groupby(["cell_id", "date"], observed=True)
    agg = g.agg(sample_count=("_w", "size"), weight_sum_s=("_w", "sum"), _wx=("_wx", "sum"),
                _wd=("_wd", "sum"), _wg=("_wg", "sum"), _wp=("_wp", "sum"))
    ws = agg["weight_sum_s"].where(agg["weight_sum_s"] > 0)
    scalar = pd.DataFrame(index=agg.index)
    scalar["sample_count"] = agg["sample_count"]
    if cfg.calls_col is not None and cfg.calls_col in ue.columns:
        scalar["n_calls"] = ue.groupby(["cell_id", "date"], observed=True)[cfg.calls_col].nunique()
    scalar["weight_sum_s"] = agg["weight_sum_s"]
    scalar["rsrp_mean"] = agg["_wx"] / ws
    q = _weighted_quantiles(d, "rsrp_dbm", "_w", [0.1, 0.5, 0.9])
    scalar["rsrp_median"] = q[0.5]
    scalar["rsrp_p10"] = q[0.1]
    scalar["rsrp_p90"] = q[0.9]
    scalar["pct_good"] = agg["_wg"] / ws
    scalar["pct_poor"] = agg["_wp"] / ws
    scalar["dist_mean"] = agg["_wd"] / ws
    scalar["dist_p90"] = _weighted_quantiles(d, "distance_m", "_w", [0.9])[0.9]
    return scalar


def compute_fingerprints(ue_reports: pd.DataFrame, cfg: CFSCDConfig) -> FingerprintTable:
    """Ham chinh cua module: nhan bang UE Report tho, tra ve FingerprintTable.

    Day la diem vao duy nhat cua Buoc 1-2 trong pipeline (pipeline.py goi
    truc tiep ham nay). Quy trinh gom 3 giai doan:
      1. Gan nhan bin (ring/direction/grid) cho tung dong UE Report.
      2. Tinh Signal + Distance Feature (gop toan bo huong/khoang cach).
      3. Tinh Ring/Direction/Grid Feature rieng le, va Ring x Direction
         (ma tran 2 chieu dung cho Spatial Similarity Index o buoc 4).

    Voi du lieu that (``config.real_data_config``): moi thong ke duoc tinh
    theo trong so thoi gian ``cfg.weight_col`` (co tran), do tin cay theo
    so cuoc goi ``cfg.calls_col``, va Grid luu dang thua.
    """
    ue = _bin_ue_reports(ue_reports, cfg)
    n_rings = len(cfg.ring_edges_m)
    n_dirs = cfg.n_direction_sectors
    n_grid_axis = int(round(2 * cfg.grid_half_extent_m / cfg.grid_cell_m))
    n_grid = n_grid_axis * n_grid_axis

    # --- B1: trong so thoi gian co tran ---
    w_col, cap = None, None
    if cfg.weight_col is not None:
        if cfg.weight_col not in ue.columns:
            raise ValueError(f"cfg.weight_col={cfg.weight_col!r} khong co trong du lieu")
        raw_w = pd.to_numeric(ue[cfg.weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        cap = cfg.weight_cap_s
        if cap is None:
            pos = raw_w[raw_w > 0]
            cap = float(pos.quantile(cfg.weight_cap_quantile)) if len(pos) else None
        ue["_w_capped"] = raw_w.clip(upper=cap) if cap is not None else raw_w
        w_col = "_w_capped"
    calls_col = cfg.calls_col if (cfg.calls_col is not None and cfg.calls_col in ue.columns) else None

    # --- Signal Feature + Distance Feature ---
    scalar = _scalar_features(ue, cfg, w_col)

    # --- Ring Feature, Direction Feature, Grid Feature (rieng le) ---
    k = cfg.confidence_half_count
    ring = _mean_density_table(ue, "ring", n_rings, "ring", k, w_col, calls_col)
    direction = _mean_density_table(ue, "direction", n_dirs, "dir", k, w_col, calls_col)
    grid_long = None
    if cfg.grid_sparse:
        grid_long = _bin_stats_long(ue, "grid_id", k, w_col, calls_col)
        grid_long["grid_id"] = grid_long["grid_id"].astype(int)
        grid_long["grid_x"], grid_long["grid_y"] = np.divmod(grid_long["grid_id"].to_numpy(), n_grid_axis)
        grid = pd.DataFrame(index=scalar.index)
    else:
        grid = _mean_density_table(ue, "grid_id", n_grid, "grid", k, w_col, calls_col)

    # --- Ring x Direction: ma tran 2 chieu (vong x huong) ---
    # Ghep chi so vong va chi so huong thanh MOT chi so "rd" duy nhat
    # (ring * n_dirs + direction). Neu "direction" la NA (khong biet huong)
    # thi "rd" cung la NA va groupby bo qua dong do.
    ue["rd"] = ue["ring"] * n_dirs + ue["direction"]
    ring_direction = _mean_density_table(ue, "rd", n_rings * n_dirs, "rd", k, w_col, calls_col)

    return FingerprintTable(
        scalar=scalar,
        ring=ring,
        direction=direction,
        grid=grid,
        ring_direction=ring_direction,
        n_rings=n_rings,
        n_directions=n_dirs,
        n_grid_x=n_grid_axis,
        n_grid_y=n_grid_axis,
        grid_long=grid_long,
        weight_cap_s=cap,
    )
