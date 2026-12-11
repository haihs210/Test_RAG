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
    gx = ((x_m + cfg.grid_half_extent_m) // cfg.grid_cell_m).clip(0, n_bins - 1).astype("Int64")
    gy = ((y_m + cfg.grid_half_extent_m) // cfg.grid_cell_m).clip(0, n_bins - 1).astype("Int64")
    ue["grid_x"], ue["grid_y"] = gx, gy
    # grid_id: gop toa do 2 chieu (gx, gy) thanh MOT chi so nguyen duy nhat
    # (hang dau tien x n_bins + cot), de co the groupby nhu mot truc don.
    ue["grid_id"] = gx * n_bins + gy
    ue.attrs["n_grid_bins_per_axis"] = n_bins
    return ue


def _mean_density_table(
    ue: pd.DataFrame, bin_col: str, n_bins: int, prefix: str, confidence_half_count: float
) -> pd.DataFrame:
    """Xoay (pivot) du lieu (cell_id, date, bin) thanh bang rong voi 4 cot
    thong ke cho moi o: mean (RSRP trung binh), density (ty le mau), count
    (so mau tho) va confidence (do tin cay).

    ``confidence`` la trong so do tin cay, nam trong khoang (0, 1], tinh
    bang cong thuc ``count / (count + confidence_half_count)`` - dat dung
    0.5 khi so mau (count) bang ``confidence_half_count``, va tien dan ve 1
    khi so mau tang len. Y nghia: gia tri trung binh cua mot o chi co 1-2
    mau do thi KHONG DANG TIN CAY bang mot o co 50 mau do, du ca hai co the
    cho ra cung mot con so trung binh - confidence giup cac buoc sau (vi
    du ve bieu do, hoac loc du lieu) biet duoc muc do "chac chan" cua tung o.
    """
    # Gom nhom theo (cell, ngay, o/bin) va tinh 2 thong ke co ban: trung
    # binh RSRP va so luong mau (size) trong tung o.
    g = ue.groupby(["cell_id", "date", bin_col], observed=True)["rsrp_dbm"]
    stats = g.agg(mean="mean", count="size").reset_index()
    # Tong so mau cua CA CELL/NGAY (gop tat ca cac o lai) - dung lam mau so
    # de tinh ty le mau (density) cua tung o rieng le.
    totals = stats.groupby(["cell_id", "date"])["count"].transform("sum")
    stats["density"] = stats["count"] / totals
    stats["confidence"] = stats["count"] / (stats["count"] + confidence_half_count)

    # Voi moi loai thong ke (mean/density/count/confidence), xoay bang tu
    # dang "dai" (long: moi hang la 1 o) sang dang "rong" (wide: moi o
    # thanh 1 cot rieng, ten cot la "{prefix}_{chi_so_o}_{ten_thong_ke}").
    # reindex(columns=range(n_bins)) dam bao DU CA n_bins cot ke ca khi
    # mot so o khong co mau nao (se duoc dien gia tri fill mac dinh).
    wide_tables = {}
    for metric, fill in [("mean", np.nan), ("density", 0.0), ("count", 0), ("confidence", 0.0)]:
        wide = stats.pivot_table(index=["cell_id", "date"], columns=bin_col, values=metric, fill_value=fill)
        wide = wide.reindex(columns=range(n_bins), fill_value=fill)
        wide.columns = [f"{prefix}_{i}_{metric}" for i in wide.columns]
        wide_tables[metric] = wide

    return wide_tables["mean"].join([wide_tables["density"], wide_tables["count"], wide_tables["confidence"]])


def compute_fingerprints(ue_reports: pd.DataFrame, cfg: CFSCDConfig) -> FingerprintTable:
    """Ham chinh cua module: nhan bang UE Report tho, tra ve FingerprintTable.

    Day la diem vao duy nhat cua Buoc 1-2 trong pipeline (pipeline.py goi
    truc tiep ham nay). Quy trinh gom 3 giai doan:
      1. Gan nhan bin (ring/direction/grid) cho tung dong UE Report.
      2. Tinh Signal + Distance Feature (gop toan bo huong/khoang cach).
      3. Tinh Ring/Direction/Grid Feature rieng le, va Ring x Direction
         (ma tran 2 chieu dung cho Spatial Similarity Index o buoc 4).
    """
    ue = _bin_ue_reports(ue_reports, cfg)
    n_rings = len(cfg.ring_edges_m)
    n_dirs = cfg.n_direction_sectors
    n_grid_axis = int(round(2 * cfg.grid_half_extent_m / cfg.grid_cell_m))
    n_grid = n_grid_axis * n_grid_axis

    # --- Signal Feature + Distance Feature ---
    # Gop toan bo mau do cua tung (cell, ngay) lai (khong phan biet
    # vong/huong) de tinh cac chi so tong quat ve chat luong tin hieu va
    # tam phu song.
    scalar = ue.groupby(["cell_id", "date"]).agg(
        sample_count=("rsrp_dbm", "size"),          # tong so mau do trong ngay
        rsrp_mean=("rsrp_dbm", "mean"),               # RSRP trung binh
        rsrp_median=("rsrp_dbm", "median"),           # RSRP trung vi (it bi anh huong boi ngoai lai hon trung binh)
        rsrp_p10=("rsrp_dbm", lambda s: np.percentile(s, 10)),  # phan vi 10% - dai dien cho nhom tin hieu kem nhat
        rsrp_p90=("rsrp_dbm", lambda s: np.percentile(s, 90)),  # phan vi 90% - dai dien cho nhom tin hieu tot nhat
        pct_good=("rsrp_dbm", lambda s: float((s >= cfg.rsrp_good_dbm).mean())),  # ty le mau "tot"
        pct_poor=("rsrp_dbm", lambda s: float((s <= cfg.rsrp_poor_dbm).mean())),  # ty le mau "kem"
        dist_mean=("distance_m", "mean"),             # khoang cach trung binh tu UE den tram
        dist_p90=("distance_m", lambda s: np.percentile(s, 90)),  # effective radius - "ban kinh hieu dung" cua vung phu
    )

    # --- Ring Feature, Direction Feature, Grid Feature (rieng le) ---
    k = cfg.confidence_half_count
    ring = _mean_density_table(ue, "ring", n_rings, "ring", k)
    direction = _mean_density_table(ue, "direction", n_dirs, "dir", k)
    grid = _mean_density_table(ue, "grid_id", n_grid, "grid", k)

    # --- Ring x Direction: ma tran 2 chieu (vong x huong) ---
    # Ghep chi so vong va chi so huong thanh MOT chi so "rd" duy nhat
    # (ring * n_dirs + direction), tuong tu cach lam voi grid_id o tren.
    # Vi ca "ring" va "direction" deu la kieu Int64 (co the NA), neu
    # "direction" la NA (khong biet huong) thi "rd" cung tu dong thanh NA
    # va groupby se bo qua dong do (khong lam crash chuong trinh) - day la
    # ly do vi sao phai dung Int64 thay vi int thuong xuyen suot module nay.
    ue["rd"] = ue["ring"] * n_dirs + ue["direction"]  # both Int64; NA direction -> NA rd, dropped by groupby
    ring_direction = _mean_density_table(ue, "rd", n_rings * n_dirs, "rd", k)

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
    )
