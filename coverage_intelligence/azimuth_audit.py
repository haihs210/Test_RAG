"""Kiem tra azimuth khai bao bang huong phuc vu thuc te (cong cu phan tich,
KHONG nam trong pipeline 7 buoc).

Y tuong: voi cell macro dang hoat dong binh thuong, cac UE ma cell do PHUC
VU (vai tro ACTIVE) phan bo quanh huong bup chinh cua anten. Huong trung
binh (trung binh vong - circular mean) cua cac UE do so voi tram vi vay la
mot uoc luong cua azimuth THUC TE. Neu uoc luong lech xa azimuth khai bao,
cell do nghi bi lech huong lap dat, khai bao sai, hoac dau cheo feeder/
sector voi cell khac cung tram.

Han che can biet khi doc ket qua:
* Vung phuc vu bi "mo meo" boi vi tri cac tram lan can (best-server), nen
  ngay ca cell dung azimuth cung lech vai chuc do. Nguong canh bao vi vay
  dat rong (mac dinh 40/60 do), va bang ket qua kem phan bo do lech cua ca
  mang de doi chieu.
* Mau phu thuoc noi co nguoi dung (duong pho, khu dan cu) - phia bup chinh
  huong ra song/cong vien se it mau.
* Chi dung phep do ngoai troi, bo diem hut va chi dung cell macro; moi CUOC
  GOI dong gop mot vecto don vi (khong de cuoc goi dai ap dao).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .mentor_log import OUTDOOR_PROFILES


@dataclass
class AzimuthAuditConfig:
    min_distance_m: float = 100.0      # gan tram: phuong vi qua nhay voi sai so dinh vi
    max_distance_m: float = 1500.0
    min_calls: int = 30                # duoi nguong: "Khong du mau"
    min_concentration: float = 0.35    # do tap trung R (0..1) toi thieu de danh gia
    review_deg: float = 40.0           # |lech| >= nguong: "Can xem"
    alert_deg: float = 60.0            # |lech| >= nguong: "Lech lon"
    swap_match_deg: float = 20.0       # huong uoc luong gan azimuth cua cell khac cung tram
    min_antenna_height_m: float = 15.0 # chi cell macro
    profiles: Iterable[str] = OUTDOOR_PROFILES


def _wrap180(deg):
    return (np.asarray(deg, dtype=float) + 180.0) % 360.0 - 180.0


def estimate_serving_direction(ue: pd.DataFrame, cfg: Optional[AzimuthAuditConfig] = None) -> pd.DataFrame:
    """Uoc luong huong phuc vu cua tung cell tu cac phep do ACTIVE.

    ``ue`` can cac cot: ``cell_id, call_index, active_status, bearing_deg,
    distance_m, location_profile`` (dau ra cua ``mentor_log`` +
    ``loader_cell_config.attach_geometry``). Neu co cot ``is_hotspot`` thi
    cac dong True bi bo.
    """
    cfg = cfg or AzimuthAuditConfig()
    sel = (
        (ue["active_status"].astype(str) == "ACTIVE")
        & ue["distance_m"].between(cfg.min_distance_m, cfg.max_distance_m)
        & ue["location_profile"].astype(str).isin(list(cfg.profiles))
        & ue["bearing_deg"].notna()
    )
    if "is_hotspot" in ue:
        sel &= ~ue["is_hotspot"].astype(bool)
    d = ue.loc[sel, ["cell_id", "call_index", "bearing_deg", "distance_m"]].copy()
    d["cell_id"] = d["cell_id"].astype(str)
    rad = np.radians(d["bearing_deg"].to_numpy(dtype=float))
    d["s"], d["c"] = np.sin(rad), np.cos(rad)
    # Moi cuoc goi -> mot vecto don vi (huong trung binh cua cuoc goi do).
    per_call = d.groupby(["cell_id", "call_index"], observed=True)[["s", "c"]].mean()
    norm = np.hypot(per_call["s"], per_call["c"]).replace(0, np.nan)
    per_call = per_call.div(norm, axis=0).dropna()
    g = per_call.groupby(level="cell_id")
    out = g.agg(n_calls=("s", "size"), s=("s", "mean"), c=("c", "mean"))
    out["concentration_R"] = np.hypot(out["s"], out["c"])
    out["est_azimuth_deg"] = np.degrees(np.arctan2(out["s"], out["c"])) % 360.0
    out["n_samples"] = d.groupby("cell_id").size()
    out["median_distance_m"] = d.groupby("cell_id")["distance_m"].median()
    return out.drop(columns=["s", "c"]).reset_index()


def audit_azimuth(
    est: pd.DataFrame, cell_config: pd.DataFrame, cfg: Optional[AzimuthAuditConfig] = None
) -> pd.DataFrame:
    """So huong uoc luong voi azimuth khai bao, gan ket luan cho tung cell.

    Ket luan (cot ``ket_luan``): "Không đủ mẫu", "Phân bố tản mạn",
    "Nghi khai báo nhầm với <cell>", "Lệch lớn", "Cần xem", "Phù hợp".
    """
    cfg = cfg or AzimuthAuditConfig()
    cols = ["cell_id", "site_id", "band", "azimuth_deg", "antenna_height_m", "total_tilt_deg", "status"]
    cc = cell_config[[c for c in cols if c in cell_config.columns]].copy()
    df = est.merge(cc, on="cell_id", how="inner")
    df = df[df["azimuth_deg"].notna()]
    if "antenna_height_m" in df:
        df = df[df["antenna_height_m"].fillna(0) >= cfg.min_antenna_height_m]
    df["deviation_deg"] = _wrap180(df["est_azimuth_deg"] - df["azimuth_deg"])
    df["abs_deviation_deg"] = df["deviation_deg"].abs()

    # Nghi khai bao nham/dau cheo: huong uoc luong cua cell A gan azimuth
    # khai bao cua mot cell KHAC cung tram, cung bang tan.
    siblings = cc.dropna(subset=["azimuth_deg"])[["cell_id", "site_id", "band", "azimuth_deg"]]
    pairs = df[["cell_id", "site_id", "band", "est_azimuth_deg"]].merge(
        siblings.rename(columns={"cell_id": "other_cell", "azimuth_deg": "other_azimuth"}),
        on=["site_id", "band"],
    )
    pairs = pairs[pairs["other_cell"] != pairs["cell_id"]]
    pairs["gap"] = np.abs(_wrap180(pairs["est_azimuth_deg"] - pairs["other_azimuth"]))
    best = pairs.sort_values("gap").drop_duplicates("cell_id").set_index("cell_id")
    df["closest_other_cell"] = df["cell_id"].map(best["other_cell"])
    df["closest_other_gap_deg"] = df["cell_id"].map(best["gap"])

    def verdict(r):
        if r["n_calls"] < cfg.min_calls:
            return "Không đủ mẫu"
        if r["concentration_R"] < cfg.min_concentration:
            return "Phân bố tản mạn"
        if r["abs_deviation_deg"] >= cfg.review_deg and pd.notna(r["closest_other_gap_deg"]) \
                and r["closest_other_gap_deg"] <= cfg.swap_match_deg:
            return f"Nghi khai báo nhầm với {r['closest_other_cell']}"
        if r["abs_deviation_deg"] >= cfg.alert_deg:
            return "Lệch lớn"
        if r["abs_deviation_deg"] >= cfg.review_deg:
            return "Cần xem"
        return "Phù hợp"

    df["ket_luan"] = df.apply(verdict, axis=1)

    # Doi chieu cheo giua cac bang cung sector (vi du M11 L1800 va M51 L2100
    # cung so sector "1"): neu cac bang deu lech cung chieu thi nhieu kha
    # nang la lech vat ly cua anten dung chung (tang do tin cay); neu chi mot
    # bang lech thi nghieng ve khai bao/feeder cua rieng bang do.
    df["sector_no"] = df["cell_id"].str.extract(r"[A-Z]\d(\d)-[^-]+$", expand=False)
    judged = df[~df["ket_luan"].isin(["Không đủ mẫu", "Phân bố tản mạn"])]
    same = judged[["cell_id", "site_id", "sector_no", "deviation_deg"]].merge(
        judged[["cell_id", "site_id", "sector_no", "deviation_deg"]].rename(
            columns={"cell_id": "other", "deviation_deg": "other_dev"}),
        on=["site_id", "sector_no"],
    )
    same = same[same["cell_id"] != same["other"]]
    other_dev = same.groupby("cell_id")["other_dev"].median()
    other_cells = same.groupby("cell_id")["other"].agg(lambda s: ", ".join(sorted(s)))
    df["other_band_cells"] = df["cell_id"].map(other_cells)
    df["other_band_deviation_deg"] = df["cell_id"].map(other_dev)

    def cross_band(r):
        if pd.isna(r["other_band_deviation_deg"]) or r["ket_luan"] in ("Không đủ mẫu", "Phân bố tản mạn"):
            return ""
        both = abs(r["deviation_deg"]) >= cfg.review_deg and abs(r["other_band_deviation_deg"]) >= cfg.review_deg
        if both and np.sign(r["deviation_deg"]) == np.sign(r["other_band_deviation_deg"]):
            return "Các băng cùng sector lệch cùng chiều"
        if abs(r["deviation_deg"]) >= cfg.review_deg and abs(r["other_band_deviation_deg"]) < cfg.review_deg:
            return "Chỉ băng này lệch"
        return ""

    df["doi_chieu_bang"] = df.apply(cross_band, axis=1)

    # Tram co MOI cell khai bao azimuth = 0: nhieu kha nang chua khai bao.
    site_az = cell_config.dropna(subset=["azimuth_deg"]).groupby("site_id")["azimuth_deg"]
    all_zero = site_az.apply(lambda s: (s == 0).all() and len(s) > 1)
    df["ghi_chu"] = np.where(df["site_id"].map(all_zero).fillna(False),
                           "Mọi cell của trạm khai báo azimuth 0 – nghi chưa khai báo", "")
    order = {"Lệch lớn": 0, "Cần xem": 2, "Phù hợp": 3, "Phân bố tản mạn": 4, "Không đủ mẫu": 5}
    df["_o"] = df["ket_luan"].map(lambda v: 1 if v.startswith("Nghi") else order.get(v, 9))
    df = df.sort_values(["_o", "abs_deviation_deg"], ascending=[True, False]).drop(columns="_o")
    return df.reset_index(drop=True)
