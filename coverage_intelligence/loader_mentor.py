"""Bo doc du lieu (loader) cho file xuat "power/distance" that cua Mentor.

Module nay phan tich file xuat (export) dang nhat ky su kien (event-log)
tho ma mot co so du lieu Mentor thuc te tao ra (dinh dang tab-separated,
moi dong la MOT su kien do trong mot cuoc goi: POWER, DISTANCE, CQI, PUSCH
SINR, THROUGHPUT...) thanh bang co cau truc UE Report ma phan con lai cua
pipeline (``features.compute_fingerprints`` v.v.) can.

Hai loai ban ghi (Record Type) quan trong doi voi Coverage Fingerprint:

  * ``POWER``    - mang muc thu tin hieu (``EC_0``, don vi dBm - day chinh
                   la cot "muc thu" cua cell dang phuc vu trong file xuat
                   tho) cho cell dang phuc vu (``ACTIVE_0 == "ACTIVE"``) VA
                   toi da 11 cell lan can/ung vien (``EC_1..EC_11``), cong
                   voi vi tri TUYET DOI cua UE (``X``, ``Y``, trong he toa
                   do chieu phang - don vi met, KHONG phai kinh/vi do).
  * ``DISTANCE`` - mang khoang cach da hieu chuan (met) tu UE den cell
                   dang phuc vu tai thoi diem do.

Ca hai loai ban ghi duoc ghi DOC LAP voi nhau trong cung mot cuoc goi
(``Call Index``), KHONG o cung mot moc thoi gian chinh xac, nen phai ghep
(join) theo nguyen tac "thoi gian gan nhau nhat" (nearest-timestamp) cho
tung cap (cuoc goi, cell) thay vi mot phep merge thong thuong (vi merge
thong thuong doi hoi gia tri khop CHINH XAC o cot ghep).
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

# Mau ten cell dang "co ten than thien": vi du "4G-Q01136M12-HCM" duoc
# tach thanh cong nghe="4G", ma tram="Q01136", ma sector="M12", tinh/thanh="HCM".
# "4G-Q01136M12-HCM" -> site "Q01136", sector code "M12", province "HCM"
_NAMED_CELL_RE = re.compile(r"^(?P<tech>[A-Z0-9]+)-(?P<site>[A-Za-z0-9]+?)(?P<sector>[A-Z]\d{2})-(?P<province>.+)$")
# Mau ten cell dang CGI (Cell Global Identity) - dung cho cac cell KHONG
# CO ten than thien (vi du cell cua nha mang khac, hoac chua duoc dat ten
# trong he thong): vi du "452-2-6104991-11" (452/2 la MCC/MNC Viet Nam).
# "452-2-6104991-11" -> CGI-style fallback for cells without a friendly name
_CGI_CELL_RE = re.compile(r"^(?P<mcc>\d+)-(?P<mnc>\d+)-(?P<site>\d+)-(?P<sector>\d+)$")


def _derive_site_id(cell_id: str) -> str:
    """Suy ra ma tram (site_id) tu ten cell (cell_id), bang cach bo di
    phan "ma sector" o cuoi ten - thu khop lan luot 2 mau ten o tren; neu
    ca hai mau deu khong khop (dinh dang la khac), tra ve CHINH ten cell
    do (khong co nhom nao), coi nhu moi cell la mot "tram" rieng le."""
    if not isinstance(cell_id, str):
        return "UNKNOWN"
    m = _NAMED_CELL_RE.match(cell_id)
    if m:
        return f"{m.group('tech')}-{m.group('site')}-{m.group('province')}"
    m = _CGI_CELL_RE.match(cell_id)
    if m:
        return f"{m.group('mcc')}-{m.group('mnc')}-{m.group('site')}"
    return cell_id


def load_mentor_export(path: str, max_join_gap_seconds: float = 30.0) -> pd.DataFrame:
    """Phan tich mot file xuat POWER/DISTANCE tho cua Mentor thanh bang
    UE Report (CHI lay cell dang PHUC VU - serving cell, xem
    ``load_mentor_power_measurements`` de lay ca cell lan can).

    Tra ve mot DataFrame voi cac cot tuong thich voi
    ``features.compute_fingerprints`` (``cell_id``, ``site_id``, ``date``,
    ``distance_m``, ``rsrp_dbm``) cong them cac cot phu tro de debug
    (``timestamp``, ``ue_x_m``, ``ue_y_m``, ``ecio_db``, ``technology``).

    ``bearing_deg`` (goc phuong vi) KHONG duoc tinh o day - file xuat chi
    mang vi tri TUYET DOI cua UE chu khong phai vi tri cua TUNG TRAM, nen
    khong the tinh goc phuong vi tu tram den UE neu thieu bang toa do
    tram rieng. Moi thu KHONG can bearing (Signal Feature, Distance
    Feature, va mot Grid Feature kieu Descartes xay dung truc tiep tu
    ``ue_x_m``/``ue_y_m``) van hoat dong binh thuong; xem cap nhat trong
    ``docs/algorithm_analysis.md`` / README de biet cach bo sung bang toa
    do tram va mo khoa them Ring/Direction Feature (qua
    ``loader_cell_config.py``).
    """
    raw = pd.read_csv(path, sep="\t", low_memory=False)

    # --- Trich xuat ban ghi POWER cua CELL DANG PHUC VU (ACTIVE_0 ==
    # "ACTIVE") - day la nguon RSRP (EC_0) va vi tri UE. ---
    power = raw[(raw["Record Type"] == "POWER") & (raw["ACTIVE_0"] == "ACTIVE")].copy()
    power = power[["Call Index", "Timestamp", "Technology", "Sector Carrier_0", "EC_0", "EC\\IO_0", "X", "Y"]]
    power.columns = ["call_index", "timestamp", "technology", "cell_id", "rsrp_dbm", "ecio_db", "ue_x_m", "ue_y_m"]
    power["rsrp_dbm"] = pd.to_numeric(power["rsrp_dbm"], errors="coerce")
    power["ecio_db"] = pd.to_numeric(power["ecio_db"], errors="coerce")
    power = power.dropna(subset=["rsrp_dbm"]).sort_values("timestamp")

    # --- Trich xuat ban ghi DISTANCE cua CELL DANG PHUC VU - nguon
    # khoang cach da hieu chuan. ---
    dist = raw[(raw["Record Type"] == "DISTANCE") & (raw["ACTIVE_0"] == "ACTIVE")].copy()
    dist = dist[["Call Index", "Timestamp", "Sector Carrier_0", "Calibrated Distance_0"]]
    dist.columns = ["call_index", "timestamp", "cell_id", "distance_m"]
    dist["distance_m"] = pd.to_numeric(dist["distance_m"], errors="coerce")
    dist = dist.dropna(subset=["distance_m"]).sort_values("timestamp")

    # --- Ghep POWER va DISTANCE theo TUNG CAP (cuoc goi, cell): vi 2 loai
    # ban ghi khong cung thoi diem chinh xac, dung merge_asof (ghep theo
    # moc thoi gian GAN NHAT, trong pham vi dung sai max_join_gap_seconds)
    # thay vi merge thong thuong. ---
    merged_parts = []
    for (call_index, cell_id), p_sub in power.groupby(["call_index", "cell_id"]):
        d_sub = dist[(dist["call_index"] == call_index) & (dist["cell_id"] == cell_id)]
        if d_sub.empty:
            continue
        m = pd.merge_asof(
            p_sub.sort_values("timestamp"),
            d_sub[["timestamp", "distance_m"]].sort_values("timestamp"),
            on="timestamp",
            direction="nearest",
            tolerance=int(max_join_gap_seconds * 1000),  # doi ra mili-giay, vi timestamp cua Mentor la epoch-ms
        )
        merged_parts.append(m)

    if not merged_parts:
        # Khong co cap (cuoc goi, cell) nao ghep duoc - tra ve bang RONG
        # nhung VAN DU cot, de code goi ham nay khong bi loi do thieu cot.
        return pd.DataFrame(
            columns=["cell_id", "site_id", "date", "timestamp", "distance_m", "rsrp_dbm", "ecio_db", "ue_x_m", "ue_y_m", "technology"]
        )

    out = pd.concat(merged_parts, ignore_index=True).dropna(subset=["distance_m"])
    out["site_id"] = out["cell_id"].map(_derive_site_id)
    out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms")
    out["date"] = out["timestamp"].dt.floor("D")  # quy ve dau ngay - dinh nghia "chu ky quan sat" la 1 ngay
    return out[
        ["cell_id", "site_id", "date", "timestamp", "distance_m", "rsrp_dbm", "ecio_db", "ue_x_m", "ue_y_m", "technology"]
    ].reset_index(drop=True)


def load_mentor_power_measurements(path: str, max_slots: int = 12) -> pd.DataFrame:
    """Lay TAT CA cac phep do tin hieu tu ban ghi POWER - ca cell dang
    PHUC VU (slot 0, ``ACTIVE_0 == "ACTIVE"``) VA cac cell UNG VIEN/THU
    HAI (slot 1-11, ``ACTIVE_i in {"CANDIDATE", "SECONDARY"}``).

    Moi dong POWER la MOT thoi diem do cua UE, bao cao DONG THOI toi 12
    cell - neu chi lay cell dang phuc vu (nhu ``load_mentor_export`` lam)
    thi se BO PHI khoang 10 phep do RSRP THUC khac da duoc ghi trong CUNG
    MOT dong do. Moi "slot" (cell duoc bao cao) deu dung CHUNG vi tri UE
    va moc thoi gian cua dong do, nen muc thu (EC_i) cua mot cell lan can
    la MOT MAU DO THUC SU cua chinh cell do - CHANG KEM gi muc thu (EC_0)
    cua cell dang phuc vu doi voi chinh no.

    Ham nay KHONG tra ve ``distance_m`` - chi co khoang cach cua cell dang
    PHUC VU moi duoc ghi truc tiep (qua mot ban ghi ``DISTANCE`` rieng),
    va dieu do KHONG ap dung duoc cho cac cell ung vien (chung khong co
    ban ghi DISTANCE tuong ung). Ket hop ket qua ham nay voi
    ``loader_cell_config.attach_geometry`` de TINH khoang cach/goc phuong
    vi cho MOI dong, dua tren toa do that cua tung tram.
    """
    raw = pd.read_csv(path, sep="\t", low_memory=False)
    power = raw[raw["Record Type"] == "POWER"]

    parts = []
    # Lap qua TUNG SLOT (0..max_slots-1): moi slot tuong ung mot bo 4 cot
    # (Sector Carrier_i, EC_i, EC\IO_i, ACTIVE_i) trong file xuat - "i=0"
    # la cell phuc vu, "i=1..11" la cac cell ung vien/thu hai.
    for slot in range(max_slots):
        cell_col, ec_col, ecio_col, active_col = (
            f"Sector Carrier_{slot}",
            f"EC_{slot}",
            f"EC\\IO_{slot}",
            f"ACTIVE_{slot}",
        )
        if cell_col not in power.columns:
            # File xuat khong co du cot cho slot nay (vi du thiet bi/ban
            # ghi chi ho tro it hon max_slots cell) - bo qua slot do.
            continue
        sub = power[["Call Index", "Timestamp", "Technology", "X", "Y", cell_col, ec_col, ecio_col, active_col]].copy()
        sub.columns = ["call_index", "timestamp", "technology", "ue_x_m", "ue_y_m", "cell_id", "rsrp_dbm", "ecio_db", "active_status"]
        sub["rsrp_dbm"] = pd.to_numeric(sub["rsrp_dbm"], errors="coerce")
        sub["ecio_db"] = pd.to_numeric(sub["ecio_db"], errors="coerce")
        # Loai cac dong khong co ten cell hoac khong co gia tri RSRP hop
        # le - nghia la slot nay TRONG (khong co cell nao duoc bao cao o
        # vi tri do trong dong tuong ung).
        sub = sub.dropna(subset=["cell_id", "rsrp_dbm"])
        sub["slot"] = slot
        parts.append(sub)

    if not parts:
        return pd.DataFrame(
            columns=["cell_id", "site_id", "date", "timestamp", "rsrp_dbm", "ecio_db", "ue_x_m", "ue_y_m", "technology", "active_status", "slot"]
        )

    # Noi (concat) tat ca cac slot lai thanh MOT bang dai (long format):
    # moi dong goc trong file xuat co the sinh ra TOI DA 12 dong o day
    # (mot dong cho moi slot co du lieu).
    out = pd.concat(parts, ignore_index=True)
    out["site_id"] = out["cell_id"].map(_derive_site_id)
    out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms")
    out["date"] = out["timestamp"].dt.floor("D")
    return out[
        ["cell_id", "site_id", "date", "timestamp", "rsrp_dbm", "ecio_db", "ue_x_m", "ue_y_m", "technology", "active_status", "slot"]
    ].reset_index(drop=True)


def estimate_site_positions(ue_reports: pd.DataFrame, max_distance_m: float = 60.0) -> pd.DataFrame:
    """Uoc luong vi tri tram cua tung cell BANG CACH lay vi tri UE cua
    cac mau do GAN TRAM NHAT (``distance_m`` nho) lam dai dien - vi file
    xuat khong mang toa do tram truc tiep. Day la phuong an DU PHONG khi
    KHONG CO bang cau hinh cell that (xem ``loader_cell_config.py`` de co
    toa do CHINH XAC thay vi uoc luong).

    Cac cell KHONG CO mau nao trong pham vi ``max_distance_m`` se bi bo
    qua (khong xuat hien trong ket qua) - chung don gian la SE KHONG co
    Direction Feature cho den khi duoc cung cap toa do tram that.
    """
    # Chi giu cac mau "du gan" tram (trong pham vi max_distance_m) - cang
    # gan tram thi vi tri UE cang xap xi vi tri tram.
    near = ue_reports[ue_reports["distance_m"] <= max_distance_m]
    if near.empty:
        return pd.DataFrame(columns=["cell_id", "site_x_m", "site_y_m", "n_near_samples"])
    # Dung TRUNG VI (median, khong phai trung binh) cua vi tri cac mau
    # gan nhat lam uoc luong vi tri tram - trung vi ben vung hon truoc
    # cac mau GPS/vi tri bi nhieu/sai lech.
    return (
        near.groupby("cell_id")
        .agg(site_x_m=("ue_x_m", "median"), site_y_m=("ue_y_m", "median"), n_near_samples=("ue_x_m", "size"))
        .reset_index()
    )
