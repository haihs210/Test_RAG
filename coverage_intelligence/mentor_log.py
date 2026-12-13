"""Doc log Mentor theo tung khoi (chunk) va lam sach du lieu truoc khi dung
Coverage Fingerprint (nhom cai tien A1, A3, A4).

Ly do co module nay
-------------------
* A1 - File log 1 gio cua Mentor co ~5,3 trieu dong x 150 cot. Doc ca file
  mot lan bang ``pd.read_csv`` (nhu ``loader_mentor.load_mentor_power_measurements``
  ban dau) lam tran bo nho tren may 8 GB. Module nay chi doc cac cot can
  thiet, theo tung khoi, va chuyen sang bang "dai" (moi dong la MOT phep do
  cua MOT cell) voi kieu du lieu gon (category, float32).
* A3 - Log tho chua nhieu phep do khong phan anh vung phu:
    - cell ten "Unidentified" (khong anh xa duoc PCI -> cell),
    - cac leg NR (``NR_PRIMARY``/``NR_SECONDARY``/``NR_CANDIDATE``) - khong
      dung cho Fingerprint LTE,
    - SECONDARY (SCell CA) co RSRQ o san -20 dB: lech trung vi -11 dB so voi
      ACTIVE trong cung ban tin, nhieu kha nang SCell chua kich hoat/gia tri
      mac dinh (SECONDARY co RSRQ hop le chi lech ~-3 dB, giu lai),
    - ban tin POWER co ``Weight`` = 0 (ban trung moc thoi gian, khong dai
      dien cho khoang thoi gian nao).
* A4 - Mentor dinh vi theo mang (khong co MDT/GPS) va co "diem hut": mot toa
  do nhan mau cua hang nghin cuoc goi (vi du 685995/1191453: 7.148 cuoc goi,
  35 cell). Khong xu ly, mot diem nhu vay se chi phoi ca mot o Ring x
  Direction. Module gan co cac diem nay va gioi han dong gop cua chung.

Y nghia cot ``Weight`` cua ban tin POWER (kiem chung tren log 1 gio): la so
GIAY ma phep do dai dien, tinh tu luc ban tin duoc ghi toi ban tin POWER ke
tiep trong cung cuoc goi (tuong quan 0,95; tong Weight moi cuoc goi ~98%
thoi luong cuoc goi). Module giu cot nay (``weight_s``) de cac buoc sau co the
dung lam trong so thoi gian.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .loader_mentor import _derive_site_id

# Cot o muc ban tin (khong phu thuoc slot). Cot nao khong co trong file se
# duoc bo qua (file test nho, hoac ban xuat Mentor khac cau hinh).
_RECORD_COLUMNS = {
    "Call Index": "call_index",
    "Timestamp": "timestamp",
    "Technology": "technology",
    "Value 0": "report_type",
    "Weight": "weight_s",
    "Location Profile": "location_profile",
    "Is Static": "is_static",
    "X": "ue_x_m",
    "Y": "ue_y_m",
    "Number Of Legs": "n_legs",
}
# Cot theo tung slot i = 0..11 (slot 0 la cell dang phuc vu).
_SLOT_COLUMNS = {
    "Sector Carrier_{i}": "cell_id",
    "EC_{i}": "rsrp_dbm",
    "EC\\IO_{i}": "ecio_db",
    "ACTIVE_{i}": "active_status",
    "Color Code_{i}": "pci",
}
_NA_VALUES = ["N/A", "", "NA", "nan"]

# Thu tu cot dau ra cua ``read_mentor_power_log``.
OUTPUT_COLUMNS = [
    "call_index", "timestamp", "date", "technology", "report_type", "weight_s",
    "location_profile", "is_static", "ue_x_m", "ue_y_m", "n_legs", "slot",
    "cell_id", "site_id", "rsrp_dbm", "ecio_db", "active_status", "pci",
]

UNIDENTIFIED_CELL = "Unidentified"
OUTDOOR_PROFILES = ("Roads (Outdoor)", "Other (Outdoor)", "Subways (Outdoor)")


def _wanted_columns(max_slots: int) -> List[str]:
    cols = list(_RECORD_COLUMNS) + ["Record Type"]
    for i in range(max_slots):
        cols += [c.format(i=i) for c in _SLOT_COLUMNS]
    return cols


def _chunk_to_long(chunk: pd.DataFrame, max_slots: int) -> pd.DataFrame:
    """Chuyen mot khoi ban tin POWER (dang rong, toi 12 slot) sang dang dai."""
    rec = {}
    for src, dst in _RECORD_COLUMNS.items():
        rec[dst] = chunk[src] if src in chunk.columns else pd.Series(np.nan, index=chunk.index)

    parts = []
    for i in range(max_slots):
        cell_col = f"Sector Carrier_{i}"
        if cell_col not in chunk.columns:
            continue
        has_cell = chunk[cell_col].notna()
        if not has_cell.any():
            continue
        idx = chunk.index[has_cell]
        part = {dst: rec[dst].loc[idx].to_numpy() for dst in rec}
        for src_tpl, dst in _SLOT_COLUMNS.items():
            src = src_tpl.format(i=i)
            part[dst] = chunk.loc[idx, src].to_numpy() if src in chunk.columns else np.full(len(idx), np.nan)
        part["slot"] = np.full(len(idx), i, dtype=np.int8)
        parts.append(pd.DataFrame(part))
    if not parts:
        return pd.DataFrame(columns=list(rec) + list(_SLOT_COLUMNS.values()) + ["slot"])
    return pd.concat(parts, ignore_index=True)


# Timestamp cua Mentor la mili-giay UTC (log "11:59-13:00" co timestamp
# 04:59-05:59). Doi ve gio dia phuong (Viet Nam UTC+7) de ngay va khung gio
# dung theo gio Viet Nam (ngay bat dau luc 00:00 gio dia phuong).
UTC_OFFSET_HOURS = 7.0


def _to_local(ms) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(ms, errors="coerce"), unit="ms") + pd.Timedelta(hours=UTC_OFFSET_HOURS)


def _finalize(long: pd.DataFrame) -> pd.DataFrame:
    """Ep kieu gon cho bang dai va them cac cot dan xuat."""
    out = long
    for col in ["rsrp_dbm", "ecio_db", "weight_s", "ue_x_m", "ue_y_m", "pci", "n_legs", "is_static"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    out["call_index"] = pd.to_numeric(out["call_index"], errors="coerce").astype("Int64")
    out["timestamp"] = _to_local(out["timestamp"])
    out["date"] = out["timestamp"].dt.floor("D")
    # Value 0 cua ban tin POWER la ma loai ban tin (2001, 2005, 2006...);
    # doc vao duoi dang so thuc ("2006.0") nen chuan hoa ve chuoi so nguyen.
    rt = pd.to_numeric(out["report_type"], errors="coerce")
    out["report_type"] = rt.map(lambda v: str(int(v)) if pd.notna(v) else "NA")
    out = out.dropna(subset=["cell_id", "rsrp_dbm"])
    for col in ["cell_id", "technology", "report_type", "location_profile", "active_status"]:
        out[col] = out[col].astype("category")
    sites = {c: _derive_site_id(c) for c in out["cell_id"].cat.categories}
    out["site_id"] = out["cell_id"].map(sites).astype("category")
    return out[OUTPUT_COLUMNS].reset_index(drop=True)


KPI_RECORD_TYPES = ("CQI", "PUSCH SINR", "UL Pwr Restrict Rate", "DROP", "DISTANCE")
KPI_COLUMNS = [
    "call_index", "timestamp", "date", "record_type", "cell_id", "value0", "value1",
    "weight", "ue_x_m", "ue_y_m", "location_profile", "is_static",
]


def _chunk_kpi(chunk: pd.DataFrame) -> pd.DataFrame:
    """Ban tin KPI (CQI, PUSCH SINR, UL Pwr Restrict Rate, DROP, DISTANCE)
    cua cell phuc vu (slot 0). ``weight`` cua cac ban tin nay la SO MAU da
    gop (khong phai giay nhu POWER), ``value0`` la gia tri trung binh. Voi
    DISTANCE, ``value0`` la ``Calibrated Distance_0`` (khoang cach theo TA da
    hieu chinh, met) va ``value1`` la ``Raw Distance_0`` (boi so 78,12 m)."""
    k = chunk[chunk["Record Type"].isin(KPI_RECORD_TYPES)]

    def _col(name):
        return k[name] if name in k.columns else pd.Series(np.nan, index=k.index)

    out = pd.DataFrame({
        "call_index": pd.to_numeric(_col("Call Index"), errors="coerce"),
        "timestamp": _to_local(_col("Timestamp")),
        "record_type": k["Record Type"],
        "cell_id": _col("Sector Carrier_0"),
        "value0": pd.to_numeric(_col("Value 0"), errors="coerce").astype("float32"),
        "value1": pd.to_numeric(_col("Value 1"), errors="coerce").astype("float32"),
        "weight": pd.to_numeric(_col("Weight"), errors="coerce").astype("float32"),
        "ue_x_m": pd.to_numeric(_col("X"), errors="coerce").astype("float32"),
        "ue_y_m": pd.to_numeric(_col("Y"), errors="coerce").astype("float32"),
        "location_profile": _col("Location Profile"),
        "is_static": pd.to_numeric(_col("Is Static"), errors="coerce").astype("float32"),
    })
    is_dist = (k["Record Type"] == "DISTANCE").to_numpy()
    if is_dist.any():
        out.loc[is_dist, "value0"] = pd.to_numeric(_col("Calibrated Distance_0"), errors="coerce").to_numpy("float32")[is_dist]
        out.loc[is_dist, "value1"] = pd.to_numeric(_col("Raw Distance_0"), errors="coerce").to_numpy("float32")[is_dist]
    out["date"] = out["timestamp"].dt.floor("D")
    out = out.dropna(subset=["cell_id"])
    for col in ["record_type", "cell_id", "location_profile"]:
        out[col] = out[col].astype("category")
    return out[KPI_COLUMNS]


def read_mentor_log(
    path: str,
    chunksize: int = 250_000,
    max_slots: int = 12,
    with_kpi: bool = True,
    progress: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Doc log Mentor MOT LAN, tra ve ``(power, kpi)``.

    ``power`` giong ``read_mentor_power_log``. ``kpi`` (B6, None neu
    ``with_kpi=False``) gom cac ban tin CQI, PUSCH SINR, UL Pwr Restrict Rate
    va DROP cua cell phuc vu, kem toa do UE - dung de tinh dac trung uplink
    va trai nghiem theo o.
    """
    wanted = set(_wanted_columns(max_slots)) | {"Value 1", "Calibrated Distance_0", "Raw Distance_0"}
    reader = pd.read_csv(
        path,
        sep="\t",
        usecols=lambda c: c in wanted,
        dtype=str,
        na_values=_NA_VALUES,
        keep_default_na=False,
        chunksize=chunksize,
    )
    parts, kparts = [], []
    for n, chunk in enumerate(reader):
        power = chunk[chunk["Record Type"] == "POWER"]
        if len(power):
            parts.append(_finalize(_chunk_to_long(power, max_slots)))
        if with_kpi:
            kp = _chunk_kpi(chunk)
            if len(kp):
                kparts.append(kp)
        if progress:
            print(f"      chunk {n + 1}: {sum(len(p) for p in parts):,} phep do", flush=True)
    if parts:
        out = pd.concat(parts, ignore_index=True)
        for col in ["cell_id", "site_id", "technology", "report_type", "location_profile", "active_status"]:
            out[col] = out[col].astype("category")
    else:
        out = pd.DataFrame(columns=OUTPUT_COLUMNS)
    kpi = None
    if with_kpi:
        if kparts:
            kpi = pd.concat(kparts, ignore_index=True)
            for col in ["record_type", "cell_id", "location_profile"]:
                kpi[col] = kpi[col].astype("category")
        else:
            kpi = pd.DataFrame(columns=KPI_COLUMNS)
    return out, kpi


def read_mentor_power_log(
    path: str,
    chunksize: int = 250_000,
    max_slots: int = 12,
    progress: bool = False,
) -> pd.DataFrame:
    """Doc toan bo ban tin POWER cua mot file log Mentor (``.txt`` hoac
    ``.txt.gz``, tab-separated) thanh bang dai: moi dong la MOT phep do cua
    MOT cell (slot 0 la cell phuc vu, slot 1..11 la SECONDARY/CANDIDATE/NR).

    Chi doc cac cot can thiet va xu ly theo khoi ``chunksize`` dong, nen bo
    nho dinh chi phu thuoc kich thuoc khoi va kich thuoc ket qua (log 1 gio,
    5,5 trieu phep do: khoang 1 GB RAM). Chua lam sach gi - dung
    ``clean_measurements`` de ap dung cac quy tac A3.
    """
    power, _ = read_mentor_log(path, chunksize=chunksize, max_slots=max_slots, with_kpi=False, progress=progress)
    return power


# --------------------------------------------------------------------------
# A3 - Quy tac lam sach
# --------------------------------------------------------------------------
@dataclass
class CleaningRules:
    """Cac quy tac lam sach (A3). Moi quy tac co the tat rieng."""

    drop_unidentified: bool = True
    drop_nr: bool = True
    # SECONDARY co RSRQ <= nguong nay bi loai (None = khong ap dung).
    secondary_rsrq_floor_db: Optional[float] = -19.5
    drop_zero_weight: bool = True
    # Chi giu cac vai tro nay sau khi loai NR (None = giu moi vai tro).
    keep_roles: Optional[Tuple[str, ...]] = ("ACTIVE", "SECONDARY", "CANDIDATE")


def clean_measurements(
    m: pd.DataFrame, rules: Optional[CleaningRules] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ap dung cac quy tac A3 lan luot, tra ve ``(bang_sach, bao_cao)``.

    ``bao_cao`` co mot dong cho moi quy tac: so phep do bi loai, ty le so voi
    dau vao, va so phep do con lai sau quy tac do - de dua vao bao cao chat
    luong du lieu.
    """
    rules = rules or CleaningRules()
    total = len(m)
    keep = pd.Series(True, index=m.index)
    status = m["active_status"].astype(str)
    rows = []

    def _apply(name: str, drop_mask: pd.Series):
        nonlocal keep
        newly = drop_mask & keep
        keep &= ~drop_mask
        rows.append({"quy_tac": name, "so_phep_do_bi_loai": int(newly.sum()),
                     "ty_le": (newly.sum() / total) if total else 0.0, "con_lai": int(keep.sum())})

    if rules.drop_zero_weight and "weight_s" in m:
        _apply("Weight = 0 (ban tin trung moc thoi gian)", m["weight_s"].fillna(1.0) <= 0)
    if rules.drop_unidentified:
        _apply("Cell 'Unidentified'", m["cell_id"].astype(str) == UNIDENTIFIED_CELL)
    if rules.drop_nr:
        _apply("Leg NR (NR_PRIMARY/SECONDARY/CANDIDATE)", status.str.startswith("NR_"))
    if rules.secondary_rsrq_floor_db is not None:
        _apply(
            f"SECONDARY co RSRQ <= {rules.secondary_rsrq_floor_db:g} dB",
            (status == "SECONDARY") & (m["ecio_db"] <= rules.secondary_rsrq_floor_db),
        )
    if rules.keep_roles is not None:
        _apply("Vai tro khac " + "/".join(rules.keep_roles), ~status.isin(rules.keep_roles))

    report = pd.DataFrame(rows, columns=["quy_tac", "so_phep_do_bi_loai", "ty_le", "con_lai"])
    out = m[keep].copy()
    for col in out.select_dtypes("category").columns:
        out[col] = out[col].cat.remove_unused_categories()
    return out.reset_index(drop=True), report


# --------------------------------------------------------------------------
# A4 - Diem hut
# --------------------------------------------------------------------------
@dataclass
class HotspotRules:
    """Quy tac nhan dien va gioi han diem hut (A4).

    * Mot toa do (X, Y) la diem hut neu co >= ``min_calls`` cuoc goi KHAC
      NHAU duoc dinh vi vao dung toa do do trong file.

    Hieu chuan tren log 1 gio HCM (21/02/2026, sau lam sach A3): 99,9% toa
    do co <= 41 cuoc goi, nen nguong 50 nam ngoai p99,9; 557 diem >= 50 cuoc
    goi chua 21,6% phep do va 95,5% la UE dung yen (cac toa do con lai:
    35,9%). Ty le phep do bi bo theo cau hinh: (50, cap 5) 16,9%;
    (50, cap 20) 10,9%; (100, cap 20) 9,2%; (200, cap 20) 6,4%.
    * ``policy``:
        - ``"flag"``: chi gan co ``is_hotspot``, khong bo phep do nao;
        - ``"cap"`` (mac dinh): voi moi cap (diem hut, cell), chi giu toi da
          ``max_calls_per_point_cell`` cuoc goi (chon ngau nhien co dinh
          ``random_state``) - giu thong tin la co mau o do nhung khong de no
          ap dao o Ring x Direction;
        - ``"drop"``: bo toan bo phep do tai diem hut.
    """

    min_calls: int = 50
    policy: str = "cap"
    max_calls_per_point_cell: int = 20
    random_state: int = 0


def flag_hotspot_points(m: pd.DataFrame, min_calls: int = 50) -> pd.DataFrame:
    """Tra ve bang cac diem hut: ``ue_x_m, ue_y_m, n_calls, n_cells, n_rows``
    sap xep giam dan theo so cuoc goi."""
    g = m.groupby(["ue_x_m", "ue_y_m"], observed=True).agg(
        n_calls=("call_index", "nunique"), n_cells=("cell_id", "nunique"), n_rows=("cell_id", "size")
    )
    hot = g[g["n_calls"] >= min_calls].sort_values("n_calls", ascending=False)
    return hot.reset_index()


def limit_hotspots(
    m: pd.DataFrame, rules: Optional[HotspotRules] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gan co ``is_hotspot`` va ap dung ``rules.policy``.

    Tra ve ``(bang_ket_qua, bang_diem_hut, tom_tat)``. ``tom_tat`` gom so
    diem hut, so phep do tai diem hut va so phep do bi bo.
    """
    rules = rules or HotspotRules()
    if rules.policy not in {"flag", "cap", "drop"}:
        raise ValueError(f"policy phai la flag/cap/drop, nhan duoc {rules.policy!r}")
    hot = flag_hotspot_points(m, rules.min_calls)
    key = pd.MultiIndex.from_frame(m[["ue_x_m", "ue_y_m"]])
    hot_key = pd.MultiIndex.from_frame(hot[["ue_x_m", "ue_y_m"]]) if len(hot) else pd.MultiIndex.from_arrays([[], []])
    is_hot = key.isin(hot_key)
    out = m.copy()
    out["is_hotspot"] = is_hot

    n_hot_rows = int(is_hot.sum())
    if rules.policy == "drop":
        out = out[~out["is_hotspot"]]
    elif rules.policy == "cap" and n_hot_rows:
        hot_rows = out[out["is_hotspot"]]
        calls = hot_rows[["ue_x_m", "ue_y_m", "cell_id", "call_index"]].drop_duplicates()
        rng = np.random.default_rng(rules.random_state)
        calls = calls.assign(_r=rng.random(len(calls)))
        calls["_rank"] = calls.groupby(["ue_x_m", "ue_y_m", "cell_id"], observed=True)["_r"].rank(method="first")
        kept_calls = calls[calls["_rank"] <= rules.max_calls_per_point_cell][["ue_x_m", "ue_y_m", "cell_id", "call_index"]]
        kept_hot = hot_rows.merge(kept_calls, on=["ue_x_m", "ue_y_m", "cell_id", "call_index"], how="inner")
        out = pd.concat([out[~out["is_hotspot"]], kept_hot], ignore_index=True)
        for col in m.select_dtypes("category").columns:
            out[col] = out[col].astype(m[col].dtype)

    summary = {
        "so_diem_hut": int(len(hot)),
        "phep_do_tai_diem_hut": n_hot_rows,
        "ty_le_phep_do_tai_diem_hut": n_hot_rows / len(m) if len(m) else 0.0,
        "phep_do_bi_bo": int(len(m) - len(out)),
        "chinh_sach": rules.policy,
    }
    return out.reset_index(drop=True), hot, summary


def outdoor_mask(m: pd.DataFrame, profiles: Iterable[str] = OUTDOOR_PROFILES) -> pd.Series:
    """Mat na cac phep do co Location Profile ngoai troi."""
    return m["location_profile"].astype(str).isin(list(profiles))


def save_measurements(m: pd.DataFrame, path: str) -> None:
    """Luu bang dai ra parquet (can ``pyarrow``) de cac lan chay sau khong
    phai doc lai file log goc."""
    try:
        m.to_parquet(path, index=False)
    except ImportError as exc:  # pragma: no cover - phu thuoc moi truong
        raise ImportError("Can cai 'pyarrow' de luu parquet: pip install pyarrow") from exc


def load_measurements(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)
