"""Coverage Fingerprint cho du lieu Mentor that (nhom cai tien B).

* B2 - Tach lop: ``serving`` (cell dang phuc vu: ACTIVE + SECONDARY hop le -
  vung ma cell THUC SU phuc vu nguoi dung) va ``radio`` (them CANDIDATE -
  vung ma tin hieu cell con DO THAY DUOC, ke ca khi la neighbor). Hai lop
  tra loi hai cau hoi khac nhau va KHONG duoc tron khi phat hien bien dong:
  mau CANDIDATE chi duoc UE bao cao khi gan bang cell phuc vu (chenh trung
  vi -3 dB), nen lech ve vung bien.
* B4 - Lop ``serving_outdoor``: chi Location Profile ngoai troi (~85% thoi
  gian) - dinh vi tot hon va khong bi suy hao xuyen tuong 10-20 dB lam nhieu.
* B5 - Dac trung vat ly moi cell: duong suy hao RSRP = A - 10 n log10(d)
  (RSRP tai 100 m va so mu suy hao n), huong phuc vu uoc luong va do lech so
  voi azimuth khai bao.
* B6 - Dac trung uplink/trai nghiem: CQI, PUSCH SINR, ty le gioi han cong
  suat UL, so drop - theo cell va theo o Ring x Direction.

Moi thong ke dung trong so thoi gian (B1) qua ``config.real_data_config``.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .config import CFSCDConfig
from .features import FingerprintTable, _bin_ue_reports, compute_fingerprints
from .mentor_log import OUTDOOR_PROFILES

LAYERS = {
    "serving": {"roles": ("ACTIVE", "SECONDARY"), "outdoor_only": False},
    "serving_outdoor": {"roles": ("ACTIVE", "SECONDARY"), "outdoor_only": True},
    "radio": {"roles": ("ACTIVE", "SECONDARY", "CANDIDATE"), "outdoor_only": False},
}


def select_layer(ue: pd.DataFrame, layer: str, profiles: Iterable[str] = OUTDOOR_PROFILES) -> pd.DataFrame:
    spec = LAYERS[layer]
    mask = ue["active_status"].astype(str).isin(spec["roles"])
    if spec["outdoor_only"]:
        mask &= ue["location_profile"].astype(str).isin(list(profiles))
    return ue[mask]


def build_fingerprint_layers(
    ue: pd.DataFrame, cfg: CFSCDConfig, layers: Iterable[str] = ("serving", "serving_outdoor", "radio")
) -> Dict[str, FingerprintTable]:
    """Dung Coverage Fingerprint rieng cho tung lop (B2/B4).

    ``ue``: phep do da lam sach (mentor_log) va da co ``distance_m``/
    ``bearing_deg`` (``loader_cell_config.attach_geometry``).
    """
    out = {}
    for name in layers:
        sub = select_layer(ue, name)
        if len(sub):
            out[name] = compute_fingerprints(sub, cfg)
    return out


# --------------------------------------------------------------------------
# B5 - Dac trung vat ly
# --------------------------------------------------------------------------
def _weights(df: pd.DataFrame, cfg: CFSCDConfig, cap: Optional[float]) -> np.ndarray:
    if cfg.weight_col and cfg.weight_col in df.columns:
        w = pd.to_numeric(df[cfg.weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        return (w.clip(upper=cap) if cap else w).to_numpy(float)
    return np.ones(len(df))


def attach_ta_distance(power: pd.DataFrame, kpi: pd.DataFrame, tolerance_ms: int = 5000) -> pd.DataFrame:
    """Gan khoang cach TA (``ta_distance_m`` = Calibrated Distance cua ban tin
    DISTANCE gan nhat trong cung cuoc goi va cung cell, lech <= 5 s) cho cac
    phep do ACTIVE. Chi cell phuc vu co ban tin DISTANCE.

    Kiem chung tren log 1 gio HCM: khoang cach tinh tu toa do Mentor gan nhu
    khong tuong quan voi khoang cach TA (r = 0,06); RSRP giam theo TA ro hon
    (R2 0,065 so voi 0,003). Vi vay duong suy hao (B5) dung TA."""
    act = power[power["active_status"].astype(str) == "ACTIVE"].copy()
    act["cell_id"] = act["cell_id"].astype(str)
    dist = kpi[kpi["record_type"].astype(str) == "DISTANCE"][["call_index", "timestamp", "cell_id", "value0"]].copy()
    dist["cell_id"] = dist["cell_id"].astype(str)
    dist = dist.rename(columns={"value0": "ta_distance_m"}).dropna(subset=["ta_distance_m"])
    act["call_index"] = act["call_index"].astype("int64")
    dist["call_index"] = dist["call_index"].astype("int64")
    act = act.sort_values("timestamp")
    dist = dist.sort_values("timestamp")
    out = pd.merge_asof(act, dist, on="timestamp", by=["call_index", "cell_id"], direction="nearest",
                        tolerance=pd.Timedelta(milliseconds=tolerance_ms))
    return out


def geolocation_quality(ue_ta: pd.DataFrame) -> pd.DataFrame:
    """Do lech giua khoang cach tinh tu toa do Mentor (``distance_m``) va
    khoang cach TA (``ta_distance_m``) cho moi (cell, ngay): trung vi |lech|
    va he so tuong quan. Cell co tuong quan thap / lech lon thi Ring va Grid
    dua tren toa do khong dang tin."""
    d = ue_ta.dropna(subset=["ta_distance_m", "distance_m"]).copy()
    d["cell_id"] = d["cell_id"].astype(str)
    d["abs_err"] = (d["distance_m"] - d["ta_distance_m"]).abs()
    g = d.groupby(["cell_id", "date"])
    out = g.agg(geo_ta_n=("abs_err", "size"), geo_ta_abs_err_median_m=("abs_err", "median"))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["geo_ta_corr"] = g.apply(lambda x: x["distance_m"].corr(x["ta_distance_m"]) if len(x) > 5 else np.nan)
    return out


def pathloss_fit(
    ue: pd.DataFrame, cfg: CFSCDConfig, cap: Optional[float] = None,
    min_distance_m: float = 50.0, max_distance_m: float = 1500.0, min_calls: int = 20,
    distance_col: str = "distance_m",
) -> pd.DataFrame:
    """Hoi quy co trong so RSRP = A + B log10(d / 100 m) cho moi (cell, ngay).

    Tra ve ``rsrp_at_100m_dbm`` (= A: muc thu tai 100 m, giam khi cong suat/
    feeder/RRU suy giam), ``pathloss_exponent`` (n = -B/10: do doc suy hao;
    tang khi tilt cup hon hoac moi truong bi che chan them), ``pathloss_r2``
    va so cuoc goi dung de fit. Cell co it hon ``min_calls`` cuoc goi bi bo.
    """
    d = ue[ue[distance_col].between(min_distance_m, max_distance_m)]
    if d.empty:
        return pd.DataFrame(columns=["rsrp_at_100m_dbm", "pathloss_exponent", "pathloss_r2", "pathloss_n_calls"])
    w = _weights(d, cfg, cap)
    x = np.log10(d[distance_col].to_numpy(float) / 100.0)
    y = d["rsrp_dbm"].to_numpy(float)
    t = pd.DataFrame({"cell_id": d["cell_id"].astype(str).to_numpy(), "date": d["date"].to_numpy(),
                      "w": w, "wx": w * x, "wy": w * y, "wxx": w * x * x, "wxy": w * x * y, "wyy": w * y * y})
    g = t.groupby(["cell_id", "date"]).sum()
    sw = g["w"].where(g["w"] > 0)
    mx, my = g["wx"] / sw, g["wy"] / sw
    sxx = g["wxx"] / sw - mx**2
    sxy = g["wxy"] / sw - mx * my
    syy = g["wyy"] / sw - my**2
    b = sxy / sxx.where(sxx > 1e-9)
    a = my - b * mx
    out = pd.DataFrame(index=g.index)
    out["rsrp_at_100m_dbm"] = a
    out["pathloss_exponent"] = -b / 10.0
    out["pathloss_r2"] = (sxy**2) / (sxx * syy).where((sxx * syy) > 1e-12)
    if cfg.calls_col and cfg.calls_col in d.columns:
        out["pathloss_n_calls"] = d.assign(cell_id=d["cell_id"].astype(str)).groupby(
            ["cell_id", "date"])[cfg.calls_col].nunique()
        out = out[out["pathloss_n_calls"] >= min_calls]
    return out


def serving_direction(
    ue: pd.DataFrame, min_distance_m: float = 100.0, max_distance_m: float = 1500.0, min_calls: int = 30,
) -> pd.DataFrame:
    """Huong phuc vu uoc luong cho moi (cell, ngay) tu phep do ACTIVE: trung
    binh vong cua vecto don vi tung cuoc goi (xem ``azimuth_audit``).
    ``est_azimuth_deg``, ``direction_R`` (do tap trung 0..1), so cuoc goi."""
    sel = (ue["active_status"].astype(str) == "ACTIVE") & ue["distance_m"].between(min_distance_m, max_distance_m)
    d = ue.loc[sel & ue["bearing_deg"].notna(), ["cell_id", "date", "call_index", "bearing_deg"]].copy()
    d["cell_id"] = d["cell_id"].astype(str)
    rad = np.radians(d["bearing_deg"].to_numpy(float))
    d["s"], d["c"] = np.sin(rad), np.cos(rad)
    per_call = d.groupby(["cell_id", "date", "call_index"])[["s", "c"]].mean()
    norm = np.hypot(per_call["s"], per_call["c"]).replace(0, np.nan)
    per_call = per_call.div(norm, axis=0).dropna()
    g = per_call.groupby(level=["cell_id", "date"])
    out = g.agg(direction_n_calls=("s", "size"), s=("s", "mean"), c=("c", "mean"))
    out = out[out["direction_n_calls"] >= min_calls]
    out["direction_R"] = np.hypot(out["s"], out["c"])
    out["est_azimuth_deg"] = np.degrees(np.arctan2(out["s"], out["c"])) % 360.0
    return out.drop(columns=["s", "c"])


def physical_features(
    ue_serving_outdoor: pd.DataFrame, cfg: CFSCDConfig, cell_config: Optional[pd.DataFrame] = None,
    cap: Optional[float] = None, ue_with_ta: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """B5: gop fit suy hao + huong phuc vu (+ do lech so voi azimuth khai
    bao neu co ``cell_config``) thanh mot bang theo (cell_id, date).

    Nen truyen lop ``serving_outdoor`` da BO diem hut (vi tri o diem hut
    khong tin duoc nen phuong vi/khoang cach sai)."""
    if ue_with_ta is not None:
        # Duong suy hao theo khoang cach TA (tin cay hon toa do Mentor).
        pl = pathloss_fit(ue_with_ta.dropna(subset=["ta_distance_m"]), cfg, cap, distance_col="ta_distance_m")
        gq = geolocation_quality(ue_with_ta)
    else:
        pl = pathloss_fit(ue_serving_outdoor, cfg, cap)
        gq = None
    sd = serving_direction(ue_serving_outdoor)
    out = pl.join(sd, how="outer")
    if gq is not None:
        out = out.join(gq, how="left")
    if cell_config is not None and "azimuth_deg" in cell_config:
        az = cell_config.drop_duplicates("cell_id").set_index("cell_id")["azimuth_deg"]
        cells = out.index.get_level_values("cell_id")
        out["azimuth_cfg_deg"] = cells.map(az).to_numpy(float)
        out["azimuth_deviation_deg"] = ((out["est_azimuth_deg"] - out["azimuth_cfg_deg"] + 180.0) % 360.0) - 180.0
    return out


# --------------------------------------------------------------------------
# B6 - Dac trung uplink / trai nghiem
# --------------------------------------------------------------------------
_KPI_NAMES = {
    "CQI": "cqi",
    "PUSCH SINR": "pusch_sinr_db",
    "UL Pwr Restrict Rate": "ul_pwr_restrict_rate",
}


def _kpi_weighted(k: pd.DataFrame, keys) -> pd.DataFrame:
    """Trung binh co trong so (weight = so mau ma Mentor da gop) cua value0
    (va value1 cua PUSCH SINR) cho moi nhom ``keys`` x loai ban tin."""
    v = k[k["record_type"].astype(str).isin(list(_KPI_NAMES))].copy()
    v["record_type"] = v["record_type"].astype(str).map(_KPI_NAMES)
    v["w"] = v["weight"].fillna(1.0).clip(lower=0.0).astype(float)
    v["wv0"] = v["w"] * v["value0"].astype(float)
    v["wv1"] = v["w"] * v["value1"].astype(float)
    v["w1"] = v["w"].where(v["value1"].notna(), 0.0)
    g = v.groupby(keys + ["record_type"], observed=True)[["w", "wv0", "w1", "wv1"]].sum()
    g["mean"] = g["wv0"] / g["w"].where(g["w"] > 0)
    g["mean_v1"] = g["wv1"] / g["w1"].where(g["w1"] > 0)
    wide = g["mean"].unstack("record_type")
    wide.columns = [f"{c}_mean" for c in wide.columns]
    n = g["w"].unstack("record_type")
    n.columns = [f"{c}_n_samples" for c in n.columns]
    out = wide.join(n)
    if "pusch_sinr_db" in g.index.get_level_values("record_type"):
        v1 = g["mean_v1"].xs("pusch_sinr_db", level="record_type")
        out["pusch_value1_mean"] = v1  # nghi la Power Headroom (dai -22,5..40,5) - can xac nhan voi tai lieu Mentor
    return out


def kpi_cell_features(kpi_geom: pd.DataFrame, power_clean: pd.DataFrame) -> pd.DataFrame:
    """B6 theo cell/ngay: CQI, PUSCH SINR, Value 1 cua PUSCH SINR, ty le gioi
    han cong suat UL (trung binh co trong so so mau), so drop va so drop tren
    100 cuoc goi ma cell phuc vu."""
    k = kpi_geom.assign(cell_id=kpi_geom["cell_id"].astype(str))
    out = _kpi_weighted(k, ["cell_id", "date"])
    drops = k[k["record_type"].astype(str) == "DROP"].groupby(["cell_id", "date"]).size().rename("drop_count")
    active = power_clean[power_clean["active_status"].astype(str) == "ACTIVE"]
    calls = active.assign(cell_id=active["cell_id"].astype(str)).groupby(["cell_id", "date"])["call_index"].nunique()
    out = out.join(drops, how="outer").join(calls.rename("serving_calls"), how="left")
    out["drop_count"] = out["drop_count"].fillna(0)
    out["drop_per_100_calls"] = 100.0 * out["drop_count"] / out["serving_calls"].where(out["serving_calls"] > 0)
    return out


def kpi_bin_table(kpi_geom: pd.DataFrame, cfg: CFSCDConfig) -> pd.DataFrame:
    """B6 theo o Ring x Direction (dang dai, chi o co du lieu): cac KPI tren
    va so drop. ``kpi_geom`` can ``distance_m``/``bearing_deg`` va nen da bo
    diem hut."""
    k = kpi_geom.assign(cell_id=kpi_geom["cell_id"].astype(str))
    b = _bin_ue_reports(k, cfg)
    b = b.dropna(subset=["ring", "direction"])
    b["ring"] = b["ring"].astype(int)
    b["direction"] = b["direction"].astype(int)
    keys = ["cell_id", "date", "ring", "direction"]
    out = _kpi_weighted(b, keys)
    drops = b[b["record_type"].astype(str) == "DROP"].groupby(keys).size().rename("drop_count")
    out = out.join(drops, how="outer")
    out["drop_count"] = out["drop_count"].fillna(0).astype(int)
    out = out.reset_index()
    edges = list(cfg.ring_edges_m) + [np.inf]
    out["ring_start_m"] = [edges[r] for r in out["ring"]]
    out["direction_start_deg"] = out["direction"] * (360.0 / cfg.n_direction_sectors)
    return out
