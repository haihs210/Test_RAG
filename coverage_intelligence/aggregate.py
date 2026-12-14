"""Thong ke CONG DON (additive) cho Coverage Fingerprint - de chay du lieu
that nhieu gio/nhieu ngay ma khong phai nap ca ngay vao bo nho.

Moi file log duoc tom thanh ``PartialFingerprint``: voi moi (cell, ngay) va
moi o Ring/Direction/Ring x Direction/Grid chi giu cac dai luong CONG DUOC
(tong trong so, tong trong so x RSRP, so dong, so cuoc goi), cong voi
histogram RSRP (1 dB - RSRP cua Mentor la so nguyen dBm) va histogram khoang
cach (``dist_bin_m``). Cac partial cua nhieu file cong lai bang ``merge``,
roi ``finalize`` ra ``FingerprintTable`` giong het ``compute_fingerprints``
(che do co trong so cua du lieu that):

* trung binh, density, count, ty le tot/kem: chinh xac;
* phan vi RSRP: chinh xac (histogram 1 dB tren RSRP nguyen);
* phan vi khoang cach: sai so <= ``dist_bin_m`` (mac dinh 5 m);
* so cuoc goi: cong theo file - cuoc goi vat qua ranh gioi hai file bi
  dem hai lan (anh huong rat nho).

Tran trong so phai CO DINH giua cac file (``cfg.weight_cap_s``), neu khong
moi file se tu lay p99 cua rieng no.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from .config import CFSCDConfig
from .features import FingerprintTable, _bin_ue_reports, _pivot_bin_stats

_TABLES = ("ring", "direction", "rd", "grid")
_KEYS = ["cell_id", "date"]


@dataclass
class PartialFingerprint:
    scalar: pd.DataFrame      # cell_id, date, sample_count, n_calls, w, wx, wd, wg, wp
    bins: pd.DataFrame        # table, cell_id, date, bin, count, w, wx, calls
    rsrp_hist: pd.DataFrame   # cell_id, date, value, w
    dist_hist: pd.DataFrame   # cell_id, date, value, w
    dist_bin_m: float
    # KPI cong don (tuy chon, D1): cell_id, date, cqi_w, cqi_wv, ulr_w, ulr_wv,
    # sinr_w, sinr_wv, drop_count, serving_calls
    kpi: Optional[pd.DataFrame] = None
    # Lop radio (tuy chon, D2): cell_id, date, sample_count, w, wx - chi so tong
    radio: Optional[pd.DataFrame] = None

    def save(self, path_prefix: str) -> None:
        for name in ["scalar", "bins", "rsrp_hist", "dist_hist", "kpi", "radio"]:
            t = getattr(self, name)
            if t is not None:
                t.to_parquet(f"{path_prefix}.{name}.parquet", index=False)

    @staticmethod
    def load(path_prefix: str, dist_bin_m: float = 5.0) -> "PartialFingerprint":
        import os
        parts = {n: pd.read_parquet(f"{path_prefix}.{n}.parquet") for n in ["scalar", "bins", "rsrp_hist", "dist_hist"]}
        for n in ["kpi", "radio"]:
            f = f"{path_prefix}.{n}.parquet"
            parts[n] = pd.read_parquet(f) if os.path.exists(f) else None
        return PartialFingerprint(dist_bin_m=dist_bin_m, **parts)


_KPI_COLS = {"CQI": "cqi", "UL Pwr Restrict Rate": "ulr", "PUSCH SINR": "sinr"}


def partial_kpi(kpi: pd.DataFrame, power_clean: pd.DataFrame) -> pd.DataFrame:
    """KPI cong don theo (cell, ngay): tong trong so va tong trong so x gia tri
    cua CQI / ty le gioi han cong suat UL / PUSCH SINR, so drop, so cuoc goi
    ma cell phuc vu (ACTIVE)."""
    k = kpi.assign(cell_id=kpi["cell_id"].astype(str), record_type=kpi["record_type"].astype(str))
    out = None
    for rt, short in _KPI_COLS.items():
        v = k[k["record_type"] == rt]
        w = v["weight"].fillna(1.0).clip(lower=0.0).astype(float)
        g = pd.DataFrame({"cell_id": v["cell_id"], "date": v["date"], f"{short}_w": w,
                          f"{short}_wv": w * v["value0"].astype(float)}).groupby(_KEYS)[[f"{short}_w", f"{short}_wv"]].sum()
        out = g if out is None else out.join(g, how="outer")
    drops = k[k["record_type"] == "DROP"].groupby(_KEYS).size().rename("drop_count")
    act = power_clean[power_clean["active_status"].astype(str) == "ACTIVE"]
    calls = act.assign(cell_id=act["cell_id"].astype(str)).groupby(_KEYS)["call_index"].nunique().rename("serving_calls")
    out = out.join(drops, how="outer").join(calls, how="outer").fillna(0.0)
    return out.reset_index()


def partial_radio(ue_radio: pd.DataFrame, cfg: CFSCDConfig) -> pd.DataFrame:
    """Tong cua lop radio (phuc vu + ung vien) theo (cell, ngay): so phep do,
    tong trong so, tong trong so x RSRP - dung o RCA de phan biet cell bi
    cell lan can/tram moi "lay" vung phuc vu (lop radio van do duoc cell)."""
    r = ue_radio.assign(cell_id=ue_radio["cell_id"].astype(str))
    w = _weights(r, cfg)
    df = pd.DataFrame({"cell_id": r["cell_id"].to_numpy(), "date": r["date"].to_numpy(), "w": w,
                       "wx": w * r["rsrp_dbm"].astype(float).to_numpy()})
    g = df.groupby(_KEYS)
    return pd.DataFrame({"sample_count": g.size(), "w": g["w"].sum(), "wx": g["wx"].sum()}).reset_index()


def _weights(ue: pd.DataFrame, cfg: CFSCDConfig) -> np.ndarray:
    if cfg.weight_col is None:
        return np.ones(len(ue))
    w = pd.to_numeric(ue[cfg.weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    if cfg.weight_cap_s is not None:
        w = w.clip(upper=cfg.weight_cap_s)
    return w.to_numpy(float)


def partial_fingerprint(ue: pd.DataFrame, cfg: CFSCDConfig, dist_bin_m: float = 5.0) -> PartialFingerprint:
    """Tom tat MOT lo phep do (vi du mot file log) thanh thong ke cong don."""
    b = _bin_ue_reports(ue, cfg)
    b["cell_id"] = b["cell_id"].astype(str)
    b["_w"] = _weights(b, cfg)
    b["_wx"] = b["_w"] * b["rsrp_dbm"].astype(float)
    n_dirs = cfg.n_direction_sectors
    b["rd"] = b["ring"] * n_dirs + b["direction"]
    calls = cfg.calls_col if cfg.calls_col and cfg.calls_col in b.columns else None

    g = b.groupby(_KEYS, observed=True)
    sc = pd.DataFrame({
        "sample_count": g.size(),
        "w": g["_w"].sum(),
        "wx": g["_wx"].sum(),
        "wd": (b["_w"] * b["distance_m"]).groupby([b["cell_id"], b["date"]]).sum(),
        "wg": (b["_w"] * (b["rsrp_dbm"] >= cfg.rsrp_good_dbm)).groupby([b["cell_id"], b["date"]]).sum(),
        "wp": (b["_w"] * (b["rsrp_dbm"] <= cfg.rsrp_poor_dbm)).groupby([b["cell_id"], b["date"]]).sum(),
    })
    sc.index.names = _KEYS
    sc["n_calls"] = g[calls].nunique() if calls else sc["sample_count"]
    sc = sc.reset_index()

    parts = []
    for table in _TABLES:
        col = {"grid": "grid_id"}.get(table, table)
        d = b.dropna(subset=[col])
        if d.empty:
            continue
        gg = d.groupby(_KEYS + [col], observed=True)
        t = pd.DataFrame({"count": gg.size(), "w": gg["_w"].sum(), "wx": gg["_wx"].sum()})
        t["calls"] = gg[calls].nunique() if calls else t["count"]
        t = t.reset_index().rename(columns={col: "bin"})
        t["bin"] = t["bin"].astype("int64")
        t.insert(0, "table", table)
        parts.append(t)
    bins = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["table", "cell_id", "date", "bin", "count", "w", "wx", "calls"])

    rh = b.assign(value=b["rsrp_dbm"].round().astype(int)).groupby(_KEYS + ["value"], observed=True)["_w"].sum()
    dh = b.assign(value=(b["distance_m"] // dist_bin_m).astype(int)).groupby(_KEYS + ["value"], observed=True)["_w"].sum()
    return PartialFingerprint(
        scalar=sc,
        bins=bins,
        rsrp_hist=rh.rename("w").reset_index(),
        dist_hist=dh.rename("w").reset_index(),
        dist_bin_m=dist_bin_m,
    )


def merge(partials: Iterable[PartialFingerprint]) -> PartialFingerprint:
    """Cong nhieu partial (cac file cung ngay hoac khac ngay)."""
    partials = list(partials)
    if not partials:
        raise ValueError("khong co partial nao")
    cat = lambda name: pd.concat([getattr(p, name) for p in partials], ignore_index=True)
    sc = cat("scalar").groupby(_KEYS, as_index=False).sum(numeric_only=True)
    bins = cat("bins").groupby(["table"] + _KEYS + ["bin"], as_index=False).sum(numeric_only=True)
    rh = cat("rsrp_hist").groupby(_KEYS + ["value"], as_index=False)["w"].sum()
    dh = cat("dist_hist").groupby(_KEYS + ["value"], as_index=False)["w"].sum()

    def opt(name):
        ts = [getattr(p, name) for p in partials if getattr(p, name) is not None]
        return pd.concat(ts, ignore_index=True).groupby(_KEYS, as_index=False).sum(numeric_only=True) if ts else None

    return PartialFingerprint(sc, bins, rh, dh, partials[0].dist_bin_m, kpi=opt("kpi"), radio=opt("radio"))


def _hist_quantiles(h: pd.DataFrame, qs) -> pd.DataFrame:
    h = h.sort_values(_KEYS + ["value"])
    grp = h.groupby(_KEYS)["w"]
    frac = grp.cumsum() / grp.transform("sum")
    out = {}
    for q in qs:
        out[q] = h[frac.to_numpy() >= q - 1e-12].groupby(_KEYS)["value"].first()
    return pd.DataFrame(out)


def select_cells(p: PartialFingerprint, cell_ids) -> PartialFingerprint:
    """Partial chi gom cac cell ``cell_ids`` (de ``finalize`` theo lo cell)."""
    ids = set(map(str, cell_ids))

    def f(t):
        return None if t is None else t[t["cell_id"].astype(str).isin(ids)]

    return PartialFingerprint(f(p.scalar), f(p.bins), f(p.rsrp_hist), f(p.dist_hist), p.dist_bin_m,
                              kpi=f(p.kpi), radio=f(p.radio))


def to_float32(fp: FingerprintTable) -> FingerprintTable:
    """Ep cac bang o (direction, ring, ring_direction) ve float32 - giam mot
    nua bo nho khi chay ca mang."""
    for name in ["ring", "direction", "ring_direction"]:
        t = getattr(fp, name)
        cols = [c for c in t.columns if t[c].dtype == np.float64]
        if cols:
            setattr(fp, name, t.astype({c: np.float32 for c in cols}))
    return fp


def finalize(p: PartialFingerprint, cfg: CFSCDConfig) -> FingerprintTable:
    """Partial -> FingerprintTable (cung cot voi ``compute_fingerprints``)."""
    sc = p.scalar.set_index(_KEYS).sort_index()
    w = sc["w"].where(sc["w"] > 0)
    scalar = pd.DataFrame(index=sc.index)
    scalar["sample_count"] = sc["sample_count"]
    scalar["n_calls"] = sc["n_calls"]
    scalar["weight_sum_s"] = sc["w"]
    scalar["rsrp_mean"] = sc["wx"] / w
    rq = _hist_quantiles(p.rsrp_hist, [0.1, 0.5, 0.9])
    scalar["rsrp_median"] = rq[0.5].astype(float)
    scalar["rsrp_p10"] = rq[0.1].astype(float)
    scalar["rsrp_p90"] = rq[0.9].astype(float)
    scalar["pct_good"] = sc["wg"] / w
    scalar["pct_poor"] = sc["wp"] / w
    scalar["dist_mean"] = sc["wd"] / w
    scalar["dist_p90"] = (_hist_quantiles(p.dist_hist, [0.9])[0.9] + 0.5) * p.dist_bin_m
    if p.kpi is not None and len(p.kpi):
        kp = p.kpi.assign(cell_id=p.kpi["cell_id"].astype(str)).set_index(_KEYS).reindex(scalar.index)
        scalar["cqi_mean"] = kp["cqi_wv"] / kp["cqi_w"].where(kp["cqi_w"] > 0)
        scalar["ul_pwr_restrict_rate_mean"] = kp["ulr_wv"] / kp["ulr_w"].where(kp["ulr_w"] > 0)
        scalar["pusch_sinr_db_mean"] = kp["sinr_wv"] / kp["sinr_w"].where(kp["sinr_w"] > 0)
        scalar["serving_calls"] = kp["serving_calls"]
        scalar["drop_count"] = kp["drop_count"]
        # it cuoc goi -> ty le drop khong on dinh: de trong
        scalar["drop_per_100_calls"] = (100 * kp["drop_count"] / kp["serving_calls"]).where(kp["serving_calls"] >= 30)
    if p.radio is not None and len(p.radio):
        rd_ = p.radio.assign(cell_id=p.radio["cell_id"].astype(str)).set_index(_KEYS).reindex(scalar.index)
        scalar["radio_sample_count"] = rd_["sample_count"]
        scalar["radio_rsrp_mean"] = rd_["wx"] / rd_["w"].where(rd_["w"] > 0)

    n_rings = len(cfg.ring_edges_m)
    n_dirs = cfg.n_direction_sectors
    n_grid_axis = int(round(2 * cfg.grid_half_extent_m / cfg.grid_cell_m))
    k = cfg.confidence_half_count

    def stats(table):
        t = p.bins[p.bins["table"] == table].copy()
        if t.empty:
            return t.assign(mean=[], density=[], confidence=[], weight_sum=[])
        t["mean"] = t["wx"] / t["w"].where(t["w"] > 0)
        tot = t.groupby(_KEYS)["w"].transform("sum")
        t["density"] = np.where(tot > 0, t["w"] / tot.where(tot > 0), 0.0)
        t["confidence"] = t["calls"] / (t["calls"] + k)
        return t.rename(columns={"w": "weight_sum"})

    def wide(table, n_bins, prefix):
        t = stats(table)
        out = _pivot_bin_stats(t, "bin", n_bins, prefix) if len(t) else pd.DataFrame(index=scalar.index)
        out = out.reindex(scalar.index)
        fill = {c: 0 for c in out.columns if not c.endswith("_mean")}
        return out.fillna(fill)

    ring = wide("ring", n_rings, "ring")
    direction = wide("direction", n_dirs, "dir")
    rd = wide("rd", n_rings * n_dirs, "rd")
    g = stats("grid")
    grid_long = None
    if cfg.grid_sparse:
        grid_long = g.rename(columns={"bin": "grid_id"})[
            ["cell_id", "date", "grid_id", "count", "weight_sum", "mean", "density", "calls", "confidence"]].copy()
        grid_long["grid_x"], grid_long["grid_y"] = np.divmod(grid_long["grid_id"].to_numpy(int), n_grid_axis)
        grid = pd.DataFrame(index=scalar.index)
    else:
        grid = wide("grid", n_grid_axis * n_grid_axis, "grid")
    return FingerprintTable(
        scalar=scalar, ring=ring, direction=direction, grid=grid, ring_direction=rd,
        n_rings=n_rings, n_directions=n_dirs, n_grid_x=n_grid_axis, n_grid_y=n_grid_axis,
        grid_long=grid_long, weight_cap_s=cfg.weight_cap_s,
    )


def concat_fingerprints(fps: List[FingerprintTable]) -> FingerprintTable:
    """Noi nhieu FingerprintTable (vi du moi ngay mot bang) theo chieu thoi gian."""
    f0 = fps[0]
    cat = lambda name: pd.concat([getattr(f, name) for f in fps]).sort_index()
    gl = None
    if all(f.grid_long is not None for f in fps):
        gl = pd.concat([f.grid_long for f in fps], ignore_index=True)
    return FingerprintTable(
        scalar=cat("scalar"), ring=cat("ring"), direction=cat("direction"), grid=cat("grid"),
        ring_direction=cat("ring_direction"), n_rings=f0.n_rings, n_directions=f0.n_directions,
        n_grid_x=f0.n_grid_x, n_grid_y=f0.n_grid_y, grid_long=gl, weight_cap_s=f0.weight_cap_s,
    )
