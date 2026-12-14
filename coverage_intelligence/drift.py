"""Nhom E - phat hien thay doi HINH DANG dien ra TU TU (troi dan).

Baseline 14 ngay truot theo thoi gian, nen khi hinh dang vung phu doi tu tu
(anten xoay dan, vat can lon dan), baseline troi theo va SSI / cum suy giam
cuc bo (so moi ngay voi baseline) khong bao gio vuot nguong. Module nay bo
sung ba co che (bat bang ``CFSCDConfig.drift_detection`` / ``local_pool_days``):

E1 - CUSUM tren SSI: SSI thap hon muc binh thuong CUA CHINH CELL mot chut
     nhung lien tuc -> tong tich luy vuot nguong.
E2 - So voi van tay THAM CHIEU CO DO TRE: baseline cua cung cell nhung lui
     ``reference_lag_days`` ngay (mac dinh 28 = 4 tuan, cung thu trong tuan).
     Thay doi tu tu trong 4 tuan tich lai thanh khac biet lon so voi tham
     chieu: tinh SSI va cum suy giam so voi tham chieu.
E3 - Gop nhieu ngay cho bo cum: trung binh ``local_pool_days`` ngay gan nhat
     cua tung o (theo so mau) truoc khi so voi baseline -> o thua mau it nhieu
     hon, bat duoc suy giam nho hon.

Kenh "troi dan" canh bao khi >= ``drift_votes_required`` trong 3 phieu
(E1, SSI so tham chieu, cum so tham chieu) dong y; buoc xac nhan nhieu ngay
van ap dung.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .baseline import BaselineResult
from .config import CFSCDConfig
from .detection import EffectiveBaseline


def lagged_reference(own: BaselineResult, cfg: CFSCDConfig,
                     rebaseline_from: Optional[Dict[str, pd.Timestamp]] = None) -> EffectiveBaseline:
    """Tham chieu cho ngay t = baseline rieng cua cell tai ngay t - lag (tuc
    trung vi cua cua so lich su truoc ngay t - lag). Lag la boi so cua 7 ngay
    nen tham chieu cung loai ngay (thuong/cuoi tuan). Khong hop le neu ngay
    t - lag khong co du lieu hoac truoc ngay "thay doi co chu dich"."""
    lag = pd.Timedelta(days=cfg.reference_lag_days)

    def shift(df):
        d = df.reset_index()
        d["date"] = d["date"] + lag
        return d.set_index(["cell_id", "date"])

    idx = own.median.index
    med = shift(own.median).reindex(idx)
    mad = shift(own.mad).reindex(idx)
    valid = shift(own.is_valid.to_frame("v"))["v"].reindex(idx).fillna(False).astype(bool)
    if rebaseline_from:
        cid = idx.get_level_values("cell_id").astype(str)
        dts = pd.DatetimeIndex(idx.get_level_values("date"))
        start = pd.to_datetime(pd.Series(cid).map(rebaseline_from)).to_numpy()
        stale = ~pd.isna(start) & ((dts - lag).to_numpy() < start)
        valid = valid & ~stale
    source = pd.Series(np.where(valid, "ref", "none"), index=idx)
    return EffectiveBaseline(median=med, mad=mad, is_valid=valid, source=source)


def ssi_cusum(ssi: pd.Series, valid: pd.Series, cfg: CFSCDConfig) -> pd.DataFrame:
    """E1 - CUSUM mot phia tren muc giam SSI so voi muc binh thuong cua cell.

    Muc binh thuong = trung vi SSI cua cell trong [t-35, t-7) ngay (bo 7 ngay
    gan nhat de muc nay khong troi theo chinh thay doi dang tich luy), do dao
    dong = MAD x 1,4826 (san ``ssi_cusum_floor``). Moi ngay cong
    (muc binh thuong - SSI)/do dao dong - k; tong < 0 thi ve 0; canh bao khi
    tong > h.
    """
    out = pd.DataFrame(index=ssi.index, data={"ssi_cusum": np.nan, "ssi_cusum_flag": False})
    s = ssi.where(valid.reindex(ssi.index, fill_value=False))
    for _, sub in s.groupby(level=0):
        dts = pd.DatetimeIndex(sub.index.get_level_values("date"))
        order = np.argsort(dts.values)
        vals = sub.to_numpy(dtype=float)[order]
        dd = dts.values[order]
        acc = 0.0
        res = np.full(len(vals), np.nan)
        for i in range(len(vals)):
            lo = dd[i] - np.timedelta64(35, "D")
            hi = dd[i] - np.timedelta64(7, "D")
            hist = vals[(dd >= lo) & (dd < hi)]
            hist = hist[~np.isnan(hist)]
            if len(hist) < cfg.min_baseline_days or np.isnan(vals[i]):
                continue
            level = np.median(hist)
            scale = max(np.median(np.abs(hist - level)) * cfg.mad_scale, cfg.ssi_cusum_floor)
            acc = max(0.0, acc + (level - vals[i]) / scale - cfg.ssi_cusum_k)
            res[i] = acc
        out.loc[sub.index[order], "ssi_cusum"] = res
    out["ssi_cusum_flag"] = out["ssi_cusum"].fillna(0) > cfg.ssi_cusum_h
    return out


def pool_ring_direction(rd: pd.DataFrame, days: int, by_day_type: bool = False) -> pd.DataFrame:
    """E3 - gop ``days`` ngay co du lieu gan nhat cua tung o (tinh ca hom
    nay): mean theo trong so so mau, count/confidence cong don, density trung
    binh. Chi dung cho bo cum suy giam cuc bo. ``by_day_type``: chi gop cac
    ngay cung loai (thuong/cuoi tuan) de khop voi baseline theo loai ngay."""
    if days <= 1:
        return rd
    mean_cols = [c for c in rd.columns if c.endswith("_mean")]
    count_cols = [c[: -len("_mean")] + "_count" for c in mean_cols]
    dens_cols = [c[: -len("_mean")] + "_density" for c in mean_cols]
    rd = rd.sort_index()
    out = rd.copy()
    keys = [rd.index.get_level_values(0)]
    if by_day_type:
        keys.append(pd.DatetimeIndex(rd.index.get_level_values("date")).dayofweek >= 5)
    for _, sub in rd.groupby(keys):
        m = sub[mean_cols].to_numpy(float)
        c = np.nan_to_num(sub[count_cols].to_numpy(float))
        mc = np.nan_to_num(m) * c
        csum = pd.DataFrame(c).rolling(days, min_periods=1).sum().to_numpy()
        msum = pd.DataFrame(mc).rolling(days, min_periods=1).sum().to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            out.loc[sub.index, mean_cols] = np.where(csum > 0, msum / csum, np.nan)
        out.loc[sub.index, count_cols] = csum
        if set(dens_cols) <= set(rd.columns):
            out.loc[sub.index, dens_cols] = sub[dens_cols].rolling(days, min_periods=1).mean().to_numpy()
    return out
