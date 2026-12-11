"""Buoc 4 cua CF-SCD: Phat hien bien dong khong gian (Spatial Change Detection).

Day la buoc "nao bo" cua thuat toan: so sanh Coverage Fingerprint hien tai
cua moi cell voi baseline (duong chuan) da tinh o buoc 3, qua BA phuong
phap phat hien DOC LAP voi nhau, roi hop nhat ket qua bang co che "bo
phieu" (Ensemble Voting) - chi khi nhieu phuong phap CUNG dong y thi moi
chinh thuc phat sinh canh bao. Day la ly do giup giam manh ty le canh bao
gia so voi chi dung mot phuong phap duy nhat:

  * Rule-based Detection      - bat cac thay doi RO RANG, bien do lon ve
                                 muc tin hieu / tam phu / so luong mau
  * Spatial Similarity Index  - phat hien thay doi VE HINH DANG cua ban do
                                 Ring x Direction, ke ca khi gia tri trung
                                 binh toan cell khong doi (bien dong cuc bo)
  * Time-series Detection     - EWMA + CUSUM + kiem tra xu huong/phan du
                                 kieu STL rut gon, chuyen bat cac suy giam
                                 CHAM, keo dai qua nhieu ngay
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .baseline import BaselineResult
from .config import CFSCDConfig


@dataclass
class EffectiveBaseline:
    """Baseline "hieu luc" cuoi cung dung de so sanh - la ket qua gop giua
    baseline rieng cua cell (own) va baseline nhom peer (peer), uu tien
    dung "own" neu co du du lieu, chi roi sang "peer" khi can thiet.
    """

    median: pd.DataFrame
    mad: pd.DataFrame
    is_valid: pd.Series
    source: pd.Series  # "own" | "peer" | "none"


def merge_baselines(own: BaselineResult, peer: BaselineResult) -> EffectiveBaseline:
    """Gop baseline rieng cua cell (``own``) va baseline nhom peer
    (``peer``, cung band/tech) thanh MOT baseline "hieu luc" duy nhat de
    cac buoc phat hien ben duoi su dung.

    Quy tac uu tien: dung baseline rieng (``own``) bat cu khi nao no da
    "hop le" (is_valid=True, tuc cell da co du lich su sach); chi khi
    baseline rieng CHUA hop le (vi du mot cell moi lap dat trong kich ban
    Overshoot - can danh gia chinh xac ngay ca khi chua co lich su rieng)
    thi moi chuyen sang dung baseline nhom peer thay the. Neu ca hai deu
    khong hop le, cot "source" se ghi "none" va is_valid=False, bao hieu
    cac buoc sau khong nen phat canh bao cho (cell, ngay) do vi thieu can
    cu so sanh.
    """
    use_own = own.is_valid.reindex(own.median.index, fill_value=False)
    # .where(cond, other): giu gia tri "own" o nhung dong cond=True, thay
    # bang gia tri "peer" o nhung dong con lai.
    median = own.median.where(use_own, peer.median)
    mad = own.mad.where(use_own, peer.mad)
    is_valid = use_own | peer.is_valid.reindex(median.index, fill_value=False)
    source = pd.Series(
        np.where(use_own, "own", np.where(peer.is_valid.reindex(median.index, fill_value=False), "peer", "none")),
        index=median.index,
    )
    return EffectiveBaseline(median=median, mad=mad, is_valid=is_valid, source=source)


def rule_based_flags(scalar: pd.DataFrame, baseline: EffectiveBaseline, cfg: CFSCDConfig) -> pd.DataFrame:
    """Bo phat hien dua tren LUAT (Rule-based Detection): so sanh truc tiep
    3 chi so Signal/Distance Feature (gia tri hien tai vs baseline) voi cac
    nguong co dinh trong cfg. De hieu, de giai thich voi ky su van hanh,
    nhung chi bat duoc cac bien dong BIEN DO LON.
    """
    idx = scalar.index
    med = baseline.median.reindex(idx)
    valid = baseline.is_valid.reindex(idx, fill_value=False)

    # 1) Do sut giam RSRP trung binh so voi baseline (don vi dB, duong =
    #    tin hieu yeu di).
    rsrp_drop = med["rsrp_mean"] - scalar["rsrp_mean"]
    # 2) Ty le thay doi ban kinh hieu dung (dist_p90) so voi baseline -
    #    giu ca dau (am = co lai, duong = mo rong) de rca.py dung phan
    #    biet nguyen nhan (Tilt/cong suat vs Overshoot), va gia tri tuyet
    #    doi (khong dau) de so sanh voi nguong canh bao.
    radius_change_signed = (scalar["dist_p90"] - med["dist_p90"]) / med["dist_p90"].replace(0, np.nan)
    radius_change = radius_change_signed.abs()
    # 3) Ty le sut giam so luong mau do - dau hieu dac trung cua su co mat
    #    song/mat nguon (outage): gan nhu khong con UE nao do duoc cell do.
    sample_drop = (med["sample_count"] - scalar["sample_count"]) / med["sample_count"].replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["rsrp_drop_db"] = rsrp_drop
    out["radius_change_pct"] = radius_change
    out["radius_change_signed"] = radius_change_signed
    out["sample_drop_pct"] = sample_drop
    # Co canh bao (rule_flag=True) khi: baseline hop le (valid) VA it nhat
    # MOT trong 3 chi so vuot qua nguong tuong ung (cfg.rule_*). fillna(0)
    # dam bao gia tri NaN (vi du khi baseline/sample_count = 0) khong vo
    # tinh thoa man dieu kien >= nguong.
    out["rule_flag"] = valid & (
        (rsrp_drop >= cfg.rule_rsrp_drop_db)
        | (radius_change.fillna(0) >= cfg.rule_radius_change_pct)
        | (sample_drop.fillna(0) >= cfg.rule_sample_drop_pct)
    )
    return out


def compute_ssi(ring_direction: pd.DataFrame, baseline: EffectiveBaseline, cfg: CFSCDConfig) -> pd.DataFrame:
    """Tinh Spatial Similarity Index (SSI): do tuong quan (co trong so theo
    mat do mau cua baseline) giua ban do Ring x Direction HIEN TAI va ban
    do Ring x Direction cua BASELINE - tuc la "HINH DANG" cua fingerprint
    con giong baseline hay khong, DOC LAP voi viec muc tin hieu trung
    binh toan cell co thay doi hay khong (day la thanh phan duy nhat bat
    duoc cac bien dong CUC BO - vi du mot huong bi che chan trong khi cac
    huong khac van binh thuong, lam trung binh toan cell khong doi ro ret).

    Cach tinh: giong cong thuc he so tuong quan Pearson, nhung MOI O
    (ring, direction) duoc gan mot trong so bang mat do mau (density) cua
    chinh o do trong baseline - o nao trong baseline co nhieu mau (tin
    cay cao, phan anh dung "hinh dang" thuc cua vung phu) thi dong gop
    nhieu hon vao ket qua SSI cuoi cung; o nao baseline khong co du lieu
    thi trong so = 0 (khong anh huong ket qua).
    """
    mean_cols = [c for c in ring_direction.columns if c.endswith("_mean")]
    dens_cols = [c for c in ring_direction.columns if c.endswith("_density")]

    idx = ring_direction.index
    # Ma tran (so_hang x so_o): hang la tung (cell,ngay), cot la tung o
    # ring x direction.
    curr_mean = ring_direction[mean_cols].reindex(idx).to_numpy(dtype=float)
    base_mean = baseline.median.reindex(idx)[mean_cols].to_numpy(dtype=float)
    base_dens = baseline.median.reindex(idx)[dens_cols].to_numpy(dtype=float)

    # Trong so = mat do mau CUA BASELINE (khong phai cua ngay hien tai) -
    # vi muc dich la so sanh voi "hinh dang chuan", nen o nao baseline tin
    # cay (nhieu mau) moi dang duoc coi trong khi so sanh.
    weight = np.nan_to_num(base_dens, nan=0.0)
    # Chi giu trong so o nhung o ma CA hien tai VA baseline deu co gia tri
    # (khong NaN) - o nao mot trong hai ben thieu du lieu thi loai khoi
    # phep tinh (trong so = 0).
    valid_bin = ~np.isnan(curr_mean) & ~np.isnan(base_mean)
    weight = np.where(valid_bin, weight, 0.0)
    wsum = weight.sum(axis=1, keepdims=True)
    wsum_safe = np.where(wsum == 0, 1.0, wsum)  # tranh chia cho 0 khi khong co o nao hop le
    w = weight / wsum_safe  # chuan hoa de tong trong so tren moi hang = 1

    # Thay NaN bang 0 TRUOC khi nhan voi trong so (o nao trong so da la 0
    # thi gia tri thuc te o do khong con anh huong ket qua, nen thay the
    # bang 0 la an toan).
    cm = np.nan_to_num(curr_mean)
    bm = np.nan_to_num(base_mean)
    # Cong thuc he so tuong quan co trong so (weighted Pearson correlation):
    # trung binh co trong so -> do lech so voi trung binh -> hiep phuong
    # sai (covariance) va phuong sai co trong so -> he so tuong quan =
    # hiep phuong sai / can(phuong sai x phuong sai).
    wmean_c = (w * cm).sum(axis=1, keepdims=True)
    wmean_b = (w * bm).sum(axis=1, keepdims=True)
    dc = cm - wmean_c
    db = bm - wmean_b
    cov = (w * dc * db).sum(axis=1)
    var_c = (w * dc**2).sum(axis=1)
    var_b = (w * db**2).sum(axis=1)
    denom = np.sqrt(var_c * var_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        # denom gan 0 khi mot trong hai ban do gan nhu "phang" (khong co
        # bien thien giua cac o) - khi do he so tuong quan khong xac dinh
        # ro rang, gan NaN thay vi mot con so gay nham lan.
        ssi = np.where(denom > 1e-9, cov / denom, np.nan)
    ssi = np.clip(ssi, -1.0, 1.0)  # phong ngua sai so lam tron day SSI ra ngoai [-1, 1] ve mat ly thuyet

    out = pd.DataFrame(index=idx)
    out["ssi"] = ssi
    # Chi duoc phep canh bao khi: baseline hop le VA co it nhat mot o duoc
    # tinh vao SSI (wsum > 0, tranh truong hop SSI=NaN duoc hieu nham la
    # bat thuong). fillna(1.0): neu SSI khong tinh duoc (NaN), coi nhu
    # "giong het baseline" (khong canh bao) thay vi mac dinh la bat thuong.
    valid = baseline.is_valid.reindex(idx, fill_value=False) & (wsum.ravel() > 0)
    out["ssi_flag"] = valid & (out["ssi"].fillna(1.0) < cfg.ssi_alert_threshold)
    return out


def time_series_flags(scalar: pd.DataFrame, baseline: EffectiveBaseline, cfg: CFSCDConfig) -> pd.DataFrame:
    """Bo phat hien chuoi thoi gian: ket hop BA ky thuat thong ke co dien
    tren chuoi RSRP trung binh hang ngay cua tung cell, chuyen bat cac suy
    giam CHAM dan qua nhieu ngay ma mot nguong "mot-ngay-duy-nhat" (nhu
    rule-based) se bo sot:

      - EWMA (Exponentially Weighted Moving Average): trung binh truot co
        trong so giam dan theo thoi gian, bam sat xu huong gan day.
      - CUSUM (Cumulative Sum control chart): tich luy do lech (da tru di
        mot khoang "slack" k) qua tung ngay - phat hien duoc ca nhung dich
        chuyen RAT nho nhung ON DINH, lien tuc theo mot huong.
      - STL-lite: kiem tra phan du (residual) sau khi tru di xu huong
        truot ngan han (trung binh cua vai ngay gan nhat) - ban rut gon
        cua STL decomposition day du (mua vu + xu huong + phan du).
    """
    metric = "rsrp_mean"
    out = pd.DataFrame(index=scalar.index, columns=["ewma_flag", "cusum_flag", "stl_flag"], dtype=bool)
    out[:] = False

    # Xu ly tuan tu tung cell (vi EWMA/CUSUM can "trang thai" tich luy qua
    # tung ngay, khong the vector hoa don gian nhu cac buoc khac).
    for cell_id, sub in scalar[[metric]].groupby(level=0):
        sub = sub.droplevel(0).sort_index()
        dates = sub.index.to_numpy()
        x = sub[metric].to_numpy(dtype=float)  # chuoi RSRP trung binh theo ngay cua cell nay
        # Lay baseline (median/mad/is_valid) tuong ung TUNG NGAY cua cell nay.
        med = baseline.median.reindex(list(zip([cell_id] * len(dates), dates)))[metric].to_numpy(dtype=float)
        mad = baseline.mad.reindex(list(zip([cell_id] * len(dates), dates)))[metric].to_numpy(dtype=float)
        valid = baseline.is_valid.reindex(list(zip([cell_id] * len(dates), dates)), fill_value=False).to_numpy()
        # mad_safe: thay mad qua nho hoac NaN bang NaN (danh dau "khong du
        # dung de chia"), tranh chia cho so gan 0 gay z-score "no" bat
        # thuong.
        mad_safe = np.where((mad > 1e-6) & ~np.isnan(mad), mad, np.nan)

        ewma = np.full(len(x), np.nan)
        cusum_pos = np.full(len(x), 0.0)  # tong luy ke CUSUM phia duong (phat hien tang bat thuong)
        cusum_neg = np.full(len(x), 0.0)  # tong luy ke CUSUM phia am (phat hien giam bat thuong)
        ewma_flag = np.zeros(len(x), dtype=bool)
        cusum_flag = np.zeros(len(x), dtype=bool)
        stl_flag = np.zeros(len(x), dtype=bool)

        prev_ewma = None
        for i in range(len(x)):
            # Cong thuc EWMA chuan: gia tri moi = alpha * du_lieu_hom_nay +
            # (1-alpha) * gia tri EWMA hom truoc. Ngay dau tien (prev_ewma
            # con None) thi khoi tao bang chinh du lieu hom do.
            prev_ewma = x[i] if prev_ewma is None else cfg.ewma_alpha * x[i] + (1 - cfg.ewma_alpha) * prev_ewma
            ewma[i] = prev_ewma
            if valid[i] and not np.isnan(mad_safe[i]):
                # --- EWMA: so sanh gia tri EWMA voi baseline, quy doi ve
                # z-score (so lan MAD) ---
                z_ewma = (prev_ewma - med[i]) / mad_safe[i]
                ewma_flag[i] = abs(z_ewma) > cfg.ewma_z_threshold

                # --- CUSUM: tich luy do lech (dev) qua tung ngay, co tru
                # di "slack" k de loc nhieu nho ---
                dev = (x[i] - med[i]) / mad_safe[i]
                # cusum_pos chi tang khi dev > k (lech duong co y nghia),
                # va luon >= 0 (max voi 0 "reset" ve 0 neu khong con lech).
                cusum_pos[i] = max(0.0, (cusum_pos[i - 1] if i > 0 else 0.0) + dev - cfg.cusum_k)
                # cusum_neg doi xung, chi giam khi dev < -k, luon <= 0.
                cusum_neg[i] = min(0.0, (cusum_neg[i - 1] if i > 0 else 0.0) + dev + cfg.cusum_k)
                # Canh bao khi mot trong hai tong luy ke vuot qua nguong
                # quyet dinh h (ve mot trong hai huong).
                cusum_flag[i] = (cusum_pos[i] > cfg.cusum_h) or (cusum_neg[i] < -cfg.cusum_h)

                # --- STL-lite: trung binh truot ngan han (stl_window ngay
                # gan nhat, KHONG gom ngay hien tai) lam "xu huong", roi
                # xem phan du (residual) cua ngay hien tai so voi xu huong
                # do co lon bat thuong khong ---
                start = max(0, i - cfg.stl_window)
                if i - start >= 3:  # can toi thieu 3 ngay de "xu huong" co y nghia thong ke
                    trend = np.nanmean(x[start:i])
                    resid_z = (x[i] - trend) / mad_safe[i]
                    stl_flag[i] = abs(resid_z) > cfg.stl_z_threshold
            else:
                # Baseline chua hop le hoac MAD khong dung duoc: "dong
                # bang" tong luy ke CUSUM (giu nguyen gia tri ngay truoc),
                # khong tinh EWMA/STL flag cho ngay nay.
                cusum_pos[i] = cusum_pos[i - 1] if i > 0 else 0.0
                cusum_neg[i] = cusum_neg[i - 1] if i > 0 else 0.0

        keys = list(zip([cell_id] * len(dates), dates))
        out.loc[keys, "ewma_flag"] = ewma_flag
        out.loc[keys, "cusum_flag"] = cusum_flag
        out.loc[keys, "stl_flag"] = stl_flag

    # ts_flag: chi can MOT trong 3 ky thuat con (EWMA/CUSUM/STL-lite) bao
    # dong la coi "nhom time-series" da bo phieu "co bien dong" - ket qua
    # nay se la MOT trong 3 la phieu dua vao ensemble_vote ben duoi (chu
    # khong phai moi ky thuat con la mot la phieu rieng).
    out["ts_votes"] = out[["ewma_flag", "cusum_flag", "stl_flag"]].sum(axis=1)
    out["ts_flag"] = out["ts_votes"] >= 1
    return out


def ensemble_vote(rule_df: pd.DataFrame, ssi_df: pd.DataFrame, ts_df: pd.DataFrame, cfg: CFSCDConfig) -> pd.DataFrame:
    """Hop nhat ket qua cua 3 bo phat hien (rule-based, SSI, time-series)
    bang co che bo phieu da so: moi bo phat hien la MOT phieu (rule_flag,
    ssi_flag, ts_flag), tong so phieu "co" duoc cong lai thanh ``votes``.
    Chi khi ``votes`` dat toi thieu ``cfg.ensemble_votes_required`` (mac
    dinh 2 trong 3) thi ``is_anomaly`` moi = True, tuc chinh thuc duoc coi
    la mot bat thuong can canh bao/phan tich nguyen nhan tiep (buoc 5).
    """
    out = rule_df.join(ssi_df).join(ts_df)
    out["votes"] = (
        out["rule_flag"].astype(int) + out["ssi_flag"].astype(int) + out["ts_flag"].astype(int)
    )
    out["is_anomaly"] = out["votes"] >= cfg.ensemble_votes_required
    return out
