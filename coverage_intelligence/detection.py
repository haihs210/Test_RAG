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
import warnings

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
    denom = med["dist_p90"].clip(lower=cfg.radius_change_floor_m) if cfg.radius_change_floor_m > 0 else med["dist_p90"]
    radius_change_signed = (scalar["dist_p90"] - med["dist_p90"]) / denom.replace(0, np.nan)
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
    if cfg.ssi_mode == "detrended":
        # C1a: tru muc trung binh (co trong so) cua TUNG ring o ca hai ban do,
        # de chi con lai hinh dang THEO HUONG trong moi vong.
        cm = _detrend_by_ring(cm, w, cfg.n_direction_sectors)
        bm = _detrend_by_ring(bm, w, cfg.n_direction_sectors)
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
    threshold = cfg.ssi_detrended_alert_threshold if cfg.ssi_mode == "detrended" else cfg.ssi_alert_threshold
    out["ssi_flag"] = valid & (out["ssi"].fillna(1.0) < threshold)
    return out


def _detrend_by_ring(x: np.ndarray, w: np.ndarray, n_dirs: int) -> np.ndarray:
    """Tru trung binh co trong so cua tung ring (moi ring la ``n_dirs`` cot
    lien tiep). O co trong so 0 giu gia tri 0 (khong anh huong SSI)."""
    rows, n_bins = x.shape
    n_rings = n_bins // n_dirs
    xr = x[:, : n_rings * n_dirs].reshape(rows, n_rings, n_dirs)
    wr = w[:, : n_rings * n_dirs].reshape(rows, n_rings, n_dirs)
    ws = wr.sum(axis=2, keepdims=True)
    ring_mean = np.where(ws > 0, (wr * xr).sum(axis=2, keepdims=True) / np.where(ws > 0, ws, 1.0), 0.0)
    res = np.where(wr > 0, xr - ring_mean, 0.0)
    out = x.copy()
    out[:, : n_rings * n_dirs] = res.reshape(rows, n_rings * n_dirs)
    return out


def _clusters(mask: np.ndarray):
    """Thanh phan lien thong tren luoi (ring x huong), huong la vong tron."""
    n_r, n_d = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for r0, d0 in zip(*np.nonzero(mask)):
        if seen[r0, d0]:
            continue
        stack, comp = [(r0, d0)], []
        seen[r0, d0] = True
        while stack:
            r, d = stack.pop()
            comp.append((r, d))
            for rr, dd in ((r - 1, d), (r + 1, d), (r, (d - 1) % n_d), (r, (d + 1) % n_d)):
                if 0 <= rr < n_r and mask[rr, dd] and not seen[rr, dd]:
                    seen[rr, dd] = True
                    stack.append((rr, dd))
        comps.append(comp)
    return comps


def local_change_flags(ring_direction: pd.DataFrame, baseline: "EffectiveBaseline", cfg: CFSCDConfig) -> pd.DataFrame:
    """C1b - Phat hien CUM o suy giam cuc bo tren ban do Ring x Direction.

    Voi moi o: z = (RSRP hien tai - median baseline) / max(MAD baseline,
    ``local_mad_floor_db``), chi xet o co du mau o ca hien tai va baseline.
    Cac o co z <= -``local_z_threshold`` duoc gom thanh cum lien ke (ke
    nhau theo vong hoac theo huong, huong la vong tron 360 do). Canh bao khi
    co cum >= ``local_min_cluster_bins`` o va muc giam trung binh >=
    ``local_min_drop_db``. Tra ve vi tri cum manh nhat (tong z am nhat) -
    de ky su biet SUY GIAM O DAU, khong chi biet "co bien dong".
    """
    n_dirs = cfg.n_direction_sectors
    idx = ring_direction.index
    mean_cols = [c for c in ring_direction.columns if c.endswith("_mean")]
    count_cols = [c for c in ring_direction.columns if c.endswith("_count")]
    n_bins = len(mean_cols)
    n_rings = n_bins // n_dirs
    curr = ring_direction[mean_cols].to_numpy(dtype=float)
    ccount = ring_direction[count_cols].to_numpy(dtype=float)
    med = baseline.median.reindex(idx)[mean_cols].to_numpy(dtype=float)
    mad = baseline.mad.reindex(idx)[mean_cols].to_numpy(dtype=float)
    bcount = baseline.median.reindex(idx)[count_cols].to_numpy(dtype=float)
    valid_row = baseline.is_valid.reindex(idx, fill_value=False).to_numpy()

    ok = (ccount >= cfg.local_min_count) & (np.nan_to_num(bcount) >= cfg.local_min_count) & ~np.isnan(curr) & ~np.isnan(med)
    scale = np.maximum(np.nan_to_num(mad, nan=cfg.local_mad_floor_db), cfg.local_mad_floor_db)
    with np.errstate(invalid="ignore"):
        z = np.where(ok, (curr - med) / scale, np.nan)
        diff = np.where(ok, curr - med, np.nan)
    neg = np.nan_to_num(z, nan=0.0) <= -cfg.local_z_threshold
    # H5: so o TANG ro (z >= nguong, tang >= local_min_drop_db) - xoay huong
    # (mat ben nay, duoc ben kia) phan biet voi vat can (chi mat).
    pos = (np.nan_to_num(z, nan=0.0) >= cfg.local_z_threshold) & (np.nan_to_num(diff, nan=0.0) >= cfg.local_min_drop_db)

    edges = list(cfg.ring_edges_m) + [np.inf]
    sector = 360.0 / n_dirs
    res = {k: np.full(len(idx), np.nan) for k in
           ["local_n_bins", "local_drop_db", "local_z_sum", "local_ring_start_m", "local_ring_end_m",
            "local_dir_start_deg", "local_dir_end_deg"]}
    flag = np.zeros(len(idx), dtype=bool)
    for i in np.nonzero(valid_row & neg.any(axis=1))[0]:
        m = neg[i, : n_rings * n_dirs].reshape(n_rings, n_dirs)
        zz = z[i, : n_rings * n_dirs].reshape(n_rings, n_dirs)
        dd = diff[i, : n_rings * n_dirs].reshape(n_rings, n_dirs)
        best = None
        for comp in _clusters(m):
            rs, ds = zip(*comp)
            zsum = float(np.sum(zz[rs, ds]))
            if best is None or zsum < best[0]:
                best = (zsum, comp)
        zsum, comp = best
        rs, ds = np.array([c[0] for c in comp]), np.array([c[1] for c in comp])
        drop = float(np.mean(dd[rs, ds]))
        res["local_n_bins"][i] = len(comp)
        res["local_drop_db"][i] = drop
        res["local_z_sum"][i] = zsum
        res["local_ring_start_m"][i] = edges[int(rs.min())]
        res["local_ring_end_m"][i] = edges[int(rs.max()) + 1]
        # Huong: neu cum vat qua 0 do thi lay theo khoang lien tuc ngan nhat
        dset = sorted(set(int(x) for x in ds))
        gaps = [((dset[(k + 1) % len(dset)] - dset[k]) % n_dirs, k) for k in range(len(dset))]
        gap, k = max(gaps)
        start = dset[(k + 1) % len(dset)] if len(dset) > 1 else dset[0]
        span = n_dirs - gap + 1 if len(dset) > 1 else 1
        res["local_dir_start_deg"][i] = start * sector
        res["local_dir_end_deg"][i] = ((start + span) * sector) % 360 or 360.0
        flag[i] = len(comp) >= cfg.local_min_cluster_bins and drop <= -cfg.local_min_drop_db
    out = pd.DataFrame(res, index=idx)
    out["local_up_bins"] = np.where(valid_row, pos.sum(axis=1), np.nan)
    out["local_flag"] = flag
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
    # Diem so lien tuc (tri tuyet doi) de hieu chuan nguong tren du lieu that.
    out["ts_ewma_z"] = np.nan
    out["ts_cusum_abs"] = np.nan
    out["ts_stl_z"] = np.nan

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
        if cfg.ts_robust:
            # H1: thang do = do dao dong thuc cua do lech (x - med) cua chinh
            # cell trong ts_scale_days ngay truoc (MAD x 1.4826), >= MAD baseline.
            r = np.where(valid, x - med, np.nan)
            dn = (pd.to_datetime(dates) - pd.Timestamp(dates[0])).days.to_numpy()
            scale = mad_safe.copy()
            for i in range(len(x)):
                m = (dn < dn[i]) & (dn >= dn[i] - cfg.ts_scale_days) & ~np.isnan(r)
                if m.sum() >= 7:
                    h = r[m]
                    s_ = 1.4826 * np.median(np.abs(h - np.median(h)))
                    if np.isfinite(s_) and (np.isnan(scale[i]) or s_ > scale[i]):
                        scale[i] = s_
            mad_safe = scale

        ewma = np.full(len(x), np.nan)
        cusum_pos = np.full(len(x), 0.0)  # tong luy ke CUSUM phia duong (phat hien tang bat thuong)
        cusum_neg = np.full(len(x), 0.0)  # tong luy ke CUSUM phia am (phat hien giam bat thuong)
        ewma_flag = np.zeros(len(x), dtype=bool)
        cusum_flag = np.zeros(len(x), dtype=bool)
        stl_flag = np.zeros(len(x), dtype=bool)
        ewma_z_arr = np.full(len(x), np.nan)
        cusum_abs_arr = np.full(len(x), np.nan)
        stl_z_arr = np.full(len(x), np.nan)

        # Baseline theo loai ngay (D3a): muc "binh thuong" doi giua ngay
        # thuong va cuoi tuan, nen EWMA/STL lam tren DO LECH so voi baseline
        # cung loai ngay (x - med) thay vi tren x (tranh nham dao dong tuan).
        dev_mode = cfg.baseline_day_type != "all"
        e = np.where(valid, x - med, np.nan) if dev_mode else x
        prev_ewma = None
        for i in range(len(x)):
            # Cong thuc EWMA chuan: gia tri moi = alpha * du_lieu_hom_nay +
            # (1-alpha) * gia tri EWMA hom truoc. Ngay dau tien (prev_ewma
            # con None) thi khoi tao bang chinh du lieu hom do.
            if not np.isnan(e[i]):
                prev_ewma = e[i] if prev_ewma is None else cfg.ewma_alpha * e[i] + (1 - cfg.ewma_alpha) * prev_ewma
            ewma[i] = np.nan if prev_ewma is None else prev_ewma
            if valid[i] and not np.isnan(mad_safe[i]) and prev_ewma is not None:
                # --- EWMA: so sanh gia tri EWMA voi baseline, quy doi ve
                # z-score (so lan MAD) ---
                z_ewma = (prev_ewma - (0.0 if dev_mode else med[i])) / mad_safe[i]
                ewma_flag[i] = abs(z_ewma) > cfg.ewma_z_threshold
                ewma_z_arr[i] = abs(z_ewma)

                # --- CUSUM: tich luy do lech (dev) qua tung ngay, co tru
                # di "slack" k de loc nhieu nho ---
                dev = (x[i] - med[i]) / mad_safe[i]
                if cfg.ts_robust:
                    dev = float(np.clip(dev, -cfg.ts_clip, cfg.ts_clip))
                # cusum_pos chi tang khi dev > k (lech duong co y nghia),
                # va luon >= 0 (max voi 0 "reset" ve 0 neu khong con lech).
                cusum_pos[i] = max(0.0, (cusum_pos[i - 1] if i > 0 else 0.0) + dev - cfg.cusum_k)
                # cusum_neg doi xung, chi giam khi dev < -k, luon <= 0.
                cusum_neg[i] = min(0.0, (cusum_neg[i - 1] if i > 0 else 0.0) + dev + cfg.cusum_k)
                # Canh bao khi mot trong hai tong luy ke vuot qua nguong
                # quyet dinh h (ve mot trong hai huong).
                cusum_flag[i] = (cusum_pos[i] > cfg.cusum_h) or (cusum_neg[i] < -cfg.cusum_h)
                cusum_abs_arr[i] = max(cusum_pos[i], -cusum_neg[i])
                if cfg.ts_robust and cusum_flag[i]:
                    # H1: CUSUM chuan - ve 0 sau khi bao (thay doi keo dai se
                    # tich luy lai va bao tiep sau vai ngay).
                    cusum_pos[i] = 0.0
                    cusum_neg[i] = 0.0

                # --- STL-lite: trung binh truot ngan han (stl_window ngay
                # gan nhat, KHONG gom ngay hien tai) lam "xu huong", roi
                # xem phan du (residual) cua ngay hien tai so voi xu huong
                # do co lon bat thuong khong ---
                start = max(0, i - cfg.stl_window)
                if i - start >= 3:  # can toi thieu 3 ngay de "xu huong" co y nghia thong ke
                    trend = np.nanmean(e[start:i]) if not np.all(np.isnan(e[start:i])) else 0.0
                    resid_z = (e[i] - trend) / mad_safe[i]
                    stl_flag[i] = abs(resid_z) > cfg.stl_z_threshold
                    stl_z_arr[i] = abs(resid_z)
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
        out.loc[keys, "ts_ewma_z"] = ewma_z_arr
        out.loc[keys, "ts_cusum_abs"] = cusum_abs_arr
        out.loc[keys, "ts_stl_z"] = stl_z_arr

    # ts_flag: chi can MOT trong 3 ky thuat con (EWMA/CUSUM/STL-lite) bao
    # dong la coi "nhom time-series" da bo phieu "co bien dong" - ket qua
    # nay se la MOT trong 3 la phieu dua vao ensemble_vote ben duoi (chu
    # khong phai moi ky thuat con la mot la phieu rieng).
    out["ts_votes"] = out[["ewma_flag", "cusum_flag", "stl_flag"]].sum(axis=1)
    out["ts_flag"] = out["ts_votes"] >= 1
    return out


def ensemble_vote(rule_df: pd.DataFrame, ssi_df: pd.DataFrame, ts_df: pd.DataFrame, cfg: CFSCDConfig,
                  local_df: pd.DataFrame = None, extra_dfs=()) -> pd.DataFrame:
    """Hop nhat ket qua cua 3 bo phat hien (rule-based, SSI, time-series)
    bang co che bo phieu da so: moi bo phat hien la MOT phieu (rule_flag,
    ssi_flag, ts_flag), tong so phieu "co" duoc cong lai thanh ``votes``.
    Chi khi ``votes`` dat toi thieu ``cfg.ensemble_votes_required`` (mac
    dinh 2 trong 3) thi ``is_anomaly`` moi = True, tuc chinh thuc duoc coi
    la mot bat thuong can canh bao/phan tich nguyen nhan tiep (buoc 5).
    """
    out = rule_df.join(ssi_df).join(ts_df)
    # C2: phieu "hinh dang" = SSI HOAC cum suy giam cuc bo.
    shape = out["ssi_flag"].astype(bool)
    if local_df is not None:
        out = out.join(local_df)
        shape = shape | out["local_flag"].fillna(False).astype(bool)
    out["shape_flag"] = shape
    if local_df is not None and cfg.shape_votes == "separate":
        shape_votes = out["ssi_flag"].astype(int) + out["local_flag"].fillna(False).astype(int)
    else:
        shape_votes = shape.astype(int)
    out["votes"] = out["rule_flag"].astype(int) + shape_votes + out["ts_flag"].astype(int)
    # Nhom F: phieu ho so theo khoang cach (radial_flag), dich chuyen mau (shift_flag)
    for df in extra_dfs:
        out = out.join(df)
        for c in ("radial_flag", "shift_flag", "trend_flag"):
            if c in df:
                out["votes"] = out["votes"] + out[c].fillna(False).astype(int)
    out["is_anomaly"] = out["votes"] >= cfg.ensemble_votes_required
    out["outage_bypass"] = False
    if cfg.outage_bypass_sample_drop is not None and "sample_drop_pct" in out:
        # C2: mat mau dot ngot (outage) canh bao ngay, khong cho bo phieu.
        bypass = out["sample_drop_pct"].fillna(0) >= cfg.outage_bypass_sample_drop
        out["outage_bypass"] = bypass
        out["is_anomaly"] = out["is_anomaly"] | bypass
    return out


def _bin_arrays(ring_direction: pd.DataFrame, baseline: "EffectiveBaseline"):
    idx = ring_direction.index
    mean_cols = [c for c in ring_direction.columns if c.endswith("_mean")]
    count_cols = [c for c in ring_direction.columns if c.endswith("_count")]
    curr = ring_direction[mean_cols].to_numpy(dtype=float)
    ccount = np.nan_to_num(ring_direction[count_cols].to_numpy(dtype=float))
    bmed = baseline.median.reindex(idx)
    med = bmed[mean_cols].to_numpy(dtype=float)
    mad = baseline.mad.reindex(idx)[mean_cols].to_numpy(dtype=float)
    bcount = np.nan_to_num(bmed[count_cols].to_numpy(dtype=float))
    valid = baseline.is_valid.reindex(idx, fill_value=False).to_numpy()
    return curr, ccount, med, mad, bcount, valid


def radial_profile_flags(ring_direction: pd.DataFrame, baseline: "EffectiveBaseline", cfg: CFSCDConfig) -> pd.DataFrame:
    """F1 - phieu "ho so theo khoang cach".

    Chia cac ring thanh vung GAN va vung XA tai trung vi luu luong cua
    baseline (moi vung ~ mot nua so mau). Voi moi vung: chenh lech RSRP trung
    binh (hien tai - baseline) cua cac o du mau, trong so = so mau baseline.
    Bao khi vung gan hoac vung xa giam >= ``radial_min_drop_db`` so voi
    baseline, HOAC chenh lech xa - gan doi >= nguong (ho so doc/thoai hon), va
    |z| >= nguong
    (z = chenh lech / sai so chuan tu MAD tung o).

    Cot: ``radial_outer_db``, ``radial_inner_db``, ``radial_slope_db`` (xa -
    gan), ``radial_outer_share_change`` (ty trong mau vung xa hien tai / baseline
    - 1), ``radial_flag``."""
    n_dirs = cfg.n_direction_sectors
    curr, ccount, med, mad, bcount, valid = _bin_arrays(ring_direction, baseline)
    n, nb = curr.shape
    n_rings = nb // n_dirs
    sl = slice(0, n_rings * n_dirs)
    ok = (ccount >= cfg.local_min_count) & (bcount >= cfg.local_min_count) & ~np.isnan(curr) & ~np.isnan(med)
    w = np.where(ok, bcount, 0.0)[:, sl].reshape(n, n_rings, n_dirs)
    diff = np.where(ok, curr - med, 0.0)[:, sl].reshape(n, n_rings, n_dirs)
    s = np.maximum(np.nan_to_num(mad, nan=cfg.local_mad_floor_db), cfg.local_mad_floor_db)
    s = np.where(ok, s, 0.0)[:, sl].reshape(n, n_rings, n_dirs)
    # Vung xa: ring co diem giua luy ke luu luong baseline >= 50%
    mass = bcount[:, sl].reshape(n, n_rings, n_dirs).sum(axis=2)
    tot = mass.sum(axis=1, keepdims=True)
    cum_mid = (np.cumsum(mass, axis=1) - mass / 2) / np.where(tot > 0, tot, 1.0)
    outer = cum_mid >= 0.5

    def zone(mask):
        wz = (w * mask[:, :, None]).reshape(n, -1)
        dz = diff.reshape(n, -1)
        sz = s.reshape(n, -1)
        sw = wz.sum(axis=1)
        safe = np.where(sw > 0, sw, 1.0)
        m = np.where(sw > 0, (wz * dz).sum(axis=1) / safe, np.nan)
        se = np.where(sw > 0, np.sqrt((wz ** 2 * sz ** 2).sum(axis=1)) / safe, np.nan)
        return m, se

    mo, se_o = zone(outer)
    mi, se_i = zone(~outer)
    slope = mo - mi
    with np.errstate(invalid="ignore", divide="ignore"):
        z_o = mo / se_o
        z_s = slope / np.sqrt(se_o ** 2 + se_i ** 2)
    cm = ccount[:, sl].reshape(n, n_rings, n_dirs).sum(axis=2)
    ct = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share_now = (cm * outer).sum(axis=1) / np.where(ct > 0, ct, np.nan)
        share_base = (mass * outer).sum(axis=1) / np.where(tot[:, 0] > 0, tot[:, 0], np.nan)
        share_change = share_now / share_base - 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z_i = mi / se_i
    thr, zt = cfg.radial_min_drop_db, cfg.radial_z_threshold
    # Mau con lai o vung xa thuong van "song tot" (UE mat song da chuyen di),
    # nen tilt/cong suat the hien chu yeu o vung GAN giam hoac ho so doi doc.
    flag = valid & (
        ((np.nan_to_num(mo) <= -thr) & (np.nan_to_num(z_o) <= -zt))
        | ((np.nan_to_num(mi) <= -thr) & (np.nan_to_num(z_i) <= -zt))
        | ((np.abs(np.nan_to_num(slope)) >= thr) & (np.abs(np.nan_to_num(z_s)) >= zt))
    )
    return pd.DataFrame({"radial_outer_db": mo, "radial_inner_db": mi, "radial_slope_db": slope,
                         "radial_outer_share_change": share_change, "radial_flag": flag},
                        index=ring_direction.index)


def sample_shift_flags(ring_direction: pd.DataFrame, baseline: "EffectiveBaseline", cfg: CFSCDConfig) -> pd.DataFrame:
    """F2 - phieu "dich chuyen mau".

    Voi moi o: ty trong mau hien tai so voi ty trong mau baseline (chuan
    hoa theo tong mau cua cell trong ngay - khong nhay voi luu luong chung).
    O "mat mau" khi con <= (1 - ``shift_min_loss``) ky vong va z Poisson <=
    -nguong. Gom o lien ke thanh cum; bao khi cum chiem >= ``shift_min_mass``
    so mau baseline va RSRP gop cua cac mau CON LAI trong cum khong giam qua
    ``shift_max_rsrp_drop_db`` (song cua cell khong doi -> luu luong bi cell
    / tram khac lay, khong phai che chan hay tilt).

    Cot: ``shift_mass_lost`` (ty trong mau baseline cua cum), ``shift_loss``
    (ty le mau mat trong cum), ``shift_rsrp_delta_db``, vi tri cum, ``shift_flag``."""
    n_dirs = cfg.n_direction_sectors
    idx = ring_direction.index
    curr, ccount, med, mad, bcount, valid = _bin_arrays(ring_direction, baseline)
    n, nb = curr.shape
    n_rings = nb // n_dirs
    ct = ccount.sum(axis=1, keepdims=True)
    bt = bcount.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = bcount / np.where(bt > 0, bt, np.nan) * ct
        z = (ccount - expected) / np.sqrt(np.maximum(expected, 1.0))
        lost = (bcount >= 2 * cfg.local_min_count) & (ccount <= (1 - cfg.shift_min_loss) * expected) \
            & (np.nan_to_num(z) <= -cfg.shift_z_threshold)
    edges = list(cfg.ring_edges_m) + [np.inf]
    sector = 360.0 / n_dirs
    keys = ["shift_mass_lost", "shift_loss", "shift_rsrp_delta_db", "shift_ring_start_m", "shift_ring_end_m",
            "shift_dir_start_deg", "shift_dir_end_deg"]
    res = {k: np.full(n, np.nan) for k in keys}
    flag = np.zeros(n, dtype=bool)
    sl = slice(0, n_rings * n_dirs)
    for i in np.nonzero(valid & lost.any(axis=1) & (bt[:, 0] > 0))[0]:
        m = lost[i, sl].reshape(n_rings, n_dirs)
        bc = bcount[i, sl].reshape(n_rings, n_dirs)
        cc = ccount[i, sl].reshape(n_rings, n_dirs)
        ex = expected[i, sl].reshape(n_rings, n_dirs)
        cu = curr[i, sl].reshape(n_rings, n_dirs)
        md = med[i, sl].reshape(n_rings, n_dirs)
        best = None
        for comp in _clusters(m):
            rs = np.array([c[0] for c in comp])
            ds = np.array([c[1] for c in comp])
            mass_c = float(bc[rs, ds].sum() / bt[i, 0])
            if best is None or mass_c > best[0]:
                best = (mass_c, rs, ds)
        mass_c, rs, ds = best
        loss = 1.0 - float(cc[rs, ds].sum() / max(ex[rs, ds].sum(), 1e-9))
        has = (cc[rs, ds] > 0) & ~np.isnan(cu[rs, ds]) & ~np.isnan(md[rs, ds])
        n_left = float(cc[rs, ds][has].sum())
        delta = float(np.sum(cc[rs, ds][has] * (cu[rs, ds][has] - md[rs, ds][has])) / n_left) if n_left > 0 else np.nan
        res["shift_mass_lost"][i] = mass_c
        res["shift_loss"][i] = loss
        res["shift_rsrp_delta_db"][i] = delta
        res["shift_ring_start_m"][i] = edges[int(rs.min())]
        res["shift_ring_end_m"][i] = edges[int(rs.max()) + 1]
        dset = sorted(set(int(x) for x in ds))
        gaps = [((dset[(k + 1) % len(dset)] - dset[k]) % n_dirs, k) for k in range(len(dset))]
        gap, k = max(gaps)
        start = dset[(k + 1) % len(dset)] if len(dset) > 1 else dset[0]
        span = n_dirs - gap + 1 if len(dset) > 1 else 1
        res["shift_dir_start_deg"][i] = start * sector
        res["shift_dir_end_deg"][i] = ((start + span) * sector) % 360 or 360.0
        flag[i] = (mass_c >= cfg.shift_min_mass and n_left >= cfg.local_min_count
                   and delta > -cfg.shift_max_rsrp_drop_db)
    out = pd.DataFrame(res, index=idx)
    out["shift_flag"] = flag
    return out


def trend_flags(ring_direction: pd.DataFrame, cfg: CFSCDConfig) -> pd.DataFrame:
    """H4 - Phieu xu huong tren ban do Ring x Direction.

    Moi o: gia tri trung binh ngay da tru trung binh co trong so cua vong
    (loai bo dao dong chung ca cell nhu hieu ung cuoi tuan), hoi quy tuyen
    tinh theo ngay tren ``trend_window_days`` ngay du lieu gan nhat (ke ca
    hom nay). z = do doc / sai so chuan. Cum o lien ke co z <= -trend_z va
    tong thay doi (do doc x do dai cua so) <= -trend_min_total_db -> phieu.
    ``trend_up_bins``: so o tang co y nghia (z >= trend_z, tong >= nguong) -
    dau hieu xoay huong (mot phia giam, phia kia tang).
    """
    n_dirs = cfg.n_direction_sectors
    mean_cols = [c for c in ring_direction.columns if c.endswith("_mean")]
    count_cols = [c for c in ring_direction.columns if c.endswith("_count")]
    n_rings = len(mean_cols) // n_dirs
    nb = n_rings * n_dirs
    edges = list(cfg.ring_edges_m) + [np.inf]
    sector = 360.0 / n_dirs
    cols = ["trend_n_bins", "trend_total_db", "trend_z_sum", "trend_up_bins", "trend_ring_start_m",
            "trend_ring_end_m", "trend_dir_start_deg", "trend_dir_end_deg"]
    out = pd.DataFrame(np.nan, index=ring_direction.index, columns=cols)
    flag = pd.Series(False, index=ring_direction.index)
    for cell_id, sub in ring_direction.groupby(level=0):
        sub = sub.droplevel(0).sort_index()
        dates = pd.DatetimeIndex(sub.index)
        dn = ((dates - dates[0]).days).to_numpy(dtype=float)
        x = sub[mean_cols].to_numpy(dtype=float)[:, :nb]
        w = np.nan_to_num(sub[count_cols].to_numpy(dtype=float))[:, :nb]
        ok = (w >= cfg.local_min_count) & ~np.isnan(x)
        # Dao dong chung cua ca vong trong ngay (vd. cuoi tuan) = TRUNG VI theo
        # huong cua do lech moi o so voi muc rieng cua o do (hang so theo o
        # khong lam doi do doc). Trung vi: mot vai sector suy giam khong keo
        # cac o khac thanh "tang" gia; do lech (khong phai gia tri) de bup
        # song anten (huong manh/yeu) khong lam lech trung vi.
        xr = np.where(ok, x, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dev = (xr - np.nanmedian(xr, axis=0, keepdims=True)).reshape(len(dn), n_rings, n_dirs)
            common = np.nanmedian(dev, axis=2, keepdims=True)
        v = np.nan_to_num((dev - common).reshape(len(dn), nb))
        win = cfg.trend_window_days
        res = np.full((len(dn), len(cols)), np.nan)
        fl = np.zeros(len(dn), dtype=bool)
        for i in range(len(dn)):
            sel = (dn <= dn[i]) & (dn > dn[i] - win)
            if sel.sum() < cfg.trend_min_days:
                continue
            m = ok[sel]
            n = m.sum(axis=0)
            good = n >= cfg.trend_min_days
            if not good.any():
                continue
            t = np.where(m, dn[sel][:, None], 0.0)
            y = np.where(m, v[sel], 0.0)
            nn = np.maximum(n, 1)
            tm = t.sum(0) / nn
            ym = y.sum(0) / nn
            dt = np.where(m, t - tm, 0.0)
            sxx = (dt ** 2).sum(0)
            b = np.where(sxx > 0, (dt * (y - ym)).sum(0) / np.where(sxx > 0, sxx, 1.0), 0.0)
            r = np.where(m, y - ym - b * dt, 0.0)
            s2 = (r ** 2).sum(0) / np.maximum(n - 2, 1)
            se = np.sqrt(s2 / np.where(sxx > 0, sxx, np.inf))
            se = np.maximum(se, 0.02)
            z = np.where(good, b / se, 0.0)
            total = b * (win - 1)
            down = (z <= -cfg.trend_z) & (total <= -cfg.trend_min_total_db)
            up = (z >= cfg.trend_z) & (total >= cfg.trend_min_total_db)
            res[i, 3] = float(up.sum())
            if not down.any():
                continue
            mm = down.reshape(n_rings, n_dirs)
            zz = z.reshape(n_rings, n_dirs)
            tt = total.reshape(n_rings, n_dirs)
            best = None
            for comp in _clusters(mm):
                rs, ds = zip(*comp)
                zs = float(np.sum(zz[rs, ds]))
                if best is None or zs < best[0]:
                    best = (zs, comp)
            zs, comp = best
            rs = np.array([c[0] for c in comp]); ds = np.array([c[1] for c in comp])
            tot = float(np.mean(tt[rs, ds]))
            dset = sorted(set(int(q) for q in ds))
            gaps = [((dset[(k + 1) % len(dset)] - dset[k]) % n_dirs, k) for k in range(len(dset))]
            gap, k = max(gaps)
            start = dset[(k + 1) % len(dset)] if len(dset) > 1 else dset[0]
            span = n_dirs - gap + 1 if len(dset) > 1 else 1
            res[i, [0, 1, 2, 4, 5, 6, 7]] = [len(comp), tot, zs, edges[int(rs.min())], edges[int(rs.max()) + 1],
                                             start * sector, ((start + span) * sector) % 360 or 360.0]
            fl[i] = len(comp) >= cfg.local_min_cluster_bins and tot <= -cfg.trend_min_total_db
        keys = pd.MultiIndex.from_arrays([[cell_id] * len(dates), dates])
        out.loc[keys, cols] = res
        flag.loc[keys] = fl
    out["trend_flag"] = flag.astype(bool)
    return out
