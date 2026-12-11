"""Buoc 3 cua CF-SCD: Xay dung duong chuan (Baseline Construction).

Baseline ("duong chuan") la trang thai "binh thuong" cua tung cell, dung
lam moc so sanh o buoc 4 (phat hien bien dong). Module nay tinh baseline
theo tung cell, tren cua so lich su truot (trailing window) dai 7-30 ngay
(``cfg.baseline_window_days``), loai bo truoc ca ngay da duoc xac nhan la
su co (confirmed-incident) lan ngay bi coi la gia tri ngoai lai thong ke -
baseline chi duoc xay dung tu cac ngay "sach" (clean) con lai, dung dong
thoi trung binh, trung vi va dac biet la Median Absolute Deviation (MAD,
mot thuoc do do phan tan ben vung hon do lech chuan thong thuong, it bi
anh huong boi gia tri ngoai lai).

Bang Coverage Fingerprint (dau ra cua features.py) da o dang MOI CELL MOI
NGAY MOT HANG - chi vai nghin den vai chuc nghin hang, du cho du lieu UE
Report tho phia sau co the len toi hang tram trieu dong - nen toan bo xu
ly trong module nay chay thoai mai trong bo nho, khong can cong cu
big-data rieng.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Set

import numpy as np
import pandas as pd

from .config import CFSCDConfig


@dataclass
class BaselineResult:
    """Ket qua tinh baseline cho MOT bang dac trung (vi du: scalar, hoac
    ring_direction...). Ba thanh phan deu co cung index/columns voi bang
    dau vao:
      - median: gia tri "binh thuong" (trung vi) cua tung cot, tung (cell,ngay)
      - mad: do phan tan (Median Absolute Deviation) tuong ung
      - is_valid: True neu baseline duoc tinh tu >= min_baseline_days ngay
        lich su sach - False nghia la chua du du lieu de tin cay baseline
        (vi du cell qua moi), cac buoc sau se biet de dung baseline thay
        the (xem detection.merge_baselines).
    """

    median: pd.DataFrame
    mad: pd.DataFrame
    is_valid: pd.Series  # True where >= min_baseline_days of clean history exist


def find_outlier_dates(
    scalar: pd.DataFrame,
    cfg: CFSCDConfig,
    confirmed_incident_dates: Optional[Dict[str, Set]] = None,
    key_column: str = "rsrp_mean",
    z_threshold: float = 3.0,
) -> Dict[str, Set]:
    """Tim cac ngay bi coi la "ngoai lai thong ke" (statistically outlying)
    cho tung cell, dua tren MOT chi so tong hop duy nhat (mac dinh la
    rsrp_mean - RSRP trung binh).

    Ly do chi dung mot chi so tong hop de quyet dinh loai ngay: neu xet
    rieng le tung chieu dac trung (vi du: ring nay binh thuong nhung
    direction kia bat thuong) thi rat kho nhat quan - mot ngay co the "binh
    thuong" o chieu nay nhung "bat thuong" o chieu khac, lam baseline bi
    nhieu loan. Dung chung MOT tieu chi roi ap dung dong loat cho toan bo
    vector fingerprint (ca scalar, ring, direction, grid) giup baseline on
    dinh va de giai thich hon.

    Tap ngay bi loai nay, cong voi cac ngay da duoc con nguoi xac nhan la
    su co that (confirmed_incident_dates - dau vao tu buoc 7, Human-in-the-
    loop), se duoc loai khoi cua so khi tinh baseline truot o ham
    ``compute_baseline`` ben duoi.
    """
    confirmed_incident_dates = confirmed_incident_dates or {}
    # Khoi tao tap ngay bi loai cho tung cell tu danh sach da duoc xac
    # nhan boi con nguoi (neu co) - day la "nen" ma thuat toan se bo sung
    # them cac ngay phat hien tu dong ben duoi.
    excluded: Dict[str, Set] = {cid: set(dates) for cid, dates in confirmed_incident_dates.items()}

    # Duyet tung cell rieng le (groupby level=0 la cell_id trong MultiIndex).
    for cell_id, sub in scalar[[key_column]].groupby(level=0):
        sub = sub.droplevel(0).sort_index()  # bo cap index cell_id, chi giu "date", sap xep tang dan
        values = sub[key_column].to_numpy()
        dates = sub.index.to_numpy()
        cell_excluded = excluded.setdefault(cell_id, set())
        # Duyet tung ngay i, xet "cua so" cac ngay TRUOC ngay i (khong gom
        # chinh ngay i) trong pham vi baseline_window_days gan nhat.
        for i in range(len(dates)):
            start = max(0, i - cfg.baseline_window_days)
            window = values[start:i]
            if window.shape[0] < cfg.min_baseline_days:
                # Chua du ngay lich su (it nhat min_baseline_days) de danh
                # gia - bo qua, khong ket luan ngay i la ngoai lai hay khong.
                continue
            # Tinh trung vi va MAD (quy doi ve don vi tuong duong do lech
            # chuan qua mad_scale) cua cua so lich su, roi tinh z-score cua
            # ngay i so voi cua so do.
            med = np.nanmedian(window)
            mad = np.nanmedian(np.abs(window - med)) * cfg.mad_scale
            mad = max(mad, 1e-6)  # tranh chia cho 0 khi cua so qua "phang" (khong bien dong)
            z = abs(values[i] - med) / mad
            if z > z_threshold:
                # Lech qua nguong (mac dinh 3 lan MAD) => danh dau ngay nay
                # la ngoai lai, se bi loai khoi baseline cua cac ngay sau.
                cell_excluded.add(dates[i])
    return excluded


def compute_baseline(
    wide: pd.DataFrame,
    cfg: CFSCDConfig,
    excluded_dates: Optional[Dict[str, Set]] = None,
) -> BaselineResult:
    """Tinh baseline (trung vi + MAD) theo cua so truot cho TUNG COT cua
    mot bang dac trung dang rong (vi du: bang scalar, hoac bang
    ring_direction voi hang tram cot rd_*).

    ``wide`` phai duoc danh chi muc (index) theo (cell_id, date), voi ngay
    tang dan trong tung cell (cac bang tu ``features.py`` da thoa dieu
    kien nay sau khi sap xep).

    Voi moi (cell, ngay), baseline duoc tinh tu cua so cac ngay TRUOC do
    (khong gom ngay hien tai - tranh "ro ri du lieu tuong lai"), SAU KHI
    da loai cac ngay nam trong ``excluded_dates`` (ngoai lai hoac su co da
    xac nhan, xem ``find_outlier_dates``).
    """
    excluded_dates = excluded_dates or {}
    wide = wide.sort_index()
    # 3 bang ket qua, cung hinh dang voi bang dau vao: median_out/mad_out
    # chua gia tri trung vi/MAD cho tung (cell,ngay,cot); valid_out la co
    # danh dau baseline da du tin cay hay chua.
    median_out = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    mad_out = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    valid_out = pd.Series(False, index=wide.index)

    for cell_id, sub in wide.groupby(level=0):
        sub = sub.droplevel(0).sort_index()
        dates = sub.index.to_numpy()
        values = sub.to_numpy(dtype=float)  # ma tran (so_ngay x so_cot) cua rieng cell nay
        cell_excluded = excluded_dates.get(cell_id, set())
        # Mang boolean danh dau ngay nao cua cell nay nam trong danh sach bi loai.
        excl_mask = np.array([d in cell_excluded for d in dates])

        for i in range(len(dates)):
            start = max(0, i - cfg.baseline_window_days)
            idx = np.arange(start, i)         # cac chi so ngay TRUOC ngay i, trong pham vi cua so
            idx = idx[~excl_mask[idx]]        # bo di cac ngay bi loai (ngoai lai/su co)
            row_key = (cell_id, dates[i])
            if idx.shape[0] < cfg.min_baseline_days:
                # Khong du ngay "sach" trong cua so -> khong tinh baseline
                # cho ngay nay, valid_out giu nguyen gia tri mac dinh False.
                continue
            window = values[idx]  # du lieu cac ngay "sach" trong cua so, cho TAT CA cac cot cung luc
            with warnings.catch_warnings():
                # Mot so o ring/direction/grid co the toan NaN trong ca cua
                # so (vi khong co mau UE Report nao roi vao o do trong suot
                # giai doan nay) - day la tinh huong binh thuong (du lieu
                # thua), nen tat canh bao RuntimeWarning cua numpy thay vi
                # de no lam nhieu log.
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med = np.nanmedian(window, axis=0)  # trung vi tung cot (bo qua NaN)
                mad = np.nanmedian(np.abs(window - med), axis=0) * cfg.mad_scale
            median_out.loc[row_key] = med
            mad_out.loc[row_key] = mad
            valid_out.loc[row_key] = True

    return BaselineResult(median=median_out, mad=mad_out, is_valid=valid_out)


def peer_group_baseline(
    wide: pd.DataFrame,
    cell_to_peer_group: pd.Series,
    cfg: CFSCDConfig,
) -> BaselineResult:
    """Baseline "cheo" (cross-sectional): thay vi dung lich su cua CHINH
    cell do, ham nay tinh baseline tu CAC CELL KHAC CUNG NHOM PEER (cung
    band/cong nghe) trong CUNG MOT NGAY.

    Day la co che du phong cho cac cell chua co du lich su rieng (vi du
    tram moi lap dat) - dung trong kich ban "Overshoot" cua thuat toan:
    van can danh gia chinh xac duoc ngay ca voi mot tram moi hoan toan
    chua co ngay nao trong qua khu, bang cach so sanh no voi "mat bang
    chung" cua nhung cell tuong tu (cung loai bang tan/cong nghe) dang
    hoat dong binh thuong trong cung thoi diem.
    """
    # Ghep them cot "peer_group" (vi du: band+tech) vao bang dac trung, de
    # co the gom nhom theo (peer_group, ngay) thay vi theo tung cell.
    df = wide.join(cell_to_peer_group.rename("peer_group"))
    median_out = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    mad_out = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    valid_out = pd.Series(False, index=wide.index)

    # Voi moi (nhom peer, ngay), gom TAT CA cac cell trong nhom do o ngay
    # do lai thanh mot "mau" chung, roi tinh trung vi/MAD tren mau chung
    # nay - ket qua giong nhau cho MOI cell trong cung nhom/ngay (vi
    # baseline nay khong phan biet tung cell rieng le, ma dai dien cho ca
    # nhom).
    for (peer_group, date), sub in df.groupby(["peer_group", df.index.get_level_values("date")]):
        feature_cols = wide.columns
        values = sub[feature_cols].to_numpy(dtype=float)
        if values.shape[0] < cfg.min_baseline_days:
            # So luong cell trong nhom peer (cung ngay) qua it -> khong du
            # tin cay de lam "mat bang chung", bo qua to hop (peer_group, ngay) nay.
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(values, axis=0)
            mad = np.nanmedian(np.abs(values - med), axis=0) * cfg.mad_scale
        # Gan CUNG mot gia tri baseline (med, mad) cho MOI cell trong nhom
        # peer o ngay nay.
        for cell_id in sub.index.get_level_values("cell_id"):
            row_key = (cell_id, date)
            median_out.loc[row_key] = med
            mad_out.loc[row_key] = mad
            valid_out.loc[row_key] = True

    return BaselineResult(median=median_out, mad=mad_out, is_valid=valid_out)
