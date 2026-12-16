"""Buoc 5 cua CF-SCD: Phan tich nguyen nhan goc va de xuat xu ly
(Root Cause Analysis & Recommendation).

Voi moi cap (cell, ngay) da duoc buoc 4 (detection.py) xac nhan la bat
thuong, module nay thuc hien 3 viec:
  1. Xem cac cell LAN CAN co cung bat thuong trong CUNG NGAY khong - de
     phan biet su co CUC BO (chi mot cell) voi su co DIEN RONG (vi du mat
     dien ca khu vuc, hoac thay doi cau hinh mang quy mo lon).
  2. Cham diem mau hinh bien dong cua fingerprint theo mot "thu vien luat
     chuyen gia" nho, ung voi 5 kich ban bat thuong dien hinh cua thuat
     toan (Outage - mat song, Shadowing - che chan, Tilt/Power drift - sai
     lech tilt/cong suat, Azimuth drift - sai lech huong anten, Overshoot
     - vung phu vuot thiet ke).
  3. Tang diem cho nguyen nhan nao TRUNG KHOP voi mot Alarm (canh bao phan
     cung/he thong) thuc su xay ra gan thoi diem do, de tang do tin cay.

Thu vien luat (``_score_patterns``, ``RECOMMENDATIONS``, ``ALARM_BOOST``)
duoc viet bang Python thuan (khong dung mo hinh hoc may), de day chinh la
"hien vat" (artifact) duoc chinh sua dan khi phan hoi Human-in-the-loop o
buoc 7 tich luy - ky su co the dieu chinh trong so/nguong trong cac ham
nay khi co ket qua xac minh thuc te, ma KHONG can dung cham den code phat
hien o buoc 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import CFSCDConfig
from .detection import EffectiveBaseline

# Cau khuyen nghi xu ly ung voi tung nguyen nhan (hien thi truc tiep cho
# ky su van hanh trong bang canh bao/dashboard).
RECOMMENDATIONS = {
    "OUTAGE": "Kiem tra nguon dien / RRU / truyen dan tai tram; dieu phoi xu ly khan cap.",
    "SHADOWING": "Khao sat thuc dia huong bi che chan; theo doi tien trien, can nhac dieu chinh tilt/cong suat hoac bo sung tram.",
    "TILT_POWER_DRIFT": "Kiem tra cau hinh tilt/cong suat phat so voi thiet ke; doi chieu lich thay doi tham so gan nhat.",
    "AZIMUTH_DRIFT": "Kiem tra co hoc anten (huong lap dat thuc te so voi cau hinh); danh gia anh huong thoi tiet/va cham.",
    "OVERSHOOT": "Doi chieu voi nhom cell cung dai/tan/cong nghe; can nhac dieu chinh tilt/cong suat de giam nhieu chong lan.",
    "NEIGHBOR_CHANGE": "Vung phuc vu bi cell lan can/tram moi chiem (song cua cell khong yeu di): kiem tra tram moi, tham so "
                       "handover/CIO/neighbor gan day; neu la thay doi co chu dich thi xac nhan lam chuan moi.",
    "UL_INTERFERENCE": "Kiem tra nhieu uplink (RSSI/PUSCH interference, nguon nhieu ngoai), tham so p0/alpha; "
                       "doi chieu PM counter UL tren ENM.",
    # G3: diem nguyen nhan hang dau qua thap
    "UNDETERMINED": "Chua du bang chung de ket luan nguyen nhan: xem nguyen nhan du doan (top_cause_guess), "
                    "vi tri suy giam va lich su cell; kiem tra tai cho neu canh bao keo dai.",
}

# D2: tu khoa ten tham so trong lich su thay doi cau hinh (ENM CM) -> cac
# nguyen nhan duoc cong diem khi co thay doi trong 3 ngay truoc canh bao.
CM_BOOST = [
    (("tilt", "power", "crsgain", "txpower", "pmax", "referencesignalpower"), ("TILT_POWER_DRIFT", "OVERSHOOT"), 0.25),
    (("azimuth", "bearing", "sector"), ("AZIMUTH_DRIFT",), 0.3),
    (("cio", "cellindividualoffset", "qoffset", "hysteresis", "a3offset", "a5", "relation", "neighbor",
      "externaleutrancell", "handover"), ("NEIGHBOR_CHANGE",), 0.3),
    (("pzero", "p0nominal", "alpha", "ulpower"), ("UL_INTERFERENCE",), 0.2),
]

# Khi mot Alarm loai nay xuat hien gan thoi diem bat thuong, cong them
# "amount" diem cho nguyen nhan tuong ung (0.35 tren thang 0-1) - vi day
# la bang chung TRUC TIEP tu he thong canh bao thiet bi, dang tin cay hon
# suy luan don thuan tu hinh dang fingerprint.
ALARM_BOOST = {
    "CELL_OUTAGE": ("OUTAGE", 0.35),
    "TX_POWER_LOW": ("TILT_POWER_DRIFT", 0.35),
}


@dataclass
class NeighborIndex:
    """Anh xa cell_id -> danh sach cell_id cua cac TRAM lan can (khong gom
    chinh tram cua no), dung de tinh ty le "bat thuong dien rong" o ham
    diagnose_alerts.
    """

    cell_to_neighbors: Dict[str, List[str]]


def build_neighbor_index(cells: pd.DataFrame, cfg: CFSCDConfig) -> NeighborIndex:
    """Xay dung chi muc lan can dia ly: voi moi tram (site), tim ra toi da
    ``cfg.n_neighbors`` tram GAN NHAT trong ban kinh ``cfg.neighbor_radius_m``,
    roi gop tat ca cac cell thuoc cac tram lan can do lai thanh danh sach
    "cell lan can" cho tung cell.

    Dung cKDTree (cay k-chieu cua scipy) de tim lang gieng gan nhat hieu
    qua ve mat tinh toan, thay vi so sanh khoang cach tung cap tram mot
    (vong lap O(n^2)).
    """
    # Moi tram (site) chi lay MOT dong dai dien (toa do x_m, y_m) - nhieu
    # cell co the chung mot tram (cac huong/sector khac nhau cua cung mot
    # vi tri lap dat).
    sites = cells.drop_duplicates("site_id")[["site_id", "x_m", "y_m"]].reset_index(drop=True)
    tree = cKDTree(sites[["x_m", "y_m"]].to_numpy())
    site_neighbors: Dict[str, List[str]] = {}
    for i, row in sites.iterrows():
        # Truy van k tram gan nhat (k = n_neighbors+1 vi ban than tram do
        # cung se la mot trong cac ket qua gan nhat - voi khoang cach = 0).
        dist, idx = tree.query([row["x_m"], row["y_m"]], k=min(cfg.n_neighbors + 1, len(sites)))
        idx = np.atleast_1d(idx)
        dist = np.atleast_1d(dist)
        # Loc: chi giu tram nam trong ban kinh cho phep VA khac chinh no
        # (tranh tram tu coi minh la "lan can cua chinh minh").
        keep = [sites.loc[j, "site_id"] for j, d in zip(idx, dist) if d <= cfg.neighbor_radius_m and sites.loc[j, "site_id"] != row["site_id"]]
        site_neighbors[row["site_id"]] = keep

    # Gom cac cell theo tram (mot tram co the co nhieu cell/sector).
    cells_by_site = cells.groupby("site_id")["cell_id"].apply(list).to_dict()
    cell_to_neighbors: Dict[str, List[str]] = {}
    for _, row in cells.iterrows():
        # "Cell lan can" cua mot cell = TAT CA cac cell (moi huong/sector)
        # thuoc cac tram lan can voi tram cua cell do - khong gioi han
        # chinh xac theo tung sector, chi theo vi tri tram.
        neighbor_sites = site_neighbors.get(row["site_id"], [])
        neigh_cells: List[str] = []
        for s in neighbor_sites:
            neigh_cells.extend(cells_by_site.get(s, []))
        cell_to_neighbors[row["cell_id"]] = neigh_cells
    return NeighborIndex(cell_to_neighbors=cell_to_neighbors)


def _wrap_deg(d):
    """Dua mot do lech goc ve khoang [-180, 180) do - vi goc 350 do va 10
    do thuc chat chi cach nhau 20 do (di qua moc 0/360), khong phai 340 do
    neu tru truc tiep."""
    return (d + 180.0) % 360.0 - 180.0


def _score_patterns(
    row: pd.Series,
    peak_shift_deg: float,
    dir_imbalance_delta: float,
    frac_degraded: float,
    frac_improved: float,
    baseline_source: str,
) -> Dict[str, float]:
    """Trai tim cua "thu vien luat chuyen gia": voi MOT (cell, ngay) bat
    thuong, tra ve diem so (0-1, cang cao cang co kha nang dung) cho TUNG
    nguyen nhan trong 5 nguyen nhan co the. Diem duoc tinh bang cong thuc
    tuyen tinh co trong so tren cac dac trung da tinh san (rsrp_drop,
    radius_change, ssi, phan tram sector cai thien/xau di...) - KHONG dung
    mo hinh hoc may, de de giai thich va de chinh sua thu cong.

    Logic phan biet nguyen nhan dua tren "dau hieu rieng" cua tung loai
    (xem chu thich tai tung khoi tinh diem ben duoi), khong chi dua vao do
    lon bien dong noi chung - day la diem mau chot de phan biet chinh xac
    cac nguyen nhan CO VE GIONG NHAU (vi du Shadowing vs Azimuth drift deu
    lam SSI giam, nhung mot ben chi MAT tin hieu con ben kia PHAN PHOI LAI
    tin hieu).
    """
    rsrp_drop = max(row.get("rsrp_drop_db", 0.0) or 0.0, 0.0)
    radius_change_signed = row.get("radius_change_signed", 0.0) or 0.0
    radius_change = abs(radius_change_signed)
    sample_drop = max(row.get("sample_drop_pct", 0.0) or 0.0, 0.0)
    ssi = row.get("ssi", 1.0)
    ssi = 1.0 if pd.isna(ssi) else ssi
    shape_changed = 1.0 - max(min(ssi, 1.0), -1.0)  # 0 = hinh dang giong het baseline, toi da 2 = doi nguoc hoan toan

    scores: Dict[str, float] = {}

    # --- OUTAGE (mat song/mat nguon): dau hieu chinh la SO MAU DO SUT
    # GIAM MANH (gan nhu khong con UE nao do duoc cell), cong them tin
    # hieu con lai (neu co) rat yeu. ---
    scores["OUTAGE"] = float(np.clip(0.7 * min(sample_drop / 0.6, 1.5) + 0.3 * min(rsrp_drop / 15.0, 1.5), 0, 1))

    # --- SHADOWING (che chan vung phu): mot/vai huong (sector) bi xau di
    # ro ret, phan con lai cua fingerprint KHONG DOI - diem mau chot la
    # KHONG CO huong nao duoc CAI THIEN (vi day chi la vat can che tin
    # hieu, khong phai nang luong duoc "chuyen huong" sang noi khac), day
    # la diem phan biet voi Azimuth drift ben duoi.
    localized_shape_change = 0.05 < frac_degraded < 0.6 and radius_change < 0.20 and sample_drop < 0.3
    no_gain_elsewhere = frac_improved < 0.05
    scores["SHADOWING"] = float(
        np.clip(
            0.45 * min(frac_degraded / 0.3, 1.2)
            + 0.25 * min(rsrp_drop / 10.0, 1.2)
            + 0.2 * (1 if localized_shape_change else 0)
            + 0.1 * (1 if no_gain_elsewhere else 0),
            0,
            1,
        )
    )

    # --- TILT/POWER DRIFT (sai lech goc nga/cong suat phat): dau hieu la
    # ban kinh vung phu BI THU HEP (xuong tilt qua sau lam tin hieu khong
    # vuon xa) DI KEM voi RSRP giam dong thoi (ca hai cung xay ra, khac
    # voi Outage chi giam sample_count). ---
    radius_change_ref = cfg_default.rule_radius_change_pct
    shrink = max(-radius_change_signed, 0.0)  # chi tinh phan BAN KINH CO LAI (am), bo qua neu ban kinh dang mo rong
    scores["TILT_POWER_DRIFT"] = float(
        np.clip(0.5 * min(shrink / radius_change_ref, 1.5) + 0.5 * min(rsrp_drop / 8.0, 1.5), 0, 1)
    )

    # --- AZIMUTH DRIFT (lech huong anten): tin hieu bi PHAN PHOI LAI, chu
    # khong chi mat di - mot so huong XAU DI trong khi mot so huong khac
    # LAI DUOC CAI THIEN (vi bup song chinh cua anten da xoay sang huong
    # khac). Day la ly do frac_improved (ty le sector duoc cai thien) la
    # yeu to co trong so lon nhat (0.4) trong cong thuc nay. ---
    # Lech azimuth = tin hieu PHAN BO LAI: co huong tot len THI PHAI co huong
    # xau di (``redistribution``), va ban kinh gan nhu giu nguyen. Ban kinh
    # gian manh la dau hieu cua Overshoot chu khong phai lech huong, nen
    # diem Azimuth bi giam theo muc gian ban kinh.
    growth = max(radius_change_signed, 0.0)  # chi tinh phan BAN KINH MO RONG (duong)
    redistribution = min(frac_improved, frac_degraded)
    radius_penalty = 1.0 - 0.6 * min(growth / (2 * radius_change_ref), 1.0)
    scores["AZIMUTH_DRIFT"] = radius_penalty * (
        0.3 * min(frac_improved / 0.2, 1.2)
        + 0.2 * min(redistribution / 0.1, 1.2)
        + 0.25 * min(abs(peak_shift_deg) / 45.0, 1.2)
        + 0.15 * min(max(dir_imbalance_delta, 0) / 10.0, 1.2)
        + 0.1 * min(shape_changed / 0.4, 1.2)
    )

    # --- OVERSHOOT (vung phu vuot thiet ke): ban kinh hieu dung MO RONG so
    # voi baseline (rieng hoac nhom peer) VA RSRP tot len RONG KHAP (it huong
    # xau di). Baseline nhom peer (tram moi, chua co lich su rieng) duoc cong
    # them diem thuong (peer_bonus) - tinh huong dien hinh cua nguyen nhan nay. ---
    peer_bonus = 0.15 if baseline_source == "peer" else 0.0
    rsrp_gain = max(-(row.get("rsrp_drop_db", 0.0) or 0.0), 0.0)
    broad_gain = frac_improved * (1.0 - min(frac_degraded / 0.3, 1.0))
    scores["OVERSHOOT"] = (
        0.6 * min(growth / radius_change_ref, 1.5)
        + 0.2 * min(broad_gain / 0.3, 1.2)
        + 0.1 * min(rsrp_gain / 3.0, 1.2)
        + peer_bonus
    )

    # --- NEIGHBOR_CHANGE (D2): vung phuc vu CO LAI vi cell lan can / tram moi
    # "lay" mot phan vung (UE o vung xa chuyen sang cell khac), nhung song cua
    # chinh cell KHONG yeu di: RSRP trung binh va RSRP theo tung huong gan nhu
    # giu nguyen (khac Tilt/Power: co lai KEM RSRP giam). Lop radio (cell van
    # duoc do nhu ung vien) giu so mau trong khi lop serving sut -> bang
    # chung manh; lop radio cung sut -> nguoc lai. ---
    ctx = row.get("_ctx") or {}
    shrink_n = min(shrink / radius_change_ref, 1.5)
    radio_term = 0.0
    rr = ctx.get("radio_sample_ratio")
    if rr is not None and not pd.isna(rr) and sample_drop >= 0.15:
        radio_term = 0.3 if rr >= 0.8 else (-0.3 if rr < 0.6 else 0.0)
    bin_abs = ctx.get("bin_abs_delta_db")
    if bin_abs is not None and not pd.isna(bin_abs):
        # Co dac trung muc o: UE "rut vao trong" (khoang cach trung binh giam)
        # va/hoac mat mau, trong khi RSRP tung o gan nhu khong doi.
        inward = max(-ctx.get("mean_dist_shift", 0.0), 0.0)
        stable_bins = 1.0 - min(max(bin_abs - 1.5, 0.0) / 3.0, 1.0)
        moved = max(min(inward / 0.08, 1.5), min(ctx.get("mass_shift", 0.0) / 0.15, 1.2) * min(sample_drop / 0.15, 1.0))
        scores["NEIGHBOR_CHANGE"] = (0.5 * moved * stable_bins + 0.3 * stable_bins * min(moved, 1.0)
                                     + 0.2 * min(shrink_n, 1.0) * stable_bins
                                     + radio_term + (0.3 if ctx.get("new_neighbor") else 0.0))
        # RSRP tung o khong doi -> khong phai song cua chinh cell thay doi
        # (anten/cong suat/huong/che chan): giam cac nguyen nhan do.
        damp = 1.0 - 0.5 * stable_bins * min(moved, 1.0)
        for c in ("AZIMUTH_DRIFT", "TILT_POWER_DRIFT", "SHADOWING"):
            scores[c] *= damp
    else:
        stable_rsrp = 1.0 if rsrp_drop <= 1.5 else max(0.0, 1.0 - (rsrp_drop - 1.5) / 4.0)
        no_bin_loss = 1.0 - min(frac_degraded / 0.2, 1.0)
        scores["NEIGHBOR_CHANGE"] = (0.4 * shrink_n + min(shrink_n, 1.0) * (0.25 * stable_rsrp + 0.15 * no_bin_loss)
                                     + radio_term + (0.3 if ctx.get("new_neighbor") else 0.0))
    if radio_term > 0:
        # lop radio con nguyen -> khong phai anten/cong suat cua chinh cell
        scores["TILT_POWER_DRIFT"] *= 0.7

    # --- Nhom F: ho so theo khoang cach (F1) va dich chuyen mau (F2) ---
    def _num(k):
        v = row.get(k)
        return 0.0 if v is None or pd.isna(v) else float(v)

    radial = max(-_num("radial_inner_db"), -_num("radial_outer_db"), abs(_num("radial_slope_db")), 0.0)
    if radial > 0:
        # Song cua chinh cell doi DEU theo khoang cach (moi huong): tilt/cong
        # suat; khong phai tram khac lay vung (RSRP tung o khi do khong doi).
        broad = 1.0 - min(max(frac_degraded - frac_improved, 0.0), 0.6) / 0.6 * 0.5 if frac_degraded < 0.6 else 1.0
        # mat mau manh -> mat song (RSRP mau con lai giam moi noi), khong cong
        scores["TILT_POWER_DRIFT"] += 0.4 * min(radial / 5.0, 1.2) * broad * (1.0 - min(sample_drop / 0.4, 1.0))
        scores["NEIGHBOR_CHANGE"] = scores.get("NEIGHBOR_CHANGE", 0.0) * (1.0 - 0.6 * min(radial / 4.0, 1.0))
    if bool(row.get("shift_flag", False)):
        stable = 1.0 if _num("shift_rsrp_delta_db") > -1.5 else 0.5
        scores["NEIGHBOR_CHANGE"] = scores.get("NEIGHBOR_CHANGE", 0.0) + 0.4 * min(
            _num("shift_mass_lost") / 0.15, 1.2) * stable * (1.0 - min(radial / 4.0, 1.0))

    # --- Nhom H4: xu huong theo o trong 14 ngay (thay doi tu tu ma baseline
    # truot da hap thu): cum o giam deu + (khong) co o tang deu ---
    t_bins = _num("trend_n_bins")
    if t_bins > 0 and _num("trend_total_db") < 0:
        # mat mau manh: cum xu huong chi la phan ruoi cua mat song
        tdown = min(-_num("trend_total_db") / 6.0, 1.2) * min(t_bins / 3.0, 1.0) * (1.0 - min(sample_drop / 0.4, 1.0))
        # o tang phai CAN XUNG voi o giam (xoay: mat ben nay, duoc ben kia);
        # vai o tang le te ben canh cum giam lon = nhieu, khong phai xoay
        n_up = _num("trend_up_bins")
        up = min(n_up / 3.0, 1.0) * float(np.clip((n_up / max(t_bins, 1.0) - 0.3) / 0.4, 0.0, 1.0))
        # mot phia giam, phia kia tang = bup song xoay; chi giam = vat can
        scores["AZIMUTH_DRIFT"] += 0.45 * tdown * up
        scores["SHADOWING"] = scores["SHADOWING"] * (1.0 - 0.5 * up) + 0.4 * tdown * (1.0 - up)

    # --- Nhom H5: cum suy giam cuc bo (Ring x Direction) hep theo huong, khong
    # mat mau, khong co huong tot len -> vat can. Truoc day SHADOWING chi dung
    # ty le huong xau di (bang Direction, 30 do) nen cum nho/vua (vd. so voi
    # tham chieu 4 tuan) cho diem rat thap -> "Chua xac dinh". ---
    l_bins = _num("local_n_bins")
    if l_bins > 0 and _num("local_drop_db") < 0:
        d0, d1 = _num("local_dir_start_deg"), _num("local_dir_end_deg")
        span = (d1 - d0) % 360.0 or 360.0
        narrow = 1.0 - float(np.clip((span - 120.0) / 120.0, 0.0, 1.0))
        loc = min(-_num("local_drop_db") / 8.0, 1.2) * min(l_bins / 3.0, 1.0) * narrow
        n_lup = _num("local_up_bins")
        bal = min(n_lup / 3.0, 1.0) * float(np.clip((n_lup / l_bins - 0.2) / 0.3, 0.0, 1.0))
        keep = (1.0 - min(sample_drop / 0.4, 1.0)) * (1.0 - min(frac_improved / 0.15, 1.0)) * (1.0 - bal)
        scores["SHADOWING"] += 0.35 * loc * keep
        # cum giam + cum tang can xung = bup song xoay
        scores["AZIMUTH_DRIFT"] += 0.35 * loc * bal
        scores["SHADOWING"] *= 1.0 - 0.4 * bal

    # --- UL_INTERFERENCE (D2, can KPI): ty le gioi han cong suat UL tang
    # hoac PUSCH SINR giam ro so voi baseline trong khi RSRP (duong xuong)
    # khong giam dang ke. ---
    ul_d = ctx.get("ul_restrict_delta")
    sinr_d = ctx.get("pusch_sinr_delta")
    ul_d = 0.0 if ul_d is None or pd.isna(ul_d) else ul_d
    sinr_d = 0.0 if sinr_d is None or pd.isna(sinr_d) else sinr_d
    if ul_d > 0 or sinr_d < 0:
        scores["UL_INTERFERENCE"] = (0.5 * min(max(ul_d, 0) / 0.15, 1.2) + 0.3 * min(max(-sinr_d, 0) / 4.0, 1.2)
                                     + (0.2 if rsrp_drop < 2.0 else 0.0)) * (1.0 if (ul_d >= 0.05 or sinr_d <= -2) else 0.3)
    else:
        scores["UL_INTERFERENCE"] = 0.0

    # Diem tho (chua chan tran) dung de XEP HANG - tranh hoa khi nhieu
    # nguyen nhan cung cham tran 1,0 (truoc day nguyen nhan dung truoc trong
    # danh sach luon thang khi hoa). Diem hien thi van chan trong [0, 1].
    raw = {k: float(v) for k, v in scores.items()}
    scores = {k: float(np.clip(v, 0, 1)) for k, v in raw.items()}
    scores["_raw"] = raw
    return scores


# Duoc _score_patterns() dung de doc cac nguong dang cau hinh (vi du
# radius_change_pct) - duoc gan lai (ghi de) o dau diagnose_alerts() moi
# lan goi, de ham _score_patterns khong can nhan them tham so cfg rieng
# (tranh phai sua lai toan bo chu ky goi ham chi de truyen them mot tham so).
cfg_default = CFSCDConfig()


def diagnose_alerts(
    alert_keys: List[tuple],
    detection: pd.DataFrame,
    scalar: pd.DataFrame,
    direction: pd.DataFrame,
    direction_baseline: EffectiveBaseline,
    cells: pd.DataFrame,
    alarms: pd.DataFrame,
    neighbors: NeighborIndex,
    anomaly_lookup: Dict[tuple, bool],
    cfg: CFSCDConfig,
    scalar_baseline: Optional[pd.DataFrame] = None,
    cm_changes: Optional[pd.DataFrame] = None,
    ring_direction: Optional[pd.DataFrame] = None,
    rd_baseline: Optional[EffectiveBaseline] = None,
    first_seen: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Ham chinh cua buoc 5: nhan danh sach cac (cell, ngay) da bi danh
    dau bat thuong o buoc 4 (``alert_keys``), tra ve MOT bang ket qua chan
    doan cho tung dong - gom nguyen nhan hang dau/thu nhi va do tin cay,
    de xuat xu ly, pham vi anh huong (cuc bo/dien rong) va cac Alarm da
    doi chieu khop.
    """
    global cfg_default
    cfg_default = cfg  # cap nhat de _score_patterns() doc dung nguong cua lan chay nay

    n_dirs = cfg.n_direction_sectors
    sector_width = 360.0 / n_dirs
    mean_cols = [f"dir_{i}_mean" for i in range(n_dirs)]
    dens_cols = [f"dir_{i}_density" for i in range(n_dirs)]

    # D2: cell xuat hien LAN DAU sau ngay dau ky du lieu = tram/cell moi.
    if first_seen is None:
        first_seen = scalar.reset_index().groupby("cell_id")["date"].min() if len(scalar) else pd.Series(
            dtype="datetime64[ns]")
    d0 = first_seen.min() if len(first_seen) else None
    cm = None
    if cm_changes is not None and len(cm_changes):
        cm = cm_changes.assign(cell_id=cm_changes["cell_id"].astype(str),
                               changed_at=pd.to_datetime(cm_changes["changed_at"]),
                               _p=cm_changes["parameter"].astype(str).str.lower())

    def _ratio(key, col):
        if scalar_baseline is None or col not in scalar.columns or key not in scalar.index:
            return None
        b = scalar_baseline[col].get(key, np.nan) if col in scalar_baseline else np.nan
        v = scalar.at[key, col]
        return None if pd.isna(b) or b <= 0 or pd.isna(v) else float(v / b)

    def _delta(key, col):
        if scalar_baseline is None or col not in scalar.columns or key not in scalar.index or col not in scalar_baseline:
            return None
        b = scalar_baseline[col].get(key, np.nan)
        v = scalar.at[key, col]
        return None if pd.isna(b) or pd.isna(v) else float(v - b)

    # D2: dac trung muc O (vong x huong) - phan biet "UE chuyen sang cell
    # khac" (mat do o xa giam, RSRP tung o KHONG doi) voi thay doi song cua
    # chinh cell (RSRP tung o thay doi).
    n_rd = len(cfg.ring_edges_m) * n_dirs
    rd_mean_cols = [f"rd_{i}_mean" for i in range(n_rd)]
    rd_dens_cols = [f"rd_{i}_density" for i in range(n_rd)]
    edges = list(cfg.ring_edges_m)
    centers = np.array([(edges[r] + edges[r + 1]) / 2 if r + 1 < len(edges) else edges[r] * 1.25
                        for r in range(len(edges))])
    bin_dist = np.repeat(centers, n_dirs)
    have_rd = (ring_direction is not None and rd_baseline is not None
               and set(rd_mean_cols) <= set(ring_direction.columns))

    def _bin_features(key):
        if not have_rd or key not in ring_direction.index or key not in rd_baseline.median.index:
            return {}
        cm_ = ring_direction.loc[key, rd_mean_cols].to_numpy(float)
        cd_ = ring_direction.loc[key, rd_dens_cols].to_numpy(float)
        bm_ = rd_baseline.median.loc[key, rd_mean_cols].to_numpy(float)
        bd_ = rd_baseline.median.loc[key, rd_dens_cols].to_numpy(float)
        cd_ = np.nan_to_num(cd_)
        bd_ = np.nan_to_num(bd_)
        if cd_.sum() <= 0 or bd_.sum() <= 0:
            return {}
        cd_, bd_ = cd_ / cd_.sum(), bd_ / bd_.sum()
        both = (cd_ > 0.002) & (bd_ > 0.002) & ~np.isnan(cm_) & ~np.isnan(bm_)
        delta = cm_[both] - bm_[both]
        wts = np.minimum(cd_[both], bd_[both])
        med_abs = float(np.average(np.abs(delta), weights=wts)) if both.any() else np.nan
        base_d = float((bd_ * bin_dist).sum())
        cur_d = float((cd_ * bin_dist).sum())
        return dict(bin_abs_delta_db=med_abs, mean_dist_shift=(cur_d - base_d) / base_d if base_d > 0 else 0.0,
                    mass_shift=0.5 * float(np.abs(cd_ - bd_).sum()))

    rows = []
    for cell_id, date in alert_keys:
        key = (cell_id, date)
        if key not in detection.index:
            continue
        det_row = detection.loc[key]
        scal_row = scalar.loc[key] if key in scalar.index else pd.Series(dtype=float)

        # Lay Direction Feature HIEN TAI va BASELINE cua cell nay (dung de
        # phat hien dau hieu "phan phoi lai tin hieu" cua Azimuth drift).
        curr_dir = direction.loc[key, mean_cols] if key in direction.index else pd.Series(np.nan, index=mean_cols)
        curr_dens = direction.loc[key, dens_cols] if key in direction.index else pd.Series(0.0, index=dens_cols)
        base_dir = direction_baseline.median.loc[key, mean_cols] if key in direction_baseline.median.index else pd.Series(np.nan, index=mean_cols)

        curr_valid = curr_dens.to_numpy() > 0
        peak_shift_deg = 0.0
        dir_imbalance_delta = 0.0
        frac_degraded = 0.0
        frac_improved = 0.0
        if curr_valid.any() and not curr_dir.isna().all() and not base_dir.isna().all():
            curr_arr = curr_dir.to_numpy(dtype=float)
            base_arr = base_dir.to_numpy(dtype=float)
            # Chi xet cac sector CO du lieu o CA hien tai VA baseline.
            valid_both = curr_valid & ~np.isnan(curr_arr) & ~np.isnan(base_arr)
            if valid_both.any():
                # Sector co RSRP cao nhat (sector "dinh") - hien tai va baseline.
                curr_peak = np.nanargmax(np.where(valid_both, curr_arr, -np.inf))
                base_peak = np.nanargmax(np.where(valid_both, base_arr, -np.inf))
                # peak_shift_deg: "dinh" tin hieu da dich chuyen bao nhieu
                # do - dau hieu truc tiep cho Azimuth drift (anten xoay huong).
                peak_shift_deg = _wrap_deg((curr_peak - base_peak) * sector_width)
                # dir_imbalance_delta: do "chenh lech" (max - min) giua cac
                # sector co tang len khong so voi baseline - tang len
                # nghia la phan bo tin hieu theo huong dang tro nen MAT CAN
                # BANG hon (mot ben manh han, mot ben yeu han).
                dir_imbalance_delta = float(
                    (np.nanmax(curr_arr[valid_both]) - np.nanmin(curr_arr[valid_both]))
                    - (np.nanmax(base_arr[valid_both]) - np.nanmin(base_arr[valid_both]))
                )
                # Voi tung sector, so sanh RSRP hien tai vs baseline:
                # frac_degraded = ty le sector XAU DI ro ret (>6dB);
                # frac_improved = ty le sector DUOC CAI THIEN ro ret (>6dB).
                # Day la 2 chi so then chot de phan biet Shadowing (chi co
                # frac_degraded, khong co frac_improved) voi Azimuth drift
                # (co CA HAI, vi tin hieu duoc "chuyen" tu huong nay sang
                # huong khac).
                delta = curr_arr[valid_both] - base_arr[valid_both]
                frac_degraded = float((delta < -6.0).mean())
                frac_improved = float((delta > 6.0).mean())

        # Baseline dang dung la cua chinh cell ("own") hay cua nhom peer
        # ("peer", khi cell chua du lich su rieng) - anh huong diem
        # Overshoot (xem _score_patterns).
        baseline_source = det_row.get("baseline_source", "own")

        # Ngu canh D2: lop radio, KPI uplink, cell lan can moi xuat hien.
        new_neigh = []
        if d0 is not None:
            for n in neighbors.cell_to_neighbors.get(cell_id, []):
                fs = first_seen.get(n)
                if fs is not None and fs > d0 and date - pd.Timedelta(days=10) <= fs <= date:
                    new_neigh.append(n)
        ctx = dict(
            radio_sample_ratio=_ratio(key, "radio_sample_count"),
            ul_restrict_delta=_delta(key, "ul_pwr_restrict_rate_mean"),
            pusch_sinr_delta=_delta(key, "pusch_sinr_db_mean"),
            new_neighbor=bool(new_neigh),
            **_bin_features(key),
        )
        scores = _score_patterns(
            {**det_row.to_dict(), **scal_row.to_dict(), "_ctx": ctx},
            peak_shift_deg,
            dir_imbalance_delta,
            frac_degraded,
            frac_improved,
            baseline_source,
        )
        raw = scores.pop("_raw")

        # --- Doi chieu Alarm: tim cac Alarm cua CHINH cell nay, co thoi
        # gian hoat dong (raised_at..cleared_at) GIAO VOI khoang +/-2 ngay
        # quanh ngay bat thuong. Neu loai Alarm khop voi mot nguyen nhan
        # da biet (ALARM_BOOST), cong them diem cho nguyen nhan do. ---
        window = alarms[
            (alarms["cell_id"] == cell_id)
            & (alarms["raised_at"] <= date + pd.Timedelta(days=2))
            & (alarms["cleared_at"] >= date - pd.Timedelta(days=2))
        ]
        matched_alarms = []
        for _, arow in window.iterrows():
            boost = ALARM_BOOST.get(arow["alarm_type"])
            if boost:
                cause, amount = boost
                scores[cause] = float(np.clip(scores.get(cause, 0.0) + amount, 0, 1))
                raw[cause] = raw.get(cause, 0.0) + amount
                matched_alarms.append(arow["alarm_type"])

        # --- D2: lich su thay doi cau hinh (ENM CM) cua cell trong 3 ngay
        # truoc canh bao: cong diem cho nguyen nhan phu hop voi tham so. ---
        cm_txt = []
        if cm is not None:
            win = cm[(cm["cell_id"] == cell_id) & (cm["changed_at"] <= date + pd.Timedelta(days=1))
                     & (cm["changed_at"] >= date - pd.Timedelta(days=3))]
            for _, crow in win.iterrows():
                cm_txt.append(f"{crow['changed_at']:%Y-%m-%d} {crow['parameter']}"
                              + (f" {crow.get('old_value', '')}->{crow.get('new_value', '')}" if "new_value" in crow else ""))
                for keys, causes, amount in CM_BOOST:
                    if any(k in crow["_p"] for k in keys):
                        for c in causes:
                            scores[c] = float(np.clip(scores.get(c, 0.0) + amount, 0, 1))
                            raw[c] = raw.get(c, 0.0) + amount

        # --- Tuong quan voi cell lan can: neu ty le cell lan can CUNG bat
        # thuong trong CUNG ngay vuot qua nguong, ket luan day la bien dong
        # DIEN RONG (vi du su co nguon dien khu vuc, thay doi cau hinh
        # mang dong loat) thay vi su co RIENG cua tung cell. Khi do, HA
        # THAP dong loat moi diem nguyen nhan "rieng cua cell" xuong 0.7
        # lan (vi cac nguyen nhan trong thu vien nay deu la nguyen nhan
        # CUC BO - mot su co dien rong thuc su can duoc dieu tra rieng,
        # khong phai do loi cua tung cell don le). ---
        neigh_list = neighbors.cell_to_neighbors.get(cell_id, [])
        if neigh_list:
            anomalous_neighbors = sum(1 for n in neigh_list if anomaly_lookup.get((n, date), False))
            neighbor_ratio = anomalous_neighbors / len(neigh_list)
        else:
            neighbor_ratio = 0.0
        spatial_scope = "wide-area" if neighbor_ratio >= cfg.neighbor_corr_threshold else "localized"
        if spatial_scope == "wide-area":
            scores = {k: v * 0.7 for k, v in scores.items()}  # de-prioritize per-cell causes
            raw = {k: v * 0.7 for k, v in raw.items()}

        # Xep hang cac nguyen nhan theo diem giam dan, lay 2 nguyen nhan
        # co diem cao nhat (hang dau va hang nhi) de dua vao ket qua -
        # cung cap ca phuong an du phong neu nguyen nhan hang dau sau nay
        # bi ky su xac minh la sai.
        ranked = sorted(scores.items(), key=lambda kv: (kv[1], raw.get(kv[0], 0.0)), reverse=True)
        top_cause, top_conf = ranked[0]
        second_cause, second_conf = ranked[1] if len(ranked) > 1 else (None, 0.0)

        rows.append(
            dict(
                cell_id=cell_id,
                date=date,
                top_cause=top_cause,
                top_confidence=round(top_conf, 3),
                second_cause=second_cause,
                second_confidence=round(second_conf, 3),
                recommendation=RECOMMENDATIONS.get(top_cause, ""),
                spatial_scope=spatial_scope,
                neighbor_anomaly_ratio=round(neighbor_ratio, 3),
                matched_alarms=",".join(matched_alarms) if matched_alarms else "",
                baseline_source=baseline_source,
                cm_changes="; ".join(cm_txt),
                new_neighbor_cells=",".join(new_neigh),
                radio_sample_ratio=ctx["radio_sample_ratio"],
            )
        )

    return pd.DataFrame(rows)
