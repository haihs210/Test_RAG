"""Bo sinh du lieu tong hop (synthetic) quy mo lon cho pipeline CF-SCD.

He thong thuc te lay UE Report tu co so du lieu Mentor, du lieu ky
thuat/lap dat cell tu he thong quan ly tai nguyen (vi du RIMS) va Alarm tu
nFM (xem ``docs/algorithm_analysis.md`` / README de biet mot loader thuc
te se ket noi vao cung mot pipeline nhu the nao). Khong co nguon nao trong
so nay truy cap duoc tu moi truong phat trien/thu nghiem, nen module nay
tu tao ra du lieu UE Report / cau hinh cell / alarm co TINH CHAT THONG KE
THUC TE (giong du lieu that ve mat phan phoi) voi quy mo tuy y (tu vai
tram den hang trieu dong), dung mot MO HINH LAN TRUYEN SONG (propagation
model) don gian dua tren suy hao theo khoang cach (log-distance) va mau
buc xa anten (antenna radiation pattern) - de phan con lai cua pipeline co
the duoc xay dung, kiem thu va trinh dien day du tu dau den cuoi MA
KHONG CAN du lieu that.

5 kich ban bat thuong duoc dat ten san, bao phu cac "dang loi" dien hinh
ma thuat toan nham phat hien: OUTAGE (mat song), SHADOWING (che chan),
TILT_POWER_DRIFT (sai lech tilt/cong suat), AZIMUTH_DRIFT (sai lech huong
anten), OVERSHOOT (vung phu vuot thiet ke).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0

# Danh sach cac bang tan/cong nghe mo phong, kem "ban kinh thiet ke" dien
# hinh (met) va he so suy hao duong truyen (path-loss exponent - cang
# cao thi tin hieu suy yeu cang nhanh theo khoang cach, dac trung cho
# bang tan cao/do thi dong duc vat can).
BANDS = [
    # (name, tech, typical design radius in meters, path-loss exponent)
    ("B900", "4G", 2200.0, 3.3),
    ("B1800", "4G", 1400.0, 3.5),
    ("B2600", "4G", 900.0, 3.7),
    ("N78", "5G", 700.0, 3.8),
]

# Danh sach ten cac loai kich ban bat thuong co the mo phong (dung lam gia
# tri tham chieu/kiem tra kieu du lieu o cac module khac).
SCENARIO_TYPES = [
    "OUTAGE",
    "SHADOWING",
    "TILT_POWER_DRIFT",
    "AZIMUTH_DRIFT",
    "OVERSHOOT",
    "NEIGHBOR_CHANGE",
    "AZIMUTH_CREEP",
    "SHADOW_GROWTH",
    "NONE",
]


def _wrap_deg(delta: np.ndarray) -> np.ndarray:
    """Dua hieu hai goc (don vi do) ve khoang [-180, 180] - tranh truong
    hop hieu goc qua moc 0/360 bi tinh sai (vi du 350 do va 10 do thuc
    chat chi cach nhau 20 do, khong phai 340 do)."""
    return (delta + 180.0) % 360.0 - 180.0


@dataclass
class ScenarioSpec:
    """Mo ta MOT "kich ban" bat thuong duoc tiem (inject) vao du lieu mo
    phong: cell nao (``cell_id``), loai bat thuong gi (``kind``, mot
    trong SCENARIO_TYPES), bat dau tu ngay thu may (``start_day``, tinh tu
    0), va cac tham so rieng cua tung loai (``params`` - vi du do lech
    tilt, muc suy hao them...).
    """

    cell_id: str
    kind: str
    start_day: int
    params: Dict


def make_cell_topology(
    n_cells: int,
    rng: np.random.Generator,
    n_sites: Optional[int] = None,
    area_km: float = 30.0,
    cells_per_site: int = 3,
) -> pd.DataFrame:
    """Tao mot "mang luoi" cell gia lap, da nha cung cap/da bang tan.

    Cac tram (site) duoc rai ngau nhien tren mot vung hinh vuong; moi tram
    mang 1-3 sector (cell) voi goc phuong vi (azimuth) ngau nhien (phan bo
    deu quanh 360 do). Cac cot tra ve mo phong dung cac thuoc tinh ky
    thuat/lap dat chuan (Cell ID, Site ID, band, PCI, ARFCN, Azimuth,
    Mechanical Tilt, Electrical Tilt, do cao anten, cong suat phat, toa do).
    """
    if n_sites is None:
        n_sites = max(1, n_cells // cells_per_site)

    # Toa do (x,y) cua tung tram, rai deu ngau nhien trong vung
    # [-area_km/2, +area_km/2] km (don vi met, nen nhan 500 = area_km*1000/2).
    site_x = rng.uniform(-area_km * 500, area_km * 500, size=n_sites)
    site_y = rng.uniform(-area_km * 500, area_km * 500, size=n_sites)
    vendors = rng.choice(["Ericsson", "Nokia", "Huawei", "ZTE"], size=n_sites)
    provinces = rng.choice(
        ["Ha Noi", "TP.HCM", "Da Nang", "Hai Phong", "Can Tho"], size=n_sites
    )

    rows = []
    cell_counter = 0
    site_idx = 0
    # Lap qua tung tram, moi tram sinh ra 1-3 cell (sector), cho den khi
    # du so luong cell yeu cau (n_cells).
    while cell_counter < n_cells:
        # So sector cua tram nay: da so tram (xac suat 0.7) co 3 sector
        # (dien hinh cho tram macro 3 sector 120 do), it hon la 2 hoac 1 sector.
        n_sectors = int(rng.choice([1, 2, 3], p=[0.1, 0.2, 0.7]))
        # Chia deu 360 do cho so sector, roi xoay ngau nhien mot goc
        # [0,30) do de cac tram khong deu co huong sector giong het nhau.
        base_azimuths = np.linspace(0, 360, n_sectors, endpoint=False)
        base_azimuths = (base_azimuths + rng.uniform(0, 30)) % 360
        for k in range(n_sectors):
            if cell_counter >= n_cells:
                break
            # Chon ngau nhien MOT bang tan/cong nghe cho cell nay tu danh sach BANDS.
            band, tech, design_radius, plexp = BANDS[rng.integers(0, len(BANDS))]
            cell_counter += 1
            rows.append(
                dict(
                    cell_id=f"CELL{cell_counter:06d}",
                    site_id=f"SITE{site_idx % n_sites:05d}",
                    vendor=vendors[site_idx % n_sites],
                    province=provinces[site_idx % n_sites],
                    band=band,
                    tech=tech,
                    pci=int(rng.integers(0, 504)),       # Physical Cell ID (0-503 theo chuan 3GPP)
                    arfcn=int(rng.integers(1000, 60000)), # ma tan so kenh vo tuyen
                    azimuth_deg=float(base_azimuths[k]),  # huong anten (do, tinh tu Bac theo chieu kim dong ho)
                    mech_tilt_deg=float(rng.uniform(0, 4)),   # goc nga co khi
                    elec_tilt_deg=float(rng.uniform(2, 10)),  # goc nga dien tu
                    antenna_height_m=float(rng.uniform(25, 45)), # do cao anten (met)
                    tx_power_dbm=float(rng.uniform(43, 49)),     # cong suat phat (dBm)
                    beamwidth_h_deg=float(rng.choice([65.0, 90.0])),  # do rong bup song theo phuong ngang
                    beamwidth_v_deg=float(rng.uniform(6, 10)),        # do rong bup song theo phuong doc
                    design_radius_m=design_radius,   # ban kinh phu song thiet ke (tham khao, theo bang tan)
                    path_loss_exponent=plexp,         # he so suy hao duong truyen cua bang tan nay
                    x_m=float(site_x[site_idx % n_sites]),
                    y_m=float(site_y[site_idx % n_sites]),
                )
            )
        site_idx += 1

    cells = pd.DataFrame(rows)
    # peer_group: nhom cac cell "cung loai" (cung bang tan + cong nghe) -
    # dung o baseline.peer_group_baseline() de lam "mat bang chung" so
    # sanh cho cac cell chua du lich su rieng.
    cells["peer_group"] = cells["band"] + "_" + cells["tech"]
    return cells


def pick_scenarios(
    cells: pd.DataFrame,
    rng: np.random.Generator,
    n_per_type: int = 3,
    start_day_range=(18, 24),
    extra_kinds=(),
    creep_start_day_range=(10, 16),
) -> List[ScenarioSpec]:
    """Chon ngau nhien (nhung co chu dich, dam bao DU CA 5 LOAI) mot so
    luong nho cell de "tiem" bat thuong vao, phuc vu minh hoa/kiem thu.

    Voi 4 loai dau (OUTAGE/SHADOWING/TILT_POWER_DRIFT/AZIMUTH_DRIFT): moi
    loai chon ``n_per_type`` cell, bat dau vao mot ngay ngau nhien trong
    khoang ``start_day_range`` (mac dinh ngay 18-24, tuc la DA CO mot
    khoang lich su "binh thuong" truoc do de baseline kip hinh thanh).
    Rieng OVERSHOOT duoc xu ly khac han (xem chu thich ben duoi).
    """
    specs: List[ScenarioSpec] = []
    pool = cells["cell_id"].tolist()
    rng.shuffle(pool)  # tron ngau nhien danh sach cell, roi lay lan luot tu dau - dam bao khong trung cell giua cac loai
    idx = 0
    for kind in ["OUTAGE", "SHADOWING", "TILT_POWER_DRIFT", "AZIMUTH_DRIFT"] + list(extra_kinds):
        for _ in range(n_per_type):
            if idx >= len(pool):
                break
            start_day = int(rng.integers(*(creep_start_day_range if kind in ("AZIMUTH_CREEP", "SHADOW_GROWTH")
                                           else start_day_range)))
            params = {}
            if kind == "SHADOWING":
                # center_bearing: huong trung tam bi che chan (do); extra_loss_db:
                # muc suy hao them do vat can (xem generate_ue_reports).
                params = dict(center_bearing=float(rng.uniform(0, 360)), extra_loss_db=14.0)
            elif kind == "TILT_POWER_DRIFT":
                # extra_tilt_deg: tilt bi lech them bao nhieu do (cui xuong
                # them); power_drop_db: cong suat phat bi sut giam bao nhieu dB.
                params = dict(
                    extra_tilt_deg=float(rng.uniform(3, 7)),
                    power_drop_db=float(rng.uniform(2, 6)),
                )
            elif kind == "NEIGHBOR_CHANGE":
                # Tram moi phat song ve phia center_bearing: UE o xa (> 45% ban
                # kinh thiet ke) trong +/-half_width do chuyen sang tram moi voi
                # xac suat take_prob; song cua cell khong doi (tuy chon, opt-in).
                params = dict(center_bearing=float(rng.uniform(0, 360)), half_width=80.0,
                              min_dist_frac=0.45, take_prob=0.9)
            elif kind == "AZIMUTH_CREEP":
                # Anten XOAY DAN (vd. gio, gia do long): moi ngay them
                # rate_deg_per_day do, toi da max_deg (tuy chon, opt-in).
                params = dict(rate_deg_per_day=float(rng.choice([-1, 1])) * rng.uniform(1.5, 2.5), max_deg=70.0)
            elif kind == "SHADOW_GROWTH":
                # Vat can LON DAN (cong trinh xay dung, cay): suy hao trong dai
                # huong +/-35 do tang rate_db_per_day moi ngay, toi da max_db.
                params = dict(center_bearing=float(rng.uniform(0, 360)), half_width=35.0,
                              rate_db_per_day=float(rng.uniform(0.35, 0.5)), max_db=14.0)
            elif kind == "AZIMUTH_DRIFT":
                # drift_deg: do lech huong anten thuc te so voi cau hinh,
                # co the lech sang trai (-1) hoac phai (+1), do lon 25-60 do.
                params = dict(drift_deg=float(rng.choice([-1, 1])) * rng.uniform(25, 60))
            specs.append(ScenarioSpec(pool[idx], kind, start_day, params))
            idx += 1

    # Overshoot: chon cac cell duoc coi la "moi lap dat", chi duoc cap mot
    # giai doan lich su RAT NGAN (xem generate_ue_reports: history_mask chi
    # gom 3 ngay dau) - buoc RCA phai dung baseline NHOM PEER de danh gia,
    # thay vi dung lich su rieng cua chinh cell (vi lam gi co du lich su).
    for _ in range(n_per_type):
        if idx >= len(pool):
            break
        specs.append(
            ScenarioSpec(
                pool[idx],
                "OVERSHOOT",
                start_day=0,
                params=dict(extra_power_db=float(rng.uniform(6, 10)), uptilt_deg=float(rng.uniform(3, 6))),
            )
        )
        idx += 1
    return specs


def _propagation_rsrp(
    distance_m: np.ndarray,
    bearing_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    tilt_deg: np.ndarray,
    height_m: np.ndarray,
    tx_power_dbm: np.ndarray,
    plexp: np.ndarray,
    beamwidth_h: np.ndarray,
    beamwidth_v: np.ndarray,
    rng: np.random.Generator,
    shadow_sigma_db: float = 6.0,
) -> np.ndarray:
    """Mo hinh lan truyen song don gian: tinh RSRP (muc thu, dBm) tai mot
    UE dua tren khoang cach, huong va cac thong so anten cua cell phuc vu.
    Day la "vat ly gia lap" cot loi khien du lieu tong hop trong giong
    that: RSRP giam dan theo khoang cach (suy hao duong truyen), giam
    them neu UE o ngoai huong chinh cua bup song (ca theo phuong ngang va
    phuong doc), cong them nhieu ngau nhien do che khuat dia hinh (shadow
    fading).

    Tat ca tham so dau vao deu la MANG NUMPY (vector hoa): ham nay tinh
    RSRP cho HANG TRIEU mau cung mot luc, khong dung vong lap Python, nen
    chay rat nhanh ke ca voi du lieu quy mo lon.
    """
    # --- Suy hao duong truyen (path loss) theo mo hinh log-distance ---
    # PL(d) = PL0 + 10*n*log10(d/d0), voi d0=100m la khoang cach tham
    # chieu, PL0=100dB la suy hao tai d0, n la he so suy hao (plexp,
    # khac nhau theo bang tan). clip khoang cach toi thieu 10m de tranh
    # log(0) hoac suy hao am phi ly khi UE qua gan tram.
    d = np.clip(distance_m, 10.0, None)
    d0, pl0 = 100.0, 100.0
    path_loss = pl0 + 10 * plexp * np.log10(d / d0)

    # --- Suy hao do lech huong ngang (horizontal/azimuth pattern loss) ---
    # h_delta: goc lech giua huong UE (bearing_deg) va huong chinh cua
    # anten (azimuth_deg). Mo hinh bup song don gian: suy hao tang theo
    # BINH PHUONG ty le (goc_lech / do_rong_bup_song), cat tran o 25dB
    # (muc suy hao "sau lung" anten thuc te thuong khong vuot qua muc nay).
    h_delta = _wrap_deg(bearing_deg - azimuth_deg)
    h_loss = np.minimum(12.0 * (h_delta / beamwidth_h) ** 2, 25.0)

    # --- Suy hao do lech huong doc (vertical/tilt pattern loss) ---
    # elevation_deg: goc (elevation angle) cua duong thang tu anten toi UE
    # so voi mat phang nam ngang, tinh tu chenh lech chieu cao (chieu cao
    # anten tru di chieu cao UE gia dinh 1.5m) va khoang cach ngang d. So
    # sanh elevation_deg voi goc nga (tilt_deg) cua anten de ra v_delta, roi
    # ap dung cung cong thuc suy hao kieu bup song nhu truc ngang (phan
    # tren) nhung cho mat phang doc, cat tran 20dB.
    elevation_deg = np.degrees(np.arctan2(np.maximum(height_m - 1.5, 1.0), d))
    v_delta = elevation_deg - tilt_deg
    v_loss = np.minimum(12.0 * (v_delta / beamwidth_v) ** 2, 20.0)

    # --- Nhieu ngau nhien do che khuat dia hinh (shadow/log-normal fading) ---
    # Moi mau duoc cong them mot nhieu Gauss doc lap (do lech chuan 6dB
    # theo mac dinh) - mo phong anh huong cua nha cua, cay coi, dia hinh...
    shadow_fading = rng.normal(0.0, shadow_sigma_db, size=d.shape[0])
    rsrp = tx_power_dbm - path_loss - h_loss - v_loss + shadow_fading
    # Gioi han RSRP trong khoang thuc te hop ly cua thiet bi do (tranh gia
    # tri cuc tri phi thuc te tu sai so cong thuc).
    return np.clip(rsrp, -140.0, -44.0)


def generate_ue_reports(
    cells: pd.DataFrame,
    scenarios: List[ScenarioSpec],
    start_date: str,
    n_days: int,
    base_samples_per_cell_day: int,
    rng: np.random.Generator,
    weekend_effect: Optional[Dict] = None,
) -> pd.DataFrame:
    """Sinh bang UE Report (su kien do tin hieu) THEO KIEU VECTOR HOA
    (khong dung vong lap Python tren tung mau).

    Thoi gian chay va bo nho ty le thuan voi tong so dong can sinh
    (n_cells * n_days * base_samples_per_cell_day) - so nay duoc tinh
    truoc, roi dung ``np.repeat`` de "mo rong" du lieu (thay vi vong lap
    Python tung mau mot), nen cac bo du lieu hang trieu dong van sinh duoc
    trong vai giay tren may tinh ca nhan thong thuong.
    """
    scen_by_cell = {s.cell_id: s for s in scenarios}
    dates = pd.date_range(start_date, periods=n_days, freq="D")

    n_cells = len(cells)
    cell_idx_arr = np.arange(n_cells)
    day_idx_arr = np.arange(n_days)
    # Tao luoi (meshgrid) TAT CA cac cap (cell, ngay) co the co - moi cap
    # se la mot "nhom" ma ta can sinh ra base_samples_per_cell_day mau
    # (hoac it hon/nhieu hon neu co kich ban bat thuong, xem ben duoi).
    grid_cell, grid_day = np.meshgrid(cell_idx_arr, day_idx_arr, indexing="ij")
    grid_cell = grid_cell.ravel()
    grid_day = grid_day.ravel()

    # lam (lambda): so mau TRUNG BINH ky vong cho tung cap (cell,ngay),
    # dung lam tham so cho phan phoi Poisson (so mau thuc te se dao dong
    # ngau nhien quanh gia tri nay, giong du lieu luu luong that).
    lam = np.full(grid_cell.shape[0], float(base_samples_per_cell_day))
    for cid, spec in scen_by_cell.items():
        cpos = cells.index[cells["cell_id"] == cid]
        if len(cpos) == 0:
            continue
        ci = cpos[0]
        mask = (grid_cell == ci) & (grid_day >= spec.start_day)
        if spec.kind == "OUTAGE":
            # Mat song: so mau do sut giam con ~3% (gan nhu khong con UE
            # nao bat duoc cell nay) tu ngay bat dau su co.
            lam[mask] *= 0.03
        elif spec.kind == "OVERSHOOT":
            # Cell duoc coi la "vua lap dat": CHI co du lieu trong 3 ngay
            # dau (history_mask), tu ngay thu 3 tro di KHONG CON mau nao -
            # mo phong mot tram that su moi, chua tich luy du lich su de
            # tu baseline rieng, buoc phai dua vao baseline nhom peer.
            history_mask = (grid_cell == ci) & (grid_day < 3)
            lam[(grid_cell == ci)] = 0.0
            lam[history_mask] = base_samples_per_cell_day

    lam = np.maximum(lam, 0.0)
    # Sinh so mau THUC TE cho tung cap (cell,ngay) tu phan phoi Poisson
    # (dang ngau nhien chuan cho "so su kien xay ra trong mot khoang thoi
    # gian co dinh", phu hop mo phong so luot do UE Report/ngay).
    sample_counts = rng.poisson(lam)
    total_rows = int(sample_counts.sum())

    # "Mo rong" (expand) tu danh sach (cell,ngay) + so luong mau thanh
    # TUNG DONG rieng le: np.repeat(i, n) lap lai chi so i dung n lan -
    # day la buoc vector hoa then chot, thay the cho vong lap long nhau
    # (tung cell x tung ngay x tung mau) se rat cham trong Python thuan.
    row_to_flat = np.repeat(np.arange(grid_cell.shape[0]), sample_counts)
    row_cell_idx = grid_cell[row_to_flat]
    row_day_idx = grid_day[row_to_flat]

    # c: bang thuoc tinh cell, da duoc "nhan ban" (lap lai) dung so lan
    # tuong ung voi so mau cua tung cell - moi dong cua c khop CHINH XAC
    # voi mot dong UE Report sap duoc sinh ra.
    c = cells.iloc[row_cell_idx].reset_index(drop=True)
    day_of = row_day_idx

    # Sao chep cac thuoc tinh anten se co the bi "bien dang" boi kich ban
    # bat thuong (ban kinh thiet ke, cong suat, azimuth, tong tilt) -
    # .copy() de khong lam thay doi bang `cells` goc khi sua cho tung mau.
    design_radius = c["design_radius_m"].to_numpy().copy()
    tx_power = c["tx_power_dbm"].to_numpy().copy()
    azimuth = c["azimuth_deg"].to_numpy().copy()
    tilt_total = (c["mech_tilt_deg"] + c["elec_tilt_deg"]).to_numpy().copy()

    # Sinh huong (bearing) ngau nhien deu [0,360) do cho tung mau (vi tri
    # UE phan bo deu quanh tram ve mat huong).
    bearing = rng.uniform(0, 360, size=total_rows)
    # Sinh khoang cach tu phan phoi Gamma (hinh dang 1.6) - cho phan bo
    # "nhieu mau gan tram, thua dan ra xa" giong thuc te (mat do nguoi
    # dung/luu luong cao gan tram hon), ty le theo ban kinh thiet ke cua
    # tung cell (radius_scale).
    radius_scale = design_radius / 1.4
    distance = rng.gamma(shape=1.6, scale=1.0, size=total_rows) * radius_scale

    extra_shadow_loss = np.zeros(total_rows)
    keep = np.ones(total_rows, dtype=bool)

    # Hieu ung cuoi tuan (tuy chon, de kiem thu baseline theo loai ngay):
    # T7/CN UE o xa tram hon (``distance_scale``) va them suy hao trong nha
    # (``extra_loss_db``) tren MOI cell - khong phai su co.
    if weekend_effect:
        is_we = pd.DatetimeIndex(dates.values[day_of]).dayofweek >= 5
        distance[is_we] *= weekend_effect.get("distance_scale", 1.15)
        extra_shadow_loss[is_we] += weekend_effect.get("extra_loss_db", 2.0)

    # --- Ap dung hieu ung cua tung kich ban bat thuong len CAC MAU thuoc
    # ve cell/ngay tuong ung (mask boolean chon dung tap mau can sua) ---
    for cid, spec in scen_by_cell.items():
        cpos = cells.index[cells["cell_id"] == cid]
        if len(cpos) == 0:
            continue
        ci = cpos[0]
        m = (row_cell_idx == ci) & (day_of >= spec.start_day)
        if not m.any():
            continue
        if spec.kind == "OUTAGE":
            # Cac mau con sot lai (rat it, do lam da giam o tren) co tin
            # hieu RAT YEU (+40dB suy hao them) - gan nhu khong dung duoc.
            extra_shadow_loss[m] += 40.0
        elif spec.kind == "SHADOWING":
            # Vat can che chan MOT DAI HUONG quanh center_bearing, VA dai
            # huong nay MO RONG DAN theo thoi gian (half_width tang theo
            # so ngay tu khi bat dau, toi da +10 ngay) - mo phong mot vat
            # can (vi du cong trinh xay dung) ngay cang lon dan.
            days_since = (day_of[m] - spec.start_day).astype(float)
            half_width = 20.0 + np.minimum(days_since, 10.0) * 4.0  # widens over time
            delta = np.abs(_wrap_deg(bearing[m] - spec.params["center_bearing"]))
            in_shadow = delta < half_width
            loss = np.zeros(m.sum())
            loss[in_shadow] = spec.params["extra_loss_db"]
            extra_shadow_loss[m] += loss
        elif spec.kind == "TILT_POWER_DRIFT":
            # Tang them tilt (cui sau hon) VA giam cong suat phat DONG
            # THOI - ca hai cung xay ra la dau hieu dac trung cua loai
            # su co nay (phan biet voi cac loai khac trong rca.py). Giam
            # khoang cach mau 25% de phan anh ban kinh vung phu bi thu hep.
            tilt_total[m] += spec.params["extra_tilt_deg"]
            tx_power[m] -= spec.params["power_drop_db"]
            distance[m] *= 0.75  # downtilt shrinks the effective footprint
        elif spec.kind == "NEIGHBOR_CHANGE":
            p_ = spec.params
            delta = np.abs(_wrap_deg(bearing[m] - p_["center_bearing"]))
            taken = (delta < p_["half_width"]) & (distance[m] > p_["min_dist_frac"] * design_radius[m])
            taken &= rng.random(m.sum()) < p_["take_prob"]
            idx_m = np.flatnonzero(m)
            keep[idx_m[taken]] = False
        elif spec.kind == "AZIMUTH_CREEP":
            days_since = (day_of[m] - spec.start_day).astype(float)
            p_ = spec.params
            rot = np.sign(p_["rate_deg_per_day"]) * np.minimum(np.abs(p_["rate_deg_per_day"]) * days_since, p_["max_deg"])
            azimuth[m] = (azimuth[m] + rot) % 360
        elif spec.kind == "SHADOW_GROWTH":
            days_since = (day_of[m] - spec.start_day).astype(float)
            p_ = spec.params
            delta = np.abs(_wrap_deg(bearing[m] - p_["center_bearing"]))
            loss = np.where(delta < p_["half_width"], np.minimum(p_["rate_db_per_day"] * days_since, p_["max_db"]), 0.0)
            extra_shadow_loss[m] += loss
        elif spec.kind == "AZIMUTH_DRIFT":
            # Huong anten THUC TE lech di so voi gia tri cau hinh (trong
            # bang `cells` goc van giu azimuth_deg CU - chi gia tri dung
            # de MO PHONG VAT LY la bi lech, phan anh dung tinh huong thuc
            # te: cau hinh khong doi nhung lap dat vat ly da xe dich).
            azimuth[m] = (azimuth[m] + spec.params["drift_deg"]) % 360
        elif spec.kind == "OVERSHOOT":
            # Tang cong suat VA giam tilt (ngua len, uptilt) DONG THOI ->
            # vung phu vuon xa hon han thiet ke; nhan khoang cach mau len 1.9 lan.
            tx_power[m] += spec.params["extra_power_db"]
            tilt_total[m] = np.maximum(tilt_total[m] - spec.params["uptilt_deg"], 0.5)
            distance[m] *= 1.9

    # Goi mo hinh lan truyen song (vector hoa, tinh mot luot cho TOAN BO
    # total_rows mau) de ra RSRP "goc" (chua tinh suy hao do vat can tu
    # kich ban Outage/Shadowing).
    rsrp = _propagation_rsrp(
        distance_m=distance,
        bearing_deg=bearing,
        azimuth_deg=azimuth,
        tilt_deg=tilt_total,
        height_m=c["antenna_height_m"].to_numpy(),
        tx_power_dbm=tx_power,
        plexp=c["path_loss_exponent"].to_numpy(),
        beamwidth_h=c["beamwidth_h_deg"].to_numpy(),
        beamwidth_v=c["beamwidth_v_deg"].to_numpy(),
        rng=rng,
    )
    # Tru them suy hao rieng tu kich ban Outage/Shadowing (da tinh o tren,
    # luu trong extra_shadow_loss) - cac kich ban khac (Tilt/Power,
    # Azimuth, Overshoot) da duoc "nhung" truc tiep vao tham so vat ly
    # (tilt, cong suat, azimuth, khoang cach) truoc khi goi ham lan
    # truyen song, nen khong can cong/tru them o day.
    rsrp -= extra_shadow_loss

    df = pd.DataFrame(
        {
            "cell_id": c["cell_id"].to_numpy(),
            "site_id": c["site_id"].to_numpy(),
            "date": dates.values[day_of],
            "distance_m": distance,
            "bearing_deg": bearing,
            "rsrp_dbm": np.clip(rsrp, -140.0, -44.0),
        }
    )
    return df[keep].reset_index(drop=True) if not keep.all() else df


def generate_alarms(
    cells: pd.DataFrame,
    scenarios: List[ScenarioSpec],
    start_date: str,
    n_days: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sinh "luong Alarm" tong hop (trong he thong that se duoc truy van
    qua API tu nFM). Chi mot so loai kich ban moi kem theo Alarm thiet bi
    THUC SU (Outage -> mat song; Tilt/Power drift -> canh bao cong suat
    phat thap) - Shadowing/Azimuth drift la cac van de MOI TRUONG/CO HOC,
    khong tao ra alarm thiet bi tuong ung, giong voi thuc te van hanh."""
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    alarm_map = {
        "OUTAGE": ("CELL_OUTAGE", "Critical"),
        "TILT_POWER_DRIFT": ("TX_POWER_LOW", "Major"),
        "SHADOWING": None,  # environmental, no equipment alarm expected
        "AZIMUTH_DRIFT": None,  # mechanical drift, no equipment alarm expected
        "OVERSHOOT": None,
    }
    rows = []
    aid = 1
    for spec in scenarios:
        mapping = alarm_map.get(spec.kind)
        if mapping is None:
            continue
        alarm_type, severity = mapping
        raised = dates[min(spec.start_day, n_days - 1)]
        # Alarm duoc "xoa" (cleared) sau 1-3 ngay ngau nhien - mo phong
        # thoi gian xu ly/khac phuc su co thiet bi trong thuc te.
        cleared = dates[min(spec.start_day + int(rng.integers(1, 4)), n_days - 1)]
        rows.append(
            dict(
                alarm_id=f"ALM{aid:06d}",
                cell_id=spec.cell_id,
                alarm_type=alarm_type,
                severity=severity,
                raised_at=raised,
                cleared_at=cleared,
            )
        )
        aid += 1
    return pd.DataFrame(rows, columns=["alarm_id", "cell_id", "alarm_type", "severity", "raised_at", "cleared_at"])


def generate_demo_dataset(
    n_cells: int = 300,
    n_days: int = 35,
    base_samples_per_cell_day: int = 800,
    start_date: str = "2026-06-01",
    seed: int = 42,
    extra_kinds=(),
    weekend_effect: Optional[Dict] = None,
):
    """Ham tien ich goi tat ca cac buoc tren theo dung thu tu: tao mang
    luoi cell -> chon kich ban bat thuong -> sinh UE Report -> sinh
    Alarm. ``seed`` co dinh dam bao KET QUA TAI LAP (reproducible) - cung
    mot seed se luon sinh ra cung mot bo du lieu, phuc vu kiem thu on dinh.
    """
    rng = np.random.default_rng(seed)
    cells = make_cell_topology(n_cells, rng)
    scenarios = pick_scenarios(cells, rng, extra_kinds=extra_kinds)
    ue_reports = generate_ue_reports(cells, scenarios, start_date, n_days, base_samples_per_cell_day, rng,
                                     weekend_effect=weekend_effect)
    alarms = generate_alarms(cells, scenarios, start_date, n_days, rng)
    return cells, scenarios, ue_reports, alarms
