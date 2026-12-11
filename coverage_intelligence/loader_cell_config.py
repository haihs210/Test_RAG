"""Bo doc du lieu cho file cau hinh ky thuat/lap dat cell va tram (vi du
xuat tu he thong quan ly tai nguyen mang - RIMS).

Day la manh con THIEU ma chi dung rieng ``loader_mentor.py`` khong giai
quyet duoc: file xuat UE Report tho cua Mentor mang vi tri cua UE nhung
KHONG mang vi tri cua TUNG TRAM, nen Direction Feature/Ring-x-Direction
(can goc phuong vi tu tram den UE) chi co the UOC LUONG gan dung. Mot file
cau hinh cell nhu module nay doc duoc - Kinh do/Vi do that, azimuth, tilt
co khi/dien tu, chieu cao va do loi anten cho tung cell - cho phep tinh
goc phuong vi CHINH XAC thay vi uoc luong.

Cac cot du lieu mong doi (tieu de tieng Viet, dung nhu file xuat that):
``Tên trên hệ thống`` (ten cell), ``Longtitude``, ``Latitude``, ``pci``,
``tac``, ``lcrid``, ``Băng tần`` (bang tan), ``Antenna gain``,
``Antenna high``, ``Mechaincal tilt``, ``Electrical tilt``,
``Total tilt``, ``azimuth``, ``Trạng thái hoạt động`` (trang thai hoat
dong: Onair/Offair).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

from .loader_mentor import _derive_site_id, estimate_site_positions

# Toan bo lanh tho Viet Nam nam gon trong mui chieu UTM 48N; day CHINH LA
# he toa do chieu phang ma cac cot X/Y cua file xuat Mentor dang dung
# (da kiem chung thuc nghiem: doi Kinh/Vi do cua mot cell sang he nay cho
# ra toa do nam trong pham vi ~100m so voi vi tri UE ma Mentor ghi nhan
# duoc khi dang duoc chinh cell do phuc vu - sai so nay hop ly, phan anh
# cell co ban kinh phu song lon hon nhieu).
_LATLON_TO_UTM48N = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)

# Anh xa tu TEN COT TIENG VIET trong file xuat sang TEN COT NOI BO (tieng
# Anh, snake_case) ma phan con lai cua code su dung.
_COLUMN_MAP = {
    "Tên trên hệ thống": "cell_id",
    "Longtitude": "lon",
    "Latitude": "lat",
    "pci": "pci",
    "tac": "tac",
    "lcrid": "lcrid",
    "Băng tần": "band",
    "Antenna gain": "antenna_gain",
    "Antenna high": "antenna_height_m",
    "Mechaincal tilt": "mech_tilt_deg",
    "Electrical tilt": "elec_tilt_deg",
    "Total tilt": "total_tilt_deg",
    "azimuth": "azimuth_deg",
    "Trạng thái hoạt động": "status",
}


def load_cell_config_xlsx(path: str) -> pd.DataFrame:
    """Doc file cau hinh cell (.xlsx) thanh mot bang co TOA DO TRAM THAT
    (da chieu sang don vi met: ``site_x_m``/``site_y_m``) ben canh
    Kinh/Vi do goc va cac thuoc tinh ky thuat/lap dat khac.
    """
    raw = pd.read_excel(path)
    # Kiem tra sum: neu file xuat thieu bat ky cot nao trong danh sach
    # mong doi, bao loi NGAY LAP TUC voi thong bao ro rang - tranh de loi
    # KeyError kho hieu xay ra muon hon trong cac buoc xu ly tiep theo.
    missing = set(_COLUMN_MAP) - set(raw.columns)
    if missing:
        raise ValueError(f"cell config file is missing expected columns: {sorted(missing)}")

    df = raw[list(_COLUMN_MAP)].rename(columns=_COLUMN_MAP)
    df["site_id"] = df["cell_id"].map(_derive_site_id)

    # Chi chuyen doi toa do cho CAC DONG CO DU Kinh+Vi do (mot so cell co
    # the thieu toa do, vi du cell moi chua cap nhat day du thong tin).
    has_coords = df["lon"].notna() & df["lat"].notna()
    x, y = np.full(len(df), np.nan), np.full(len(df), np.nan)
    if has_coords.any():
        xs, ys = _LATLON_TO_UTM48N.transform(
            df.loc[has_coords, "lon"].to_numpy(), df.loc[has_coords, "lat"].to_numpy()
        )
        x[has_coords.to_numpy()] = xs
        y[has_coords.to_numpy()] = ys
    df["site_x_m"] = x
    df["site_y_m"] = y

    return df


def attach_real_bearing(ue_reports: pd.DataFrame, cell_config: pd.DataFrame) -> pd.DataFrame:
    """Ghep toa do tram THAT vao cac dong UE Report (khop CHINH XAC theo
    ``cell_id``) va tinh goc phuong vi (bearing) THAT tu tram den UE.

    Cac dong co cell_id KHONG CO trong ``cell_config`` se duoc de trong
    ``bearing_deg`` (gia tri NaN) - noi goi ham co the chong them
    ``loader_mentor.estimate_site_positions`` len tren ket qua nay nhu
    mot phuong an du phong cho nhung dong do (xem ``attach_bearing`` ben
    duoi, da lam san viec nay).
    """
    # Chi lay 1 dong CHO MOI cell_id (drop_duplicates) - mot cell chi co
    # DUY NHAT mot vi tri tram, tranh nhan ban dong khi merge.
    coords = cell_config.dropna(subset=["site_x_m", "site_y_m"])[
        ["cell_id", "site_x_m", "site_y_m", "azimuth_deg", "mech_tilt_deg", "elec_tilt_deg", "band", "status"]
    ].drop_duplicates(subset="cell_id")

    out = ue_reports.merge(coords, on="cell_id", how="left")
    # Vecto tu tram (site) den UE: dx = chenh lech truc Dong-Tay, dy =
    # chenh lech truc Bac-Nam. atan2(dx, dy) (CHU Y: dx truoc, dy sau,
    # KHAC voi quy uoc toan hoc thong thuong atan2(y,x)) cho ra goc tinh
    # TU HUONG BAC, xoay THEO CHIEU KIM DONG HO - dung quy uoc goc phuong
    # vi (compass bearing) ma nganh vien thong su dung (0 do = Bac, 90 do
    # = Dong), chu khong phai quy uoc goc toan hoc (0 do = Dong, nguoc
    # chieu kim dong ho).
    dx = out["ue_x_m"] - out["site_x_m"]
    dy = out["ue_y_m"] - out["site_y_m"]
    out["bearing_deg"] = np.degrees(np.arctan2(dx, dy)) % 360
    return out


def attach_bearing(
    ue_reports: pd.DataFrame,
    cell_config: pd.DataFrame,
    fallback_max_distance_m: float = 60.0,
) -> pd.DataFrame:
    """Giong ``attach_real_bearing`` cho cac cell CO trong ``cell_config``,
    nhung voi cac cell CON LAI (khong co trong cau hinh), tu dong chuyen
    sang dung ``loader_mentor.estimate_site_positions`` (uoc luong vi tri
    tram tu mau do gan tram nhat) lam phuong an du phong - muc tieu la cho
    CANG NHIEU dong CANG TOT co duoc mot gia tri goc phuong vi kha dung,
    du chinh xac khong bang nguon toa do that.
    """
    out = attach_real_bearing(ue_reports, cell_config)
    missing_mask = out["bearing_deg"].isna()
    if not missing_mask.any():
        # Moi dong deu da co bearing tu toa do THAT - khong can du phong.
        return out

    # Voi cac dong con thieu bearing: bo cac cot da ghep (toan NaN, vo
    # dung) roi tinh lai vi tri tram UOC LUONG rieng cho tap con nay.
    missing = out.loc[missing_mask].drop(
        columns=["bearing_deg", "site_x_m", "site_y_m", "azimuth_deg", "mech_tilt_deg", "elec_tilt_deg", "band", "status"],
        errors="ignore",
    )
    est_sites = estimate_site_positions(missing, max_distance_m=fallback_max_distance_m)
    missing = missing.merge(est_sites[["cell_id", "site_x_m", "site_y_m"]], on="cell_id", how="left")
    dx = missing["ue_x_m"] - missing["site_x_m"]
    dy = missing["ue_y_m"] - missing["site_y_m"]
    est_bearing = np.degrees(np.arctan2(dx, dy)) % 360

    # Dien bearing UOC LUONG vao DUNG VI TRI cac dong con thieu trong bang
    # ket qua goc (out) - cac dong da co bearing THAT tu truoc giu nguyen.
    out.loc[missing_mask, "bearing_deg"] = est_bearing.to_numpy()
    return out


def attach_geometry(measurements: pd.DataFrame, cell_config: pd.DataFrame) -> pd.DataFrame:
    """Tinh ``distance_m`` VA ``bearing_deg`` BANG HINH HOC (tu toa do tram
    THAT) cho MOI dong - ca cell dang phuc vu LAN cell lan can/ung vien.

    Khac voi ``attach_bearing``, O DAY KHONG CO phuong an du phong theo
    "mau gan nhat": mot phep do o cell UNG VIEN khong co khoang cach nao
    duoc ghi truc tiep de du phong (ban ghi ``DISTANCE`` trong file xuat
    tho CHI ap dung cho cell dang phuc vu), nen cac dong co cell_id KHONG
    co trong ``cell_config`` se bi LOAI BO (chu khong uoc luong). Dung
    ``loader_mentor.load_mentor_power_measurements`` de tao bang
    ``measurements`` dau vao cho ham nay - no mang MOI cell duoc do (ca
    dang phuc vu VA ung vien/thu hai) tu cac ban ghi ``POWER``, khong chi
    rieng ``EC_0`` cua cell dang phuc vu.
    """
    coords = cell_config.dropna(subset=["site_x_m", "site_y_m"])[
        ["cell_id", "site_x_m", "site_y_m", "azimuth_deg", "mech_tilt_deg", "elec_tilt_deg", "band", "status"]
    ].drop_duplicates(subset="cell_id")

    # how="inner": CHI giu lai cac dong co cell_id XUAT HIEN trong
    # cell_config (co toa do that) - day la diem khac biet co chu dich so
    # voi attach_real_bearing (dung how="left" va giu lai ca dong khong khop).
    out = measurements.merge(coords, on="cell_id", how="inner")
    dx = out["ue_x_m"] - out["site_x_m"]
    dy = out["ue_y_m"] - out["site_y_m"]
    # Khoang cach Euclid (Pythagoras) tu tram den UE - tinh TRUC TIEP tu
    # hinh hoc, khong can dua vao ban ghi DISTANCE rieng nhu
    # load_mentor_export lam cho cell dang phuc vu.
    out["distance_m"] = np.hypot(dx, dy)
    out["bearing_deg"] = np.degrees(np.arctan2(dx, dy)) % 360
    return out
