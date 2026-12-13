"""Buoc 6 cua CF-SCD: Coverage Health Score (CHS) - Chi so suc khoe vung phu.

Day la buoc "quy doi ve mot con so duy nhat": ket hop 5 thanh phan (chat
luong tin hieu, do on dinh cua fingerprint, do lon bien dong khong gian,
muc do nghiem trong cua nguyen nhan da chan doan, va muc do anh huong theo
luu luong khach hang) thanh MOT chi so tren thang diem 0-100, roi phan
hang thanh 4 muc Excellent / Good / Warning / Critical. Chi so nay con
duoc tong hop (co trong so theo luu luong) len nhieu cap quan ly khac
nhau: tu cell -> cum cell -> huyen/tinh -> toan mang, giup cap dieu hanh
nhin duoc buc tranh tong the ma khong can xem tung cell rieng le.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFSCDConfig

# Trong so "muc do nghiem trong" gan cho tung loai nguyen nhan (dung o
# thanh phan rca_severity ben duoi) - Outage (mat song) la nghiem trong
# nhat (1.0, anh huong truc tiep va ngay lap tuc den khach hang), Overshoot
# (vung phu vuot thiet ke) la it nghiem trong nhat (0.35, thuong chi can
# toi uu lai chu khong phai su co khan cap).
CAUSE_SEVERITY = {
    "OUTAGE": 1.0,
    "TILT_POWER_DRIFT": 0.75,
    "AZIMUTH_DRIFT": 0.6,
    "UL_INTERFERENCE": 0.6,
    "SHADOWING": 0.5,
    "NEIGHBOR_CHANGE": 0.3,
    "OVERSHOOT": 0.35,
}

DEFAULT_QUALITY_WEIGHTS = {"signal": 0.4, "cqi": 0.2, "uplink": 0.2, "drop": 0.2}


def quality_score(pct_good, pct_poor, cqi=None, ul_restrict=None, drop_per_100=None, weights=None) -> pd.DataFrame:
    """Diem chat luong TUYET DOI (0-100, 100 = tot nhat) - dung chung cho CHS
    (``chs_quality_mode="time_share"``) va dashboard anh chup.

    * tin hieu = ty le thoi gian RSRP tot + 1/2 ty le thoi gian trung binh;
    * CQI: 6 -> 0 diem, 12 -> 100 diem;
    * uplink: ty le gioi han cong suat UL 0 -> 100 diem, 40% -> 0 diem;
    * giu cuoc goi: 0 drop/100 cuoc goi -> 100 diem, 6 -> 0 diem.
    Thanh phan thieu (NaN/khong co) duoc bo va chia lai trong so.
    """
    w = dict(weights or DEFAULT_QUALITY_WEIGHTS)
    good = pd.Series(pct_good, dtype=float)
    idx = good.index
    poor = pd.Series(pct_poor, index=idx, dtype=float)

    def ser(v):
        return pd.Series(np.nan, index=idx) if v is None else pd.Series(v, index=idx, dtype=float)

    comp = pd.DataFrame(index=idx)
    comp["q_signal"] = 100 * (good + 0.5 * (1 - good - poor)).clip(0, 1)
    comp["q_cqi"] = 100 * ((ser(cqi) - 6) / 6).clip(0, 1)
    comp["q_uplink"] = 100 * (1 - (ser(ul_restrict) / 0.4).clip(0, 1))
    comp["q_drop"] = 100 * (1 - (ser(drop_per_100) / 6).clip(0, 1))
    wv = pd.Series({"q_signal": w["signal"], "q_cqi": w["cqi"], "q_uplink": w["uplink"], "q_drop": w["drop"]})
    wsum = comp.notna().mul(wv, axis=1).sum(axis=1)
    comp["quality"] = comp.fillna(0).mul(wv, axis=1).sum(axis=1) / wsum.where(wsum > 0)
    return comp


def classify(chs: pd.Series, cfg: CFSCDConfig) -> pd.Series:
    """Quy doi diem CHS (0-100) thanh 1 trong 4 nhan phan hang, theo 3
    nguong cau hinh trong cfg (chs_warning < chs_good < chs_excellent):
    duoi chs_warning la "Critical" (nghiem trong), tu chs_warning den
    duoi chs_good la "Warning" (canh bao), tu chs_good den duoi
    chs_excellent la "Good" (tot), tu chs_excellent tro len la "Excellent"
    (xuat sac).
    """
    bins = [-np.inf, cfg.chs_warning, cfg.chs_good, cfg.chs_excellent, np.inf]
    labels = ["Critical", "Warning", "Good", "Excellent"]
    return pd.cut(chs, bins=bins, labels=labels, right=False)


def compute_health_score(
    scalar: pd.DataFrame,
    detection: pd.DataFrame,
    rca_df: pd.DataFrame,
    cfg: CFSCDConfig,
) -> pd.DataFrame:
    """Tinh CHS cho tung (cell, ngay), tu ket qua cua Buoc 1-2 (``scalar``:
    Signal/Distance Feature), Buoc 4 (``detection``: SSI va cac delta so
    voi baseline) va Buoc 5 (``rca_df``: nguyen nhan da chan doan).

    Moi thanh phan deu duoc chuan hoa ve thang 0-100 (100 = tot nhat), roi
    cong lai theo trong so cau hinh trong ``cfg.chs_weights`` (tong 5
    trong so = 1.0).
    """
    idx = scalar.index
    out = pd.DataFrame(index=idx)

    # --- Thanh phan 1: Chat luong tin hieu (signal_quality) ---
    # Vi tri cua RSRP trung binh TRONG KHOANG [rsrp_poor_dbm, rsrp_good_dbm]:
    # RSRP <= nguong "kem" => 0 diem; RSRP >= nguong "tot" => 100 diem; o
    # giua thi noi suy tuyen tinh.
    # Che do "time_share" (D1, du lieu that): diem chat luong tuyet doi theo
    # ty le thoi gian RSRP tot/kem, cong CQI / gioi han UL / drop neu
    # Fingerprint co cac cot KPI (xem ``quality_score``).
    span = cfg.rsrp_good_dbm - cfg.rsrp_poor_dbm
    signal_quality = ((scalar["rsrp_mean"] - cfg.rsrp_poor_dbm) / span).clip(0, 1)
    if cfg.chs_quality_mode == "time_share" and {"pct_good", "pct_poor"} <= set(scalar.columns):
        q = quality_score(scalar["pct_good"], scalar["pct_poor"], scalar.get("cqi_mean"),
                          scalar.get("ul_pwr_restrict_rate_mean"), scalar.get("drop_per_100_calls"),
                          cfg.chs_quality_weights)
        for c in ["q_signal", "q_cqi", "q_uplink", "q_drop"]:
            out[c] = q[c]
        out["signal_quality"] = q["quality"].fillna(signal_quality * 100)
    else:
        out["signal_quality"] = signal_quality * 100

    # --- Thanh phan 2: Do on dinh cua Coverage Fingerprint (fingerprint_stability) ---
    # Lay truc tiep tu Spatial Similarity Index (SSI, thang -1..1, cang
    # gan 1 cang giong baseline). SSI am (gan nhu khong xay ra trong thuc
    # te) duoc cat ve 0; SSI thieu du lieu (NaN, vi du baseline chua hop
    # le) duoc coi la "on dinh" (fillna 1.0) de khong vo tinh keo CHS
    # xuong khi KHONG co du can cu danh gia.
    ssi = detection["ssi"].reindex(idx)
    out["fingerprint_stability"] = ssi.clip(lower=0, upper=1).fillna(1.0) * 100

    # --- Thanh phan 3: Do lon bien dong khong gian (spatial_change_magnitude) ---
    # Gop ca 3 do lech (RSRP, ban kinh, so mau) tu buoc rule-based detection
    # (da duoc chuan hoa theo chinh nguong canh bao cua tung chi so, cat o
    # 1.5 lan nguong de tranh mot gia tri qua lon lan at ca cong thuc),
    # roi lay TRUNG BINH CONG cua 3 do lech chuan hoa nay lam "muc do
    # nghiem trong" (severity, 0-1) - cang nghiem trong thi diem thanh
    # phan nay cang THAP (1 - severity).
    rsrp_drop_norm = (detection["rsrp_drop_db"].reindex(idx) / cfg.rule_rsrp_drop_db).clip(0, 1.5)
    radius_norm = (detection["radius_change_pct"].reindex(idx).abs() / cfg.rule_radius_change_pct).clip(0, 1.5)
    sample_norm = (detection["sample_drop_pct"].reindex(idx) / cfg.rule_sample_drop_pct).clip(0, 1.5)
    severity = (rsrp_drop_norm.fillna(0) + radius_norm.fillna(0) + sample_norm.fillna(0)) / 3
    severity = severity.clip(0, 1)
    out["spatial_change_magnitude"] = (1 - severity) * 100

    # --- Thanh phan 4: Muc do nghiem trong cua nguyen nhan da chan doan (rca_severity) ---
    # Neu (cell,ngay) nay co trong bang ket qua RCA (tuc da duoc chan doan
    # nguyen nhan o buoc 5), nhan trong so nghiem trong cua nguyen nhan
    # hang dau (CAUSE_SEVERITY) VOI do tin cay cua chan doan do
    # (top_confidence) - nguyen nhan cang nghiem trong VA cang chac chan
    # thi diem thanh phan nay cang THAP. Neu khong co trong bang RCA (tuc
    # khong phai la mot canh bao), rca_severity mac dinh = 0 => thanh phan
    # nay = 100 (toi da, khong bi tru diem).
    rca_severity = pd.Series(0.0, index=idx)
    if not rca_df.empty:
        rca_indexed = rca_df.set_index(["cell_id", "date"])
        cause_weight = rca_indexed["top_cause"].map(CAUSE_SEVERITY).fillna(0.4)
        rca_severity_vals = (cause_weight * rca_indexed["top_confidence"]).clip(0, 1)
        rca_severity.loc[rca_severity_vals.index.intersection(idx)] = rca_severity_vals
    out["rca_severity"] = (1 - rca_severity) * 100

    # --- Thanh phan 5: Muc do anh huong theo luu luong (impact) ---
    # Y tuong: cung mot muc do bien dong (severity) nhung xay ra o MOT CELL
    # CO LUU LUONG (sample_count) CAO HON MUC TRUNG VI CUA TOAN MANG TRONG
    # NGAY DO thi anh huong toi NHIEU KHACH HANG HON, nen can bi tru diem
    # NANG HON. traffic_factor la ty le luu luong cua cell nay so voi muc
    # trung vi toan mang cung ngay, gioi han trong [0.2, 2.0] roi chia 2
    # (dua ve thang ~[0.1, 1.0]) de lam he so nhan voi severity.
    typical = scalar.groupby(level="date")["sample_count"].transform("median").replace(0, np.nan)
    traffic_factor = (scalar["sample_count"] / typical).clip(0.2, 2.0).fillna(1.0) / 2.0
    out["impact"] = (1 - severity.clip(0, 1) * traffic_factor) * 100

    # --- Tong hop 5 thanh phan theo trong so cau hinh (cfg.chs_weights),
    # ra diem CHS cuoi cung (0-100), roi phan hang. ---
    w = cfg.chs_weights
    out["chs"] = (
        w["signal_quality"] * out["signal_quality"]
        + w["fingerprint_stability"] * out["fingerprint_stability"]
        + w["spatial_change_magnitude"] * out["spatial_change_magnitude"]
        + w["rca_severity"] * out["rca_severity"]
        + w["impact"] * out["impact"]
    ).clip(0, 100)
    out["chs_class"] = classify(out["chs"], cfg)
    # D1: tach hai mat cua CHS de cell kem KINH NIEN (on dinh nhung kem) cung
    # hien len: chs_quality = chat luong hien tai (tuyet doi); chs_change =
    # muc on dinh/bien dong (4 thanh phan con lai, chia lai trong so).
    out["chs_quality"] = out["signal_quality"]
    rest = {k: v for k, v in w.items() if k != "signal_quality"}
    out["chs_change"] = sum(v * out[k] for k, v in rest.items()) / sum(rest.values())
    out["chs_quality_class"] = classify(out["chs_quality"], cfg)
    out["chs_change_class"] = classify(out["chs_change"], cfg)
    return out


def aggregate_health_score(
    chs_df: pd.DataFrame,
    scalar: pd.DataFrame,
    cells: pd.DataFrame,
    level_col: str,
) -> pd.DataFrame:
    """Tong hop (rollup) CHS tu cap cell len mot cap quan ly cao hon (vi
    du: cum cell, huyen, tinh - xac dinh boi cot ``level_col`` trong bang
    ``cells``), co TRONG SO THEO LUU LUONG (sample_count) - mot cell co
    luu luong cao se anh huong den diem trung binh cua ca nhom NHIEU HON
    mot cell luu luong thap, phan anh dung "muc do anh huong thuc te" hon
    la trung binh cong don gian.
    """
    # Ghep so luong mau (sample_count, dai dien cho luu luong) vao bang CHS.
    merged = chs_df.join(scalar[["sample_count"]])
    # Ghep them cot cap quan ly (vi du "province") tu bang cells, theo cell_id.
    merged = merged.reset_index().merge(cells[["cell_id", level_col]], on="cell_id", how="left")
    # CHS "co trong so" cua tung cell = CHS x so luong mau cua cell do.
    merged["weighted_chs"] = merged["chs"] * merged["sample_count"]

    # Gom nhom theo (cap quan ly, ngay): tong CHS co trong so, tong so mau,
    # so luong cell, va dem so cell o muc Critical/Warning (phuc vu bao cao
    # nhanh "bao nhieu cell dang co van de" trong nhom nay).
    grouped = merged.groupby([level_col, "date"]).agg(
        chs=("weighted_chs", "sum"),
        total_samples=("sample_count", "sum"),
        n_cells=("cell_id", "nunique"),
        n_critical=("chs_class", lambda s: int((s == "Critical").sum())),
        n_warning=("chs_class", lambda s: int((s == "Warning").sum())),
    )
    # Chia tong CHS co trong so cho tong so mau -> ra CHS trung binh CO
    # TRONG SO THEO LUU LUONG cua ca nhom (tuong duong cong thuc trung
    # binh co trong so: sum(x_i * w_i) / sum(w_i)).
    grouped["chs"] = grouped["chs"] / grouped["total_samples"].replace(0, np.nan)
    grouped["chs_class"] = classify(grouped["chs"], CFSCDConfig())
    return grouped.drop(columns="total_samples")
