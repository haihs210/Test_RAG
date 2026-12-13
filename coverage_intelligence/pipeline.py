"""Dieu phoi toan trinh (end-to-end orchestration) cho quy trinh 7 buoc cua CF-SCD.

    thu thap -> chuan hoa -> Coverage Fingerprint -> phat hien bien dong ->
    phan tich nguyen nhan -> Coverage Health Score -> Dashboard/canh bao ->
    ky su xac nhan -> he thong hoc hoi va cap nhat tri thuc

Buoc 1-6 chay ben trong :meth:`CoverageIntelligencePipeline.run` - day la
"nhac truong" goi lan luot tung module (features -> baseline -> detection
-> rca -> health_score) theo dung thu tu, chuyen ket qua cua buoc truoc
lam dau vao cho buoc sau. Buoc 7 (phan hoi Human-in-the-loop) la
:class:`FeedbackStore`, duoc tach rieng CO CHU DICH: no duoc goi SAU khi
ky su da xac minh thuc te cac canh bao (khong phai mot phan cua ``run()``),
va ket qua cua no (danh sach ngay su co da xac nhan) duoc dua nguoc lai
lam dau vao cho LAN CHAY TIEP THEO qua tham so ``confirmed_incident_dates``
- tao thanh mot vong lap khep kin: chay -> canh bao -> con nguoi xac nhan
-> chay lai voi tri thuc moi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import pandas as pd

from .baseline import compute_baseline, find_outlier_dates, peer_group_baseline
from .config import CFSCDConfig
from .detection import (
    compute_ssi,
    ensemble_vote,
    local_change_flags,
    merge_baselines,
    rule_based_flags,
    time_series_flags,
)
from .features import FingerprintTable, compute_fingerprints
from .health_score import aggregate_health_score, compute_health_score
from .rca import build_neighbor_index, diagnose_alerts


@dataclass
class PipelineResult:
    """Goi toan bo ket qua trung gian VA cuoi cung cua mot lan chay
    pipeline - giu lai ca ket qua tung buoc (fingerprints, detection, rca,
    chs) de tien debug/kiem tra, chu khong chi tra ve danh sach canh bao
    cuoi cung.
    """

    fingerprints: FingerprintTable   # dau ra Buoc 1-2
    detection: pd.DataFrame           # dau ra Buoc 4 (co ca cot is_anomaly, votes...)
    rca: pd.DataFrame                 # dau ra Buoc 5 (chi gom cac dong DA duoc chan doan)
    chs: pd.DataFrame                 # dau ra Buoc 6 (CHS cho MOI cell/ngay, khong chi cell bat thuong)
    alerts: pd.DataFrame              # bang canh bao da ghep day du, sap theo CHS tang dan (nghiem trong nhat len dau)
    cells: pd.DataFrame                # bang thong tin cell dau vao (giu lai de tra cuu/tong hop)

    def aggregate(self, level_col: str = "province") -> pd.DataFrame:
        """Tong hop CHS len mot cap quan ly cao hon (vi du theo tinh/thanh
        - ``level_col="province"``), co trong so theo luu luong. Xem
        ``health_score.aggregate_health_score`` de biet chi tiet cong thuc.
        """
        return aggregate_health_score(self.chs, self.fingerprints.scalar, self.cells, level_col)


class CoverageIntelligencePipeline:
    """Diem vao chinh cua ca he thong: khoi tao voi mot bo cau hinh
    (``CFSCDConfig``), sau do goi ``run()`` voi du lieu dau vao de thuc
    hien toan bo 6 buoc dau tien cua thuat toan va nhan ve ``PipelineResult``.
    """

    def __init__(self, cfg: Optional[CFSCDConfig] = None):
        self.cfg = cfg or CFSCDConfig()

    def run(
        self,
        ue_reports: pd.DataFrame,
        cells: pd.DataFrame,
        alarms: Optional[pd.DataFrame] = None,
        confirmed_incident_dates: Optional[Dict[str, Set]] = None,
    ) -> PipelineResult:
        """Chay tron ven Buoc 1 den Buoc 6 tren mot bo du lieu dau vao.

        Tham so:
          - ``ue_reports``: bang UE Report tho (cell_id, date, distance_m,
            bearing_deg, rsrp_dbm) - tu du lieu mo phong (synthetic.py) hoac
            du lieu that (loader_mentor.py / loader_cell_config.py).
          - ``cells``: thong tin ky thuat/lap dat cua tung cell (site_id,
            peer_group, azimuth_deg, toa do...).
          - ``alarms``: (tuy chon) danh sach Alarm, dung o Buoc 5 de tang do
            tin cay chan doan nguyen nhan.
          - ``confirmed_incident_dates``: (tuy chon) ket qua tu
            ``FeedbackStore.confirmed_incident_dates()`` cua lan chay truoc
            - cac ngay nay se bi loai khoi viec xay dung baseline (Buoc 3),
            tranh de su co that "tu lam ban than" thanh chuan moi.
        """
        cfg = self.cfg
        # Neu khong truyen alarms, dung mot bang rong co dung cau truc cot -
        # cac buoc sau khong can kiem tra alarms=None o moi noi.
        alarms = alarms if alarms is not None else pd.DataFrame(
            columns=["alarm_id", "cell_id", "alarm_type", "severity", "raised_at", "cleared_at"]
        )

        # ===== Buoc 1-2: Trich xuat dac trung + Coverage Fingerprint =====
        fp = compute_fingerprints(ue_reports, cfg)
        return self.run_from_fingerprints(fp, cells, alarms, confirmed_incident_dates)

    def run_from_fingerprints(
        self,
        fp,
        cells: pd.DataFrame,
        alarms: Optional[pd.DataFrame] = None,
        confirmed_incident_dates: Optional[Dict[str, Set]] = None,
    ) -> PipelineResult:
        """Chay Buoc 3-6 tu ``FingerprintTable`` da tinh san - dung cho du
        lieu that nhieu ngay (``aggregate.finalize`` / ``concat_fingerprints``),
        khi khong the nap toan bo UE Report tho vao bo nho."""
        cfg = self.cfg
        alarms = alarms if alarms is not None else pd.DataFrame(
            columns=["alarm_id", "cell_id", "alarm_type", "severity", "raised_at", "cleared_at"]
        )
        scalar = fp.scalar.sort_index()
        direction = fp.direction.sort_index()
        ring_direction = fp.ring_direction.sort_index()

        # ===== Buoc 3: Xay dung Baseline (lich su rieng + du phong nhom peer) =====
        # Truoc tien tim cac ngay ngoai lai/su co (de loai khoi baseline),
        # roi tinh baseline RIENG cua tung cell (own_*) VA baseline nhom
        # peer (peer_*, dung chung cho cac cell cung band/tech) cho CA BA
        # bang dac trung (scalar, direction, ring_direction - rieng grid
        # KHONG duoc dung o cac buoc phat hien/phan tich nen khong can
        # tinh baseline). Sau do gop lai thanh baseline "hieu luc"
        # (EffectiveBaseline) - uu tien own, du phong peer khi can.
        excluded = find_outlier_dates(scalar, cfg, confirmed_incident_dates)
        own_scalar = compute_baseline(scalar, cfg, excluded)
        own_direction = compute_baseline(direction, cfg, excluded)
        own_rd = compute_baseline(ring_direction, cfg, excluded)

        peer_map = cells.set_index("cell_id")["peer_group"]
        peer_scalar = peer_group_baseline(scalar, peer_map, cfg)
        peer_direction = peer_group_baseline(direction, peer_map, cfg)
        peer_rd = peer_group_baseline(ring_direction, peer_map, cfg)

        eff_scalar = merge_baselines(own_scalar, peer_scalar)
        eff_direction = merge_baselines(own_direction, peer_direction)
        eff_rd = merge_baselines(own_rd, peer_rd)

        # ===== Buoc 4: Phat hien bien dong khong gian (rule-based + SSI + time-series -> ensemble) =====
        rule_df = rule_based_flags(scalar, eff_scalar, cfg)
        ssi_df = compute_ssi(ring_direction, eff_rd, cfg)
        ts_df = time_series_flags(scalar, eff_scalar, cfg)
        local_df = local_change_flags(ring_direction, eff_rd, cfg) if cfg.local_change else None
        detection = ensemble_vote(rule_df, ssi_df, ts_df, cfg, local_df)
        if not cfg.peer_shape_votes:
            # Baseline nhom peer: bo phieu hinh dang (SSI, cum cuc bo), chi giu
            # phieu muc (quy tac, chuoi thoi gian).
            peer = (eff_scalar.source.reindex(detection.index) == "peer").to_numpy()
            shape_cols = [c for c in ["ssi_flag", "local_flag"] if c in detection]
            shape_votes = detection[shape_cols].fillna(False).astype(int).sum(axis=1) if (
                cfg.shape_votes == "separate" and "local_flag" in detection) else detection["shape_flag"].astype(int)
            detection.loc[peer, "votes"] = detection.loc[peer, "votes"] - shape_votes[peer]
            detection["is_anomaly"] = (detection["votes"] >= cfg.ensemble_votes_required) | detection.get(
                "outage_bypass", False)
        # Du lieu that: khong danh gia (cell, ngay) qua it cuoc goi.
        detection["insufficient_data"] = False
        if cfg.min_calls_for_detection is not None and "n_calls" in scalar.columns:
            few = scalar["n_calls"].reindex(detection.index).fillna(0) < cfg.min_calls_for_detection
            detection["insufficient_data"] = few
            detection.loc[few, "is_anomaly"] = False
        # Ghi lai baseline dang dung la "own" hay "peer" cho tung dong - rca.py
        # dung thong tin nay de cham diem Overshoot (uu tien khi dang dung
        # baseline peer, dac trung cho tram moi chua co lich su rieng).
        detection["baseline_source"] = eff_scalar.source.reindex(detection.index)

        # ===== Buoc 5: Phan tich nguyen nhan goc va de xuat (Root Cause Analysis) =====
        neighbors = build_neighbor_index(cells, cfg)
        anomaly_lookup = detection["is_anomaly"].to_dict()
        alert_keys: List[tuple] = detection.index[detection["is_anomaly"]].tolist()
        rca_df = diagnose_alerts(
            alert_keys, detection, scalar, direction, eff_direction, cells, alarms, neighbors, anomaly_lookup, cfg
        )

        # ===== Buoc 6: Coverage Health Score =====
        # Luu y: compute_health_score tinh CHS cho TAT CA (cell, ngay) chu
        # khong chi nhung dong bat thuong - de co the ve bieu do xu huong
        # CHS lien tuc theo thoi gian cho moi cell.
        chs_df = compute_health_score(scalar, detection, rca_df, cfg)

        # Ghep tat ca lai thanh bang canh bao cuoi cung (chi gom cac dong
        # bat thuong, da co day du nguyen nhan + CHS + thong tin cell).
        alerts = self._build_alert_table(detection, rca_df, chs_df, scalar, cells)

        return PipelineResult(fingerprints=fp, detection=detection, rca=rca_df, chs=chs_df, alerts=alerts, cells=cells)

    @staticmethod
    def _build_alert_table(
        detection: pd.DataFrame,
        rca_df: pd.DataFrame,
        chs_df: pd.DataFrame,
        scalar: pd.DataFrame,
        cells: pd.DataFrame,
    ) -> pd.DataFrame:
        """Ghep ket qua tu detection + rca + chs + thong tin cell thanh MOT
        bang canh bao "phang" (flat), de hien thi truc tiep tren dashboard
        hoac xuat ra CSV - moi hang la mot canh bao hoan chinh, sap xep
        theo CHS tang dan (nghiem trong nhat/diem thap nhat len dau danh sach).
        """
        anomalies = detection[detection["is_anomaly"]].copy()
        if anomalies.empty:
            return pd.DataFrame()
        # Ghep CHS va mot so chi so Signal/Distance co ban (de hien thi
        # nhanh ma khong can tra cuu nguoc lai bang scalar/fingerprints).
        alerts = anomalies.join(chs_df).join(scalar[["rsrp_mean", "sample_count", "dist_p90"]])
        alerts = alerts.reset_index()
        if not rca_df.empty:
            # Ghep ket qua chan doan nguyen nhan (neu co) theo cap (cell_id, date).
            alerts = alerts.merge(rca_df, on=["cell_id", "date"], how="left", suffixes=("", "_rca"))
        # Ghep them thong tin "danh ba" cua cell (vi tri hanh chinh, nha
        # cung cap, cong nghe...) de ky su van hanh biet dang xem canh bao
        # o dau, cua ai, cong nghe gi ma khong can tra cuu bang rieng.
        alerts = alerts.merge(
            cells[["cell_id", "site_id", "band", "tech", "vendor", "province"]], on="cell_id", how="left"
        )
        return alerts.sort_values("chs")


@dataclass
class FeedbackStore:
    """Buoc 7: So nhat ky phan hoi Human-in-the-loop (con nguoi tham gia
    vong lap).

    Ky su van hanh ghi lai xem mot canh bao co phai la mot su co vung phu
    THUC SU can xu ly hay khong (true positive) hay chi la bao dong gia
    (false positive). Cac ngay duoc xac nhan la su co THAT se duoc dua
    nguoc vao baseline cua LAN CHAY TIEP THEO (qua tham so
    ``confirmed_incident_dates`` cua ``run()``) de loai cac ngay nay khoi
    cua so tinh baseline - tranh de mot su co da duoc xac nhan "tro thanh
    binh thuong moi" trong mat thuat toan. Cac truong hop bao dong gia
    duoc xac nhan la tin hieu huan luyen (training signal) de - ve lau dai
    - chuyen dan tu thu vien luat chuyen gia (rca.py) sang mot mo hinh hoc
    co giam sat chinh xac hon.
    """

    records: List[dict] = field(default_factory=list)

    def record(self, cell_id: str, date, confirmed_cause: str, is_true_positive: bool, notes: str = ""):
        """Ghi lai mot ket qua xac minh cua ky su cho MOT canh bao
        (cell_id, date): nguyen nhan da duoc xac nhan la gi
        (``confirmed_cause``), co phai su co that khong (``is_true_positive``),
        kem ghi chu tu do (``notes``)."""
        self.records.append(
            dict(
                cell_id=cell_id,
                date=pd.Timestamp(date),
                confirmed_cause=confirmed_cause,
                is_true_positive=is_true_positive,
                notes=notes,
            )
        )

    def to_frame(self) -> pd.DataFrame:
        """Xuat toan bo nhat ky phan hoi da ghi thanh mot DataFrame."""
        return pd.DataFrame(self.records)

    def confirmed_incident_dates(self) -> Dict[str, Set]:
        """Lay danh sach ngay DA DUOC XAC NHAN LA SU CO THAT (true
        positive), gom nhom theo cell_id - dinh dang nay khop CHINH XAC
        voi tham so ``confirmed_incident_dates`` ma ``run()`` can, de
        dua thang ket qua cua phuong thuc nay vao lan chay tiep theo.
        """
        df = self.to_frame()
        if df.empty:
            return {}
        tp = df[df["is_true_positive"]]
        return tp.groupby("cell_id")["date"].apply(set).to_dict()

    def false_positive_rate(self) -> float:
        """Ty le bao dong gia (false positive) trong TOAN BO nhat ky da
        ghi - mot chi so giam sat chat luong cua chinh thuat toan phat
        hien/chan doan: ty le nay cao nghia la can hieu chuan lai nguong
        o config.py hoac thu vien luat trong rca.py.
        """
        df = self.to_frame()
        if df.empty:
            return float("nan")
        return float((~df["is_true_positive"]).mean())
