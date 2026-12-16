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

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .baseline import (
    compute_baseline,
    find_outlier_dates,
    peer_baseline_from_stats,
    peer_group_baseline,
    peer_group_stats,
    same_type_history,
)
from .drift import lagged_reference, pool_ring_direction, ssi_cusum
from .config import CFSCDConfig
from .detection import (
    compute_ssi,
    ensemble_vote,
    local_change_flags,
    merge_baselines,
    radial_profile_flags,
    sample_shift_flags,
    trend_flags,
    rule_based_flags,
    time_series_flags,
)
from .features import FingerprintTable, compute_fingerprints
from .health_score import aggregate_health_score, compute_health_score
from .rca import RECOMMENDATIONS, build_neighbor_index, diagnose_alerts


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


def spatial_batches(cells: pd.DataFrame, batch_size: int, tile_m: float = 3000.0) -> List[List[str]]:
    """Chia cell thanh cac lo ~``batch_size`` cell, moi lo la vung dia ly
    lien tuc: xep tram theo o vuong ``tile_m`` (thu tu ran - hang chan trai
    sang phai, hang le phai sang trai), cat lien tiep, khong tach mot tram."""
    c = cells.dropna(subset=["x_m", "y_m"]) if {"x_m", "y_m"} <= set(cells.columns) else cells.assign(x_m=0.0, y_m=0.0)
    sites = c.groupby("site_id").agg(x=("x_m", "first"), y=("y_m", "first"), n=("cell_id", "size"))
    tx = np.floor(sites["x"] / tile_m).astype(int)
    ty = np.floor(sites["y"] / tile_m).astype(int)
    order = ty * 1_000_000 + np.where(ty % 2 == 0, tx, -tx)
    sites = sites.assign(o=order).sort_values(["o", "x", "y"])
    by_site = c.groupby("site_id")["cell_id"].apply(list)
    batches, cur = [], []
    for site in sites.index:
        cur.extend(by_site[site])
        if len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    missing = sorted(set(cells["cell_id"]) - set(c["cell_id"]))
    if missing:
        batches.append(missing)
    return batches


def _baseline_cols(wide: pd.DataFrame) -> pd.DataFrame:
    """Cot cua bang o can tinh baseline: _mean, _density, _count."""
    return wide[[c for c in wide.columns if c.endswith(("_mean", "_density", "_count"))]]


def _apply_special_and_persistence(detection: pd.DataFrame, cfg: CFSCDConfig) -> None:
    """D3b/D3c (sua ``detection`` tai cho).

    * ``is_anomaly_raw``: ket qua bo phieu truoc hai buoc nay.
    * Ngay dac biet (``cfg.special_dates``): khong canh bao, tru mat song di
      thang (``outage_bypass``).
    * ``persistence_days`` = k > 1: chi canh bao khi co >= k ngay bat thuong
      trong k+1 ngay co du lieu gan nhat (hom nay phai bat thuong; vd. k=2:
      2 trong 3 ngay); mat song di thang khong can cho.
      ``anomaly_run_days`` = so ngay bat thuong trong cua so do.
    """
    raw = detection["is_anomaly"].astype(bool)
    detection["is_anomaly_raw"] = raw
    bypass = detection["outage_bypass"].astype(bool) if "outage_bypass" in detection else pd.Series(False, index=detection.index)
    dates = pd.DatetimeIndex(detection.index.get_level_values("date"))
    special = pd.Series(False, index=detection.index)
    if cfg.special_dates:
        sp = {pd.Timestamp(x).normalize() for x in cfg.special_dates}
        special[:] = [d.normalize() in sp for d in dates]
    detection["special_day"] = special
    eligible = raw & (~special | bypass)

    # So ngay bat thuong trong cua so (persistence_days + 1) ngay co du lieu
    # gan nhat (ke ca hom nay; cac ngay cach nhau <= 2 ngay lich) - cho phep
    # bien dong chap chon (vd. 2 trong 3 ngay) van duoc xac nhan.
    k = max(int(cfg.persistence_days), 1)
    run = pd.Series(0, index=detection.index, dtype=int)
    for _, sub in eligible.groupby(level=0):
        d = pd.DatetimeIndex(sub.index.get_level_values("date"))
        order = np.argsort(d.values)
        vals = sub.to_numpy()[order]
        dd = d.values[order]
        r = np.zeros(len(vals), dtype=int)
        for i in range(len(vals)):
            if not vals[i]:
                continue
            cnt, j = 1, i
            while j > 0 and (i - j) < k and (dd[j] - dd[j - 1]) <= np.timedelta64(2, "D"):
                j -= 1
                cnt += int(vals[j])
            r[i] = cnt
        run.loc[sub.index[order]] = r
    detection["anomaly_run_days"] = run
    fast = bypass
    if cfg.strong_votes_bypass is not None and "votes" in detection:
        # H2: bang chung manh (khong tinh phieu chuoi thoi gian) -> bao ngay
        strong = (detection["votes"] - detection.get("ts_flag", False).astype(int)) >= cfg.strong_votes_bypass
        detection["strong_bypass"] = strong & raw
        fast = fast | detection["strong_bypass"]
    if "peer_bypass" in detection:
        fast = fast | detection["peer_bypass"].astype(bool)
    detection["is_anomaly"] = eligible & ((run >= k) | fast)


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
        cm_changes: Optional[pd.DataFrame] = None,
        rebaseline_from: Optional[Dict[str, pd.Timestamp]] = None,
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
        return self.run_from_fingerprints(fp, cells, alarms, confirmed_incident_dates, cm_changes, rebaseline_from)

    def run_from_fingerprints(
        self,
        fp,
        cells: pd.DataFrame,
        alarms: Optional[pd.DataFrame] = None,
        confirmed_incident_dates: Optional[Dict[str, Set]] = None,
        cm_changes: Optional[pd.DataFrame] = None,
        rebaseline_from: Optional[Dict[str, pd.Timestamp]] = None,
        peer_stats: Optional[Dict[str, tuple]] = None,
        neighbor_anomaly: Optional[Dict[tuple, bool]] = None,
        first_seen: Optional[pd.Series] = None,
        compute_chs: bool = True,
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
        # D4: "thay doi co chu dich" (phan hoi buoc 7) - bo moi ngay TRUOC ngay
        # thay doi khoi baseline cua cell do, de trang thai moi thanh chuan.
        confirmed_incident_dates = {k: set(v) for k, v in (confirmed_incident_dates or {}).items()}
        rebaseline_from = {str(k): pd.Timestamp(v).normalize() for k, v in (rebaseline_from or {}).items()}
        if rebaseline_from:
            all_dates = scalar.reset_index()[["cell_id", "date"]]
            for cid, d_from in rebaseline_from.items():
                old_days = all_dates.loc[(all_dates["cell_id"] == cid) & (all_dates["date"] < d_from), "date"]
                confirmed_incident_dates.setdefault(cid, set()).update(old_days)
        excluded = find_outlier_dates(scalar, cfg, confirmed_incident_dates)
        # Baseline cua bang o chi can mean/density/count (cac buoc sau khong
        # dung confidence/calls) - giam bo nho/thoi gian khi co hang tram o.
        dir_b = _baseline_cols(direction)
        rd_b = _baseline_cols(ring_direction)
        own_scalar = compute_baseline(scalar, cfg, excluded)
        own_direction = compute_baseline(dir_b, cfg, excluded)
        own_rd = compute_baseline(rd_b, cfg, excluded)

        peer_map = cells.set_index("cell_id")["peer_group"]
        if peer_stats is not None:
            # Chay theo lo: thong ke nhom peer da tinh truoc tren toan mang.
            peer_scalar = peer_baseline_from_stats(scalar.index, scalar.columns, peer_map, peer_stats["scalar"])
            peer_direction = peer_baseline_from_stats(dir_b.index, dir_b.columns, peer_map, peer_stats["direction"])
            peer_rd = peer_baseline_from_stats(rd_b.index, rd_b.columns, peer_map, peer_stats["ring_direction"])
        else:
            peer_scalar = peer_group_baseline(scalar, peer_map, cfg)
            peer_direction = peer_group_baseline(dir_b, peer_map, cfg)
            peer_rd = peer_group_baseline(rd_b, peer_map, cfg)

        eff_scalar = merge_baselines(own_scalar, peer_scalar)
        eff_direction = merge_baselines(own_direction, peer_direction)
        eff_rd = merge_baselines(own_rd, peer_rd)

        # ===== Buoc 4: Phat hien bien dong khong gian (rule-based + SSI + time-series -> ensemble) =====
        rule_df = rule_based_flags(scalar, eff_scalar, cfg)
        ssi_df = compute_ssi(ring_direction, eff_rd, cfg)
        ts_df = time_series_flags(scalar, eff_scalar, cfg)
        local_df = local_change_flags(ring_direction, eff_rd, cfg) if cfg.local_change else None
        if local_df is not None and cfg.local_pool_days > 1:
            # E3: bo cum tren ban do gop n ngay; dung khi ban do mot ngay khong
            # du bang chung (o thua mau).
            pooled = pool_ring_direction(ring_direction, cfg.local_pool_days,
                                         by_day_type=cfg.baseline_day_type == "weekday_weekend")
            pool_df = local_change_flags(pooled, eff_rd, cfg)
            use_pool = pool_df["local_flag"] & ~local_df["local_flag"]
            cols = list(pool_df.columns)
            local_df.loc[use_pool, cols] = pool_df.loc[use_pool, cols]
            local_df["local_pool_flag"] = pool_df["local_flag"]
        extra = []
        if cfg.radial_profile:
            extra.append(radial_profile_flags(ring_direction, eff_rd, cfg))
        if cfg.sample_shift:
            extra.append(sample_shift_flags(ring_direction, eff_rd, cfg))
        if cfg.trend_detection:
            extra.append(trend_flags(ring_direction, cfg))
        detection = ensemble_vote(rule_df, ssi_df, ts_df, cfg, local_df, extra)
        ref_scalar = ref_direction = ref_rd = None
        detection["drift_alert"] = False
        if cfg.drift_detection:
            # Nhom E: thay doi hinh dang tu tu (xem drift.py)
            ref_scalar = lagged_reference(own_scalar, cfg, rebaseline_from)
            ref_direction = lagged_reference(own_direction, cfg, rebaseline_from)
            ref_rd = lagged_reference(own_rd, cfg, rebaseline_from)
            cus = ssi_cusum(detection["ssi"], eff_rd.is_valid, cfg)
            ref_cfg = replace(cfg, **{k: v for k, v in {
                ("ssi_detrended_alert_threshold" if cfg.ssi_mode == "detrended" else "ssi_alert_threshold"):
                    cfg.ref_ssi_alert_threshold,
                "local_min_drop_db": cfg.ref_local_min_drop_db}.items() if v is not None})
            rssi = compute_ssi(ring_direction, ref_rd, ref_cfg).rename(
                columns={"ssi": "ref_ssi", "ssi_flag": "ref_ssi_flag"})
            rloc = local_change_flags(ring_direction, ref_rd, ref_cfg).add_prefix("ref_")
            detection = detection.join(cus).join(rssi[["ref_ssi", "ref_ssi_flag"]]).join(rloc)
            detection["drift_votes"] = (detection["ssi_cusum_flag"].astype(int) + detection["ref_ssi_flag"].astype(int)
                                        + detection["ref_local_flag"].fillna(False).astype(int))
            # Nhom F: ho so theo khoang cach va dich chuyen mau so voi 4 tuan truoc
            if cfg.radial_profile:
                rrad = radial_profile_flags(ring_direction, ref_rd, cfg).add_prefix("ref_")
                detection = detection.join(rrad[["ref_radial_outer_db", "ref_radial_inner_db", "ref_radial_slope_db", "ref_radial_flag"]])
                detection["drift_votes"] += detection["ref_radial_flag"].fillna(False).astype(int)
            if cfg.sample_shift:
                rsh = sample_shift_flags(ring_direction, ref_rd, cfg).add_prefix("ref_")
                detection = detection.join(rsh)
                detection["drift_votes"] += detection["ref_shift_flag"].fillna(False).astype(int)
            detection["drift_alert"] = (detection["drift_votes"] >= cfg.drift_votes_required) & ~detection["is_anomaly"]
            if cfg.combined_votes_required is not None:
                # H3: phieu ngay (khong tinh chuoi thoi gian) + phieu 4 tuan cong lai
                # (moi kenh chi thay mot phan cua thay doi tu tu). Chan doan nhu
                # canh bao thuong (so baseline; G2 cham them so 4 tuan neu yeu).
                spatial = detection["votes"] - detection["ts_flag"].astype(int)
                comb = (spatial + detection["drift_votes"]) >= cfg.combined_votes_required
                detection["combined_alert"] = comb & ~detection["is_anomaly"] & ~detection["drift_alert"]
                detection["is_anomaly"] = detection["is_anomaly"] | detection["combined_alert"]
            if cfg.sustained_votes_days is not None:
                # H6: tin hieu yeu nhung ben bi (mot phieu khong gian hoac 4 tuan
                # hau nhu moi ngay) - thay doi tu tu o giai doan dau.
                one = ((detection["votes"] - detection["ts_flag"].astype(int) + detection["drift_votes"]) >= 1)
                cnt = one.astype(int).groupby(level=0, group_keys=False).apply(
                    lambda s: s.sort_index().rolling(cfg.sustained_window_days, min_periods=cfg.sustained_window_days).sum())
                sus = one & (cnt.reindex(detection.index).fillna(0) >= cfg.sustained_votes_days)
                detection["sustained_alert"] = sus & ~detection["is_anomaly"] & ~detection["drift_alert"]
                detection["is_anomaly"] = detection["is_anomaly"] | detection["sustained_alert"]
            detection["is_anomaly"] = detection["is_anomaly"] | detection["drift_alert"]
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
        # D3a: baseline theo loai ngay ma chua du ngay CUNG LOAI (vd. cuoi tuan
        # dau tien) thi baseline rieng phai dung ngay khac loai -> de nham dao
        # dong tuan la bat thuong: khong canh bao (tru mat song di thang).
        detection["day_type_warmup"] = False
        if cfg.baseline_day_type == "weekday_weekend":
            need = min(cfg.min_baseline_days, cfg.baseline_min_same_type_days)
            hist = same_type_history(detection.index, excluded, cfg)
            own = (eff_scalar.source.reindex(detection.index) == "own").to_numpy()
            warm = own & (hist.reindex(detection.index).to_numpy() < need)
            detection["day_type_warmup"] = warm
            bp = detection["outage_bypass"].astype(bool).to_numpy() if "outage_bypass" in detection else False
            detection.loc[warm & ~bp, "is_anomaly"] = False
        detection["peer_bypass"] = False
        if cfg.peer_persistence_bypass_radius is not None:
            # F3: tram moi (so voi nhom peer) phu xa hon han peer -> bao ngay
            peer = (eff_scalar.source.reindex(detection.index) == "peer").to_numpy()
            detection["peer_bypass"] = peer & detection["rule_flag"].astype(bool).to_numpy() & (
                detection["radius_change_signed"].fillna(0).to_numpy() >= cfg.peer_persistence_bypass_radius)
            if cfg.peer_bypass_new_cells_only:
                fs = first_seen if first_seen is not None else scalar.reset_index().groupby("cell_id")["date"].min()
                d0 = fs.min()
                cid = detection.index.get_level_values("cell_id")
                new_cell = (pd.Series(cid).map(fs).to_numpy() > np.datetime64(d0))
                detection["peer_bypass"] = detection["peer_bypass"].to_numpy() & new_cell
        _apply_special_and_persistence(detection, cfg)
        # Dang tich luy chuan moi sau "thay doi co chu dich": khong canh bao.
        detection["rebaseline_warmup"] = False
        if rebaseline_from:
            cid = detection.index.get_level_values("cell_id").astype(str)
            dts = detection.index.get_level_values("date")
            start = pd.Series(cid).map(rebaseline_from).to_numpy()
            has = ~pd.isna(start)
            warm = np.zeros(len(detection), dtype=bool)
            if has.any():
                st = pd.to_datetime(start[has])
                d_ = pd.DatetimeIndex(dts[has])
                warm[has] = (d_ >= st) & (d_ < st + pd.Timedelta(days=cfg.min_baseline_days))
            detection["rebaseline_warmup"] = warm
            detection.loc[warm, "is_anomaly"] = False
        # Ghi lai baseline dang dung la "own" hay "peer" cho tung dong - rca.py
        # dung thong tin nay de cham diem Overshoot (uu tien khi dang dung
        # baseline peer, dac trung cho tram moi chua co lich su rieng).
        detection["baseline_source"] = eff_scalar.source.reindex(detection.index)

        # ===== Buoc 5: Phan tich nguyen nhan goc va de xuat (Root Cause Analysis) =====
        neighbors = build_neighbor_index(cells, cfg)
        anomaly_lookup = dict(neighbor_anomaly or {})
        anomaly_lookup.update(detection["is_anomaly"].to_dict())
        detection["drift_alert"] = detection["drift_alert"] & detection["is_anomaly"]
        detection["alert_kind"] = np.where(detection["drift_alert"], "drift",
                                           np.where(detection["is_anomaly"], "change", ""))
        drift_keys = detection.index[detection["drift_alert"]].tolist()
        alert_keys: List[tuple] = detection.index[detection["is_anomaly"] & ~detection["drift_alert"]].tolist()
        rca_df = diagnose_alerts(
            alert_keys, detection, scalar, direction, eff_direction, cells, alarms, neighbors, anomaly_lookup, cfg,
            scalar_baseline=eff_scalar.median, cm_changes=cm_changes,
            ring_direction=ring_direction, rd_baseline=eff_rd, first_seen=first_seen,
        )
        det_ref = None
        if ref_rd is not None and (drift_keys or cfg.rca_reference_fallback_conf is not None):
            # Bang dac trung "so voi tham chieu 4 tuan" dung chung cho RCA drift va G2.
            det_ref = detection.copy()
            ref_rule = rule_based_flags(scalar, ref_scalar, cfg)
            for c in ref_rule.columns:
                det_ref[c] = ref_rule[c]
            for c in [c for c in detection.columns if c.startswith(("ref_local_", "ref_radial_", "ref_shift_"))]:
                det_ref[c[len("ref_"):]] = detection[c]
        if not rca_df.empty:
            rca_df["rca_reference"] = "baseline"
        if drift_keys:
            # Canh bao troi dan: chan doan so voi THAM CHIEU 4 tuan truoc (so voi
            # baseline truot thi thay doi da bi "hap thu" nen dac trung rat nho).
            rca_drift = diagnose_alerts(
                drift_keys, det_ref, scalar, direction, ref_direction, cells, alarms, neighbors, anomaly_lookup, cfg,
                scalar_baseline=ref_scalar.median, cm_changes=cm_changes,
                ring_direction=ring_direction, rd_baseline=ref_rd, first_seen=first_seen,
            )
            rca_drift["rca_reference"] = "4w"
            rca_df = pd.concat([rca_df, rca_drift], ignore_index=True)
        if det_ref is not None and cfg.rca_reference_fallback_conf is not None and not rca_df.empty:
            # G2: canh bao "change" ma RCA khong chac chan -> cham them so voi
            # tham chieu 4 tuan (thay doi tu tu da bi baseline 14 ngay hap thu
            # mot phan); lay ket qua tham chieu neu diem cao hon ro rang.
            low = (rca_df["rca_reference"] == "baseline") & (rca_df["top_confidence"] < cfg.rca_reference_fallback_conf)
            if low.any():
                keys = list(zip(rca_df.loc[low, "cell_id"], rca_df.loc[low, "date"]))
                valid = ref_rd.is_valid.reindex(pd.MultiIndex.from_tuples(keys)).fillna(False).to_numpy()
                keys = [k for k, v in zip(keys, valid) if v]
                if keys:
                    alt = diagnose_alerts(
                        keys, det_ref, scalar, direction, ref_direction, cells, alarms, neighbors, anomaly_lookup, cfg,
                        scalar_baseline=ref_scalar.median, cm_changes=cm_changes,
                        ring_direction=ring_direction, rd_baseline=ref_rd, first_seen=first_seen,
                    ).set_index(["cell_id", "date"])
                    cur = rca_df.set_index(["cell_id", "date"])
                    better = alt.index[alt["top_confidence"].to_numpy() >=
                                       cur.loc[alt.index, "top_confidence"].to_numpy() + cfg.rca_reference_margin]
                    if len(better):
                        cols = [c for c in alt.columns if c in cur.columns]
                        cur.loc[better, cols] = alt.loc[better, cols]
                        cur.loc[better, "rca_reference"] = "4w"
                        rca_df = cur.reset_index()
        if cfg.rca_min_confidence is not None and not rca_df.empty:
            # G3: diem qua thap -> khong ket luan nguyen nhan
            rca_df["top_cause_guess"] = rca_df["top_cause"]
            und = rca_df["top_confidence"] < cfg.rca_min_confidence
            rca_df.loc[und, "top_cause"] = "UNDETERMINED"
            rca_df.loc[und, "recommendation"] = RECOMMENDATIONS["UNDETERMINED"]

        # ===== Buoc 6: Coverage Health Score =====
        # Luu y: compute_health_score tinh CHS cho TAT CA (cell, ngay) chu
        # khong chi nhung dong bat thuong - de co the ve bieu do xu huong
        # CHS lien tuc theo thoi gian cho moi cell.
        if not compute_chs:
            # Chay theo lo: CHS (can trung vi luu luong toan mang) va bang canh
            # bao duoc tinh sau khi gop moi lo (``run_batched``).
            return PipelineResult(fingerprints=fp, detection=detection, rca=rca_df, chs=pd.DataFrame(),
                                  alerts=pd.DataFrame(), cells=cells)
        chs_df = compute_health_score(scalar, detection, rca_df, cfg)

        # Ghep tat ca lai thanh bang canh bao cuoi cung (chi gom cac dong
        # bat thuong, da co day du nguyen nhan + CHS + thong tin cell).
        alerts = self._build_alert_table(detection, rca_df, chs_df, scalar, cells)

        return PipelineResult(fingerprints=fp, detection=detection, rca=rca_df, chs=chs_df, alerts=alerts, cells=cells)

    def run_batched(
        self,
        provider,
        cells: pd.DataFrame,
        alarms: Optional[pd.DataFrame] = None,
        confirmed_incident_dates: Optional[Dict[str, Set]] = None,
        cm_changes: Optional[pd.DataFrame] = None,
        rebaseline_from: Optional[Dict[str, pd.Timestamp]] = None,
        batch_size: int = 1500,
        peer_sample_per_group: int = 1000,
        log=None,
    ) -> PipelineResult:
        """Chay Buoc 3-6 theo LO CELL de khong phai giu ca mang trong bo nho.

        ``provider(cell_ids) -> FingerprintTable`` tra van tay cua mot lo cell
        (vd. ``aggregate.finalize`` tren partial da loc theo cell). Moi lo la
        mot vung dia ly lien tuc (``spatial_batches``) de cell lan can phan
        lon nam cung lo (RCA "dien rong"); lan can o lo khac coi nhu khong
        bat thuong. Hai luot:

        1. Lay bang scalar va direction cua toan mang (nho) va bang vong x
           huong cua mot MAU toi da ``peer_sample_per_group`` cell moi nhom
           peer -> thong ke baseline nhom peer (trung vi cheo cung ngay).
        2. Tung lo: baseline rieng, phat hien, RCA. Cuoi cung tinh CHS (can
           trung vi luu luong toan mang) va bang canh bao tren toan bo.
        Ket qua ``fingerprints.ring_direction`` chi giu cac cell co canh bao
        (cho dashboard).
        """
        cfg = self.cfg
        say = log or (lambda *_: None)
        batches = spatial_batches(cells, batch_size)
        peer_map = cells.set_index("cell_id")["peer_group"]
        rng = np.random.default_rng(0)
        sample = set()
        for _, g in cells.groupby("peer_group"):
            ids = g["cell_id"].to_numpy()
            sample.update(ids if len(ids) <= peer_sample_per_group else rng.choice(ids, peer_sample_per_group, replace=False))

        scal, dirs, rd_s, meta = [], [], [], None
        for i, b in enumerate(batches):
            fp = provider(b)
            meta = fp
            scal.append(fp.scalar)
            dirs.append(_baseline_cols(fp.direction))
            keep = fp.ring_direction.index.get_level_values("cell_id").isin(list(sample))
            rd_s.append(_baseline_cols(fp.ring_direction)[keep])
            say(f"      luot 1, lo {i + 1}/{len(batches)}: {len(b)} cell")
        scalar_all = pd.concat(scal).sort_index()
        direction_all = pd.concat(dirs).sort_index()
        peer_stats = {"scalar": peer_group_stats(scalar_all, peer_map, cfg),
                      "direction": peer_group_stats(direction_all, peer_map, cfg),
                      "ring_direction": peer_group_stats(pd.concat(rd_s), peer_map, cfg)}
        del rd_s, dirs
        first_seen = scalar_all.reset_index().groupby("cell_id")["date"].min()

        dets, rcas, rd_keep = [], [], []
        for i, b in enumerate(batches):
            fp = provider(b)
            r = self.run_from_fingerprints(
                fp, cells, alarms, confirmed_incident_dates, cm_changes, rebaseline_from,
                peer_stats=peer_stats, first_seen=first_seen, compute_chs=False)
            dets.append(r.detection)
            if not r.rca.empty:
                rcas.append(r.rca)
            alert_cells = r.detection.index[r.detection["is_anomaly"]].get_level_values("cell_id").unique()
            rd = fp.ring_direction
            rd_keep.append(rd[rd.index.get_level_values("cell_id").isin(alert_cells)][
                [c for c in rd.columns if c.endswith(("_mean", "_density", "_count"))]])
            say(f"      luot 2, lo {i + 1}/{len(batches)}: {int(r.detection['is_anomaly'].sum())} canh bao")
        detection = pd.concat(dets).sort_index()
        rca_df = pd.concat(rcas, ignore_index=True) if rcas else pd.DataFrame()
        chs_df = compute_health_score(scalar_all, detection, rca_df, cfg)
        alerts = self._build_alert_table(detection, rca_df, chs_df, scalar_all, cells)
        fp_out = FingerprintTable(scalar=scalar_all, ring=pd.DataFrame(), direction=pd.DataFrame(),
                                  grid=pd.DataFrame(), ring_direction=pd.concat(rd_keep).sort_index() if rd_keep else
                                  pd.DataFrame(), n_rings=meta.n_rings, n_directions=meta.n_directions,
                                  n_grid_x=meta.n_grid_x, n_grid_y=meta.n_grid_y, weight_cap_s=meta.weight_cap_s)
        return PipelineResult(fingerprints=fp_out, detection=detection, rca=rca_df, chs=chs_df, alerts=alerts,
                              cells=cells)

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
        if "drift_alert" in anomalies and anomalies["drift_alert"].any():
            # Canh bao troi dan: vi tri suy giam lay tu cum so voi tham chieu.
            dr = anomalies["drift_alert"].astype(bool)
            for c in [c for c in anomalies.columns if c.startswith(("ref_local_", "ref_shift_", "ref_radial_"))
                      and not c.endswith("_flag")]:
                tgt = c[len("ref_"):]
                if tgt in anomalies:
                    anomalies.loc[dr, tgt] = anomalies.loc[dr, c]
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
        # F2: tram/cell khac chiem vung - song cua cell khong yeu di -> canh
        # bao loai "thong tin" (xem xet toi uu, khong phai su co).
        alerts["alert_class"] = np.where(alerts.get("top_cause", pd.Series("", index=alerts.index)) == "NEIGHBOR_CHANGE",
                                         "info", "incident")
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
