"""Cac tham so co the tinh chinh cua pipeline CF-SCD.

Moi nguong ben duoi deu la diem khoi dau lay theo khuyen nghi cua ban than
thuat toan (vi du: cua so baseline 7-30 ngay). Cac gia tri nay duoc thiet
ke de hieu chinh lai theo tung thi truong/mang luoi thuc te thong qua co
che phan hoi Human-in-the-loop (con nguoi xac nhan lai ket qua) mo ta o
buoc 7 cua thuat toan (xem `pipeline.FeedbackStore`).

Toan bo pipeline (features -> baseline -> detection -> rca -> health_score)
deu nhan mot doi tuong `CFSCDConfig` lam tham so dau vao, nen muon thay doi
hanh vi thuat toan chi can tao mot `CFSCDConfig` khac, khong can sua code
logic.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CFSCDConfig:
    # ===== Hinh hoc Coverage Fingerprint (Buoc 1-2: trich xuat dac trung) =====
    # Danh sach cac "mep vong" (ring edges) tinh bang met, dung de chia
    # khong gian xung quanh moi cell thanh cac vong dong tam (Ring Feature).
    # Vi du mac dinh [0, 200, 500, 1000, 2000, 5000] nghia la co 6 vong:
    # 0-200m, 200-500m, 500-1000m, 1000-2000m, 2000-5000m va vong cuoi
    # (>5000m, khong gioi han).
    #
    # Gia tri mac dinh nay duoc hieu chuan theo mat do mau cua ban tong
    # hop hang ngay (daily-aggregate) ma pipeline tong hop/san xuat/bo phan
    # tich bien dong thuc te su dung. Vong cang min (nhieu vong, moi vong
    # hep) thi can cang nhieu mau trong moi o (bin) de ket qua on dinh
    # (xem giai thich chi tiet trong docs/algorithm_analysis.md) -
    # scripts/run_real_data_demo.py dung mot cau hinh vong min hon (~50m)
    # vi no khai thac them du lieu tu cac cell lan can/candidate (EC_1..
    # EC_11), nen mat do mau tren moi cell cao hon han so voi mot ngay du
    # lieu UE Report san xuat thong thuong.
    ring_edges_m: List[float] = field(
        default_factory=lambda: [0, 200, 500, 1000, 2000, 5000]
    )
    # So luong "lat cat" theo huong (Direction Feature): chia 360 do thanh
    # bao nhieu cung (sector). Mac dinh 12 sector => moi sector rong 30 do.
    n_direction_sectors: int = 12  # 30 degrees per sector
    # Kich thuoc mot o luoi Descartes (Grid Feature), tinh bang met.
    grid_cell_m: float = 500.0
    # Nua chieu rong vung luoi (met) quanh tam cell, theo ca truc x va y -
    # luoi se bao phu tu -grid_half_extent_m den +grid_half_extent_m.
    grid_half_extent_m: float = 2500.0  # grid covers [-extent, +extent] on x/y

    # Trong so do tin cay cho moi o (bin) Ring/Direction/Grid: cong thuc la
    # confidence = count / (count + confidence_half_count), nghia la khi so
    # mau (count) trong mot o bang dung confidence_half_count thi do tin
    # cay = 0.5. Gia tri cang nho => tin tuong ngay ca khi it mau; gia tri
    # cang lon => doi hoi nhieu mau hon moi coi gia tri trung binh cua o
    # do la dang tin cay. Dung de hien thi do mo/do tin cay tren bieu do
    # (xem real_data_viz.py) va co the dung de loc bot cac o qua it mau
    # khi phan tich.
    confidence_half_count: float = 5.0

    # ===== Tuy chon cho du lieu Mentor that (mac dinh = hanh vi cu) =====
    # Luoi: "clip" (cu) don mau nam ngoai pham vi luoi vao o vien; "drop"
    # bo mau do khoi Grid Feature (van tinh vao Ring/Direction).
    grid_outside: str = "clip"
    # True: Grid Feature luu dang THUA (moi o co du lieu la mot dong trong
    # ``FingerprintTable.grid_long``) thay vi bang rong - can khi luoi min
    # (o 50 m x pham vi 1.500 m = 3.600 o moi cell).
    grid_sparse: bool = False
    # B1 - trong so thoi gian: ten cot trong so (vi du ``weight_s``, so giay
    # ma moi phep do dai dien). None = moi dong co trong so bang nhau (cu).
    weight_col: Optional[str] = None
    # Tran trong so (giay). None = lay phan vi ``weight_cap_quantile`` cua
    # chinh du lieu dau vao (mac dinh p99), tranh de UE dung yen goi lau ap dao.
    weight_cap_s: Optional[float] = None
    weight_cap_quantile: float = 0.99
    # B1 - do tin cay theo so CUOC GOI khac nhau trong o (cot ``calls_col``,
    # vi du ``call_index``) thay vi so dong. None = dem theo dong (cu).
    calls_col: Optional[str] = None

    # Nguong phan loai chat luong tin hieu (don vi dBm) dung cho Signal
    # Feature: mau co RSRP >= rsrp_good_dbm duoc tinh la "tot"; mau co
    # RSRP <= rsrp_poor_dbm duoc tinh la "kem". Day cung la 2 moc dung de
    # chuan hoa thanh phan "chat luong tin hieu" trong Coverage Health
    # Score (xem health_score.py).
    rsrp_good_dbm: float = -95.0
    rsrp_poor_dbm: float = -110.0

    # ===== Xay dung duong chuan Baseline (Buoc 3) =====
    # Do dai cua so lich su (tinh bang ngay) dung de tinh trung binh/trung
    # vi/MAD cho tung cell - nam trong khoang 7-30 ngay ma thuat toan
    # khuyen nghi. Cua so dai hon => baseline on dinh hon nhung phan ung
    # cham hon voi thay doi that su (vi du sau khi toi uu mang).
    baseline_window_days: int = 14  # within the algorithm's recommended 7-30 day range
    # So ngay lich su toi thieu can co (sau khi da loai ngay ngoai
    # lai/su co) thi baseline cua mot cell moi duoc coi la "hop le"
    # (is_valid=True). Cell chua du so ngay nay se duoc baseline.py
    # chuyen sang dung baseline nhom peer (cung band/tech) thay the.
    min_baseline_days: int = 5
    # He so quy doi MAD (Median Absolute Deviation) ve don vi tuong duong
    # do lech chuan (std-dev) cua phan phoi chuan - hang so thong ke
    # chuan 1.4826, giup cac nguong z-score (vi du trong EWMA/CUSUM) duoc
    # dien giai nhu "so lan do lech chuan" quen thuoc.
    mad_scale: float = 1.4826  # scales MAD to be comparable to a std-dev

    # ===== Phat hien bien dong khong gian - Spatial Change Detection (Buoc 4) =====
    # --- Nguong cho bo phat hien dua tren luat (Rule-based Detection) ---
    # Canh bao neu RSRP trung binh giam >= 6 dB so voi baseline.
    rule_rsrp_drop_db: float = 6.0          # rule-based: mean RSRP drop
    # Canh bao neu ban kinh hieu dung (dist_p90) thay doi (tang hoac
    # giam) >= 30% so voi baseline.
    rule_radius_change_pct: float = 0.30    # rule-based: effective radius change
    # San mau so (m) khi tinh ty le doi ban kinh: tranh ty le khong lo khi
    # dist_p90 baseline chi vai met (cell it mau). 0 = khong san (cu).
    radius_change_floor_m: float = 0.0
    # Canh bao kieu "mat song" (outage-style): so luong mau do (sample
    # count) sut giam >= 60% so voi baseline - dau hieu dac trung cua su
    # co mat nguon/mat song RRU.
    rule_sample_drop_pct: float = 0.60      # rule-based: outage-style sample collapse
    # --- Nguong cho Spatial Similarity Index (SSI) ---
    # Neu do tuong dong (SSI, thang -1..1, cang gan 1 cang giong baseline
    # ve "hinh dang" phan bo khong gian) tut xuong duoi nguong nay thi coi
    # la bien dong khong gian cuc bo. Luu y: trong thuc nghiem SSI o trang
    # thai binh thuong thuong rat cao (~0.99), nen nguong nay cung phai
    # dat gan 1 (0.985) chu khong phai o muc giua thang do nhu truc giac
    # thong thuong (xem phan phan tich trong docs/algorithm_analysis.md).
    ssi_alert_threshold: float = 0.985      # below this similarity -> spatial change
    # --- Tham so cho bo phat hien chuoi thoi gian (Time-series Detection) ---
    # He so lam muot cua EWMA (Exponentially Weighted Moving Average):
    # gia tri cang lon thi EWMA bam sat du lieu moi nhat cang nhanh.
    ewma_alpha: float = 0.3
    # Nguong z-score (so lan MAD) de EWMA phat tin hieu canh bao.
    ewma_z_threshold: float = 3.0
    # Tham so cua CUSUM (Cumulative Sum control chart): "k" la do chenh
    # lech toi thieu (tinh theo don vi MAD cua baseline) truoc khi duoc
    # tinh vao tong luy ke - giup loc bot nhieu nho, chi tich luy lech
    # thuc su co y nghia.
    cusum_k: float = 0.5   # slack, in baseline MAD units
    # "h" la nguong quyet dinh (decision interval, don vi MAD): khi tong
    # luy ke CUSUM vuot qua h thi phat canh bao.
    cusum_h: float = 5.0   # decision interval, in baseline MAD units
    # Do dai cua so (so ngay) dung de tinh xu huong truot (trend) trong
    # bo phat hien "STL-lite" (ban rut gon cua STL decomposition).
    stl_window: int = 7
    # Nguong z-score cho phan du (residual) sau khi tru xu huong truot.
    stl_z_threshold: float = 3.0
    # So luong phuong phap (trong 3 phuong phap: rule-based, SSI,
    # time-series) can "dong y" (bo phieu) thi moi chinh thuc phat sinh
    # canh bao - day la co che Ensemble Voting giup giam ty le canh bao
    # gia, vi chi mot phuong phap bao dong rieng le co the la nhieu/sai.
    ensemble_votes_required: int = 2  # out of {rule, ssi, time-series}

    # ===== Nhom C - cai tien phat hien (mac dinh = hanh vi cu) =====
    # C1a: "raw" = SSI tren ma tran Ring x Direction tho (cu); "detrended" =
    # tru muc trung binh cua TUNG ring (co trong so density baseline) o ca
    # hien tai va baseline truoc khi tinh tuong quan, de xu huong suy hao
    # theo khoang cach khong lan at hinh dang theo huong.
    ssi_mode: str = "raw"
    # Nguong canh bao rieng cho SSI bo xu huong (phan phoi khac SSI tho).
    # Hieu chuan tren mo phong (80 cell x 35 ngay, 2 seed): SSI bo xu huong cua
    # cell binh thuong co p0,1% = 0,967 -> nguong 0,965. Can hieu chuan lai
    # tren du lieu that nhieu ngay.
    ssi_detrended_alert_threshold: float = 0.965
    # C1b: phat hien CUM o suy giam cuc bo (z-score tung o so voi baseline
    # median/MAD theo ngay, gom o lien ke tren luoi ring x huong vong tron).
    local_change: bool = False
    local_z_threshold: float = 3.0       # o "suy giam" khi z <= -nguong
    local_min_cluster_bins: int = 2      # so o toi thieu cua mot cum
    local_min_drop_db: float = 4.0       # muc giam trung binh toi thieu cua cum
    local_min_count: int = 5             # o can >= so mau nay (hien tai va baseline)
    local_mad_floor_db: float = 1.5      # san MAD (dB) tranh z qua lon khi baseline qua phang
    # C2: phieu "hinh dang" = ssi_flag HOAC local_flag (khi local_change bat).
    # Outage di thang (khong qua bo phieu) khi so mau sut >= nguong nay
    # (None = tat).
    outage_bypass_sample_drop: Optional[float] = None
    # C2: "shape" = SSI va cum cuc bo gop thanh MOT phieu (bo phieu 2/3 tren
    # rule, shape, time-series); "separate" = hai phieu rieng (bo phieu
    # ``ensemble_votes_required`` tren 4 phuong phap) - cho phep canh bao
    # bien dong chi thay doi HINH DANG (vi du lech azimuth: RSRP trung binh
    # khong doi nen rule va time-series khong bat) khi CA HAI bo phat hien
    # hinh dang cung dong y.
    shape_votes: str = "shape"
    # Khong danh gia (cell, ngay) co it hon so cuoc goi nay (can cot
    # ``n_calls`` trong Fingerprint - du lieu that). None = khong chan.
    min_calls_for_detection: Optional[int] = None
    # Khi (cell, ngay) dang dung baseline NHOM PEER (cell chua du lich su),
    # co cho phieu HINH DANG (SSI, cum cuc bo) duoc tinh khong. So hinh dang
    # vung phu cua mot cell voi trung vi cac cell KHAC HUONG la vo nghia, nen
    # tat (False) tranh canh bao hang loat trong nhung ngay dau, NHUNG lam mat
    # kha nang phat hien Overshoot o tram moi (mo phong: 100% -> 0%), nen mac
    # dinh van bat (True) o moi cau hinh.
    peer_shape_votes: bool = True

    # ===== Nhom D - van hanh tren du lieu that (mac dinh = hanh vi cu) =====
    # D3a: "all" = baseline tu moi ngay truoc do (cu); "weekday_weekend" =
    # chi so voi cac ngay CUNG LOAI (ngay thuong voi ngay thuong, T7/CN voi
    # T7/CN) trong ``baseline_lookback_days`` ngay gan nhat; khong du
    # ``min_baseline_days`` ngay cung loai thi dung moi ngay.
    baseline_day_type: str = "all"
    baseline_lookback_days: int = 49
    # so ngay CUNG LOAI toi thieu (cuoi tuan chi 2 ngay/tuan nen thap hon
    # min_baseline_days)
    baseline_min_same_type_days: int = 3
    # D3b: ngay dac biet (le, Tet, su kien dong nguoi): khong dua vao baseline
    # va khong canh bao (tru mat song di thang). Tap cac pd.Timestamp ngay.
    special_dates: frozenset = frozenset()
    # D3c: canh bao chi khi bat thuong >= so ngay lien tiep nay (ngay co du
    # lieu cua cell, cach nhau <= 2 ngay). 1 = tat. Mat song khong can cho.
    persistence_days: int = 1
    # D1: "mean" = thanh phan tin hieu cua CHS theo RSRP trung binh (cu);
    # "time_share" = theo ty le thoi gian RSRP tot/kem, cong CQI, gioi han
    # cong suat UL va drop neu Fingerprint co cac cot do (du lieu that).
    # ===== Nhom E - thay doi hinh dang tu tu (drift.py; mac dinh tat) =====
    drift_detection: bool = False
    reference_lag_days: int = 28          # tham chieu = baseline cua 4 tuan truoc
    ssi_cusum_k: float = 0.5
    ssi_cusum_h: float = 5.0
    ssi_cusum_floor: float = 0.005        # san do dao dong SSI
    drift_votes_required: int = 2         # trong 3: CUSUM-SSI, SSI tham chieu, cum tham chieu
    # Nguong rieng cho so sanh voi tham chieu 4 tuan (None = dung chung nguong
    # hang ngay); tu hieu chuan dat rieng vi khac biet sau 4 tuan tu nhien lon hon.
    ref_ssi_alert_threshold: Optional[float] = None
    ref_local_min_drop_db: Optional[float] = None
    local_pool_days: int = 1              # E3: gop n ngay cho bo cum (1 = tat)

    # ===== Nhom F - bo sung phieu (mac dinh tat) =====
    # F1: phieu "ho so theo khoang cach" - RSRP vung GAN / vung XA (moi vung
    # nua luu luong baseline) giam so voi baseline, hoac chenh lech xa - gan
    # doi (tilt cup / cong suat giam: RSRP trung binh toan cell gan nhu khong
    # doi vi UE o ria chuyen sang cell khac; SSI bo xu huong loai mat thay doi
    # theo ring). Mo phong, cell binh thuong: |chenh lech| <= 1,6 dB.
    radial_profile: bool = False
    radial_min_drop_db: float = 3.0
    radial_z_threshold: float = 3.0
    # F2: phieu "dich chuyen mau" - cum o mat >= shift_min_loss ty trong mau
    # (Poisson z <= -shift_z_threshold) trong khi RSRP cac mau con lai KHONG
    # giam (> -shift_max_rsrp_drop_db): luu luong bi tram/cell khac lay, song
    # cua cell khong doi (tram moi chiem vung) - loai "thong tin", khong phai su co.
    sample_shift: bool = False
    shift_min_loss: float = 0.5
    shift_z_threshold: float = 3.0
    shift_max_rsrp_drop_db: float = 3.0
    shift_min_mass: float = 0.10          # ty trong mau baseline toi thieu cua cum
    # F3: cell dang so voi nhom peer (tram moi) ma ban kinh lon hon peer >=
    # nguong nay va quy tac da bao -> canh bao ngay, khong cho xac nhan nhieu
    # ngay (None = tat). Cell binh thuong so voi peer: |ban kinh| < 0,1.
    peer_persistence_bypass_radius: Optional[float] = None
    # Chi ap dung F3 cho cell XUAT HIEN SAU ngay dau cua ky du lieu (tram moi
    # that). Du lieu that: ban kinh cac cell binh thuong lech nhom peer rat
    # rong (mat do tram khac nhau), nen khong ap dung cho cell co tu dau ky.
    peer_bypass_new_cells_only: bool = False
    # Nhom G (do chinh xac RCA). G1: ngay ngoai lai lien tiep (dot su co dang
    # mo) bi loai khoi cua so danh gia ngoai lai cua cac ngay sau ("dong bang"
    # baseline), toi da ``incident_freeze_days`` ngay du lieu moi dot; qua muc
    # do baseline duoc phep hap thu trang thai moi. None = tat (hanh vi cu:
    # sau ~2 tuan su co, baseline hoc luon su co).
    incident_freeze_days: Optional[int] = None
    # G2: canh bao kenh "change" co diem RCA hang dau < nguong nay thi cham
    # them so voi tham chieu 4 tuan truoc; lay ket qua tham chieu neu diem cao
    # hon it nhat ``rca_reference_margin``. Can drift_detection.
    rca_reference_fallback_conf: Optional[float] = None
    rca_reference_margin: float = 0.1
    # G3: diem hang dau < nguong -> top_cause = "UNDETERMINED" (nguyen nhan
    # du doan giu o ``top_cause_guess``).
    rca_min_confidence: Optional[float] = None
    # Nhom H. H1: chuoi thoi gian "trung thuc" - z-score chia cho do dao dong
    # thuc cua chinh cell (MAD cua do lech so voi baseline trong
    # ``ts_scale_days`` ngay truoc, toi thieu bang MAD baseline), do lech CUSUM
    # chan o +/-``ts_clip`` va CUSUM ve 0 sau moi lan bao. Khong co H1, CUSUM
    # khong bao gio reset nen phieu chuoi thoi gian bat ~80% cell-ngay binh
    # thuong (thanh phieu "mien phi").
    ts_robust: bool = False
    ts_scale_days: int = 28
    ts_clip: float = 4.0
    # H2: bang chung manh (>= so phieu nay, khong tinh phieu chuoi thoi gian)
    # thi canh bao ngay, khong cho xac nhan nhieu ngay.
    strong_votes_bypass: Optional[int] = None
    # H3: tinh ca phieu kenh 4 tuan vao tong phieu (phieu ngay + phieu 4 tuan
    # >= ``combined_votes_required``) - bat som thay doi tu tu khi moi kenh
    # chi thay mot phan.
    combined_votes_required: Optional[int] = None
    # H4: phieu xu huong - do doc RSRP cua tung o (Ring x Direction, da tru
    # trung binh vong cua ngay) tren ``trend_window_days`` ngay du lieu gan
    # nhat; cum >= local_min_cluster_bins o co z <= -trend_z va tong thay
    # doi <= -trend_min_total_db. Bat thay doi tu tu ma baseline truot hap thu.
    # H6: mot phieu khong gian/4 tuan (bat ky) keo dai >= sustained_votes_days
    # trong sustained_window_days ngay du lieu gan nhat -> canh bao.
    sustained_votes_days: Optional[int] = None
    sustained_window_days: int = 5
    trend_detection: bool = False
    trend_window_days: int = 14
    trend_min_days: int = 8
    trend_z: float = 3.0
    trend_min_total_db: float = 3.0
    chs_quality_mode: str = "mean"
    chs_quality_weights: dict = field(
        default_factory=lambda: {"signal": 0.4, "cqi": 0.2, "uplink": 0.2, "drop": 0.2}
    )

    # ===== Phan tich nguyen nhan goc - Root Cause Analysis (Buoc 5) =====
    # So luong cell lan can (gan nhat ve mat dia ly) duoc xem xet khi tinh
    # ty le tuong quan bat thuong (dung de phan biet su co cuc bo voi su
    # co dien rong - xem rca.build_neighbor_index).
    n_neighbors: int = 6
    # Ban kinh toi da (met) de mot cell/tram khac duoc coi la "lan can".
    neighbor_radius_m: float = 1500.0
    # Nguong ty le cell lan can cung bat thuong dong thoi: neu ty le nay
    # >= nguong thi ket luan day la bien dong "dien rong" (wide-area, vi
    # du do thay doi cau hinh mang quy mo lon hoac mat dien khu vuc) thay
    # vi su co rieng cua tung cell.
    neighbor_corr_threshold: float = 0.6  # shared-anomaly ratio -> "wide-area"

    # ===== Coverage Health Score (Buoc 6) =====
    # Trong so cua 5 thanh phan cau thanh chi so suc khoe vung phu (CHS,
    # thang diem 0-100). Tong 5 trong so phai bang 1.0. Y nghia tung
    # thanh phan xem chi tiet trong health_score.compute_health_score.
    chs_weights: dict = field(
        default_factory=lambda: {
            "signal_quality": 0.30,            # chat luong tin hieu (RSRP)
            "fingerprint_stability": 0.25,     # do on dinh cua Coverage Fingerprint (SSI)
            "spatial_change_magnitude": 0.25,  # do lon cua bien dong khong gian phat hien duoc
            "rca_severity": 0.10,              # muc do nghiem trong cua nguyen nhan da chan doan
            "impact": 0.10,                    # muc do anh huong (trong so theo luu luong/traffic)
        }
    )
    # Cac nguong phan hang CHS thanh 4 muc: >= chs_excellent la "Excellent",
    # tu chs_good den duoi chs_excellent la "Good", tu chs_warning den
    # duoi chs_good la "Warning", con lai (duoi chs_warning) la "Critical".
    chs_excellent: float = 85.0
    chs_good: float = 70.0
    chs_warning: float = 50.0  # below this -> Critical


def real_data_ring_edges(
    fine_step_m: float = 50.0,
    fine_until_m: float = 1500.0,
    coarse_edges_m=(2000.0, 3000.0, 5000.0),
) -> List[float]:
    """Mep vong cho du lieu Mentor that (B3).

    Vong deu ``fine_step_m`` (mac dinh 50 m) tu 0 toi ``fine_until_m``
    (mac dinh 1.500 m); sau moc do mat do mau thua dan nen cac vong duoc
    noi rong theo ``coarse_edges_m``. Moi vong deu duoc chia du 12 huong
    (``n_direction_sectors``), ke ca cac vong gan tram.

    Khong dung lam mac dinh cua ``CFSCDConfig`` - xem ghi chu o
    ``ring_edges_m`` va CLAUDE.md (vong min lam tang bao dong gia tren du
    lieu tong hop hang ngay).
    """
    n_fine = int(round(fine_until_m / fine_step_m))
    edges = [round(i * fine_step_m, 6) for i in range(n_fine + 1)]
    edges += [float(e) for e in coarse_edges_m if e > fine_until_m]
    return edges


def real_data_config(
    fine_step_m: float = 50.0,
    fine_until_m: float = 1500.0,
    coarse_edges_m=(2000.0, 3000.0, 5000.0),
    direction_step_deg: float = 30.0,
    **overrides,
) -> "CFSCDConfig":
    """Cau hinh day du cho du lieu Mentor that.

    * Ring: ``real_data_ring_edges`` (50 m toi 1.500 m, sau do 2/3/5 km).
    * Grid: o vuong bang DUNG buoc ring (``fine_step_m``), pham vi
      +/-``fine_until_m`` - doi ring thi luoi doi theo. Mau ngoai luoi bi bo
      khoi Grid Feature, luu dang thua.
    * Direction: ``360 / direction_step_deg`` sector.
    * B1: trong so ``weight_s`` (tran p99), do tin cay theo ``call_index``.
    * C: SSI bo xu huong, cum suy giam cuc bo, bo phieu 2 tren 4 (V5).
    """
    n_dirs = int(round(360.0 / direction_step_deg))
    if abs(n_dirs * direction_step_deg - 360.0) > 1e-6:
        raise ValueError("direction_step_deg phai chia het 360")
    params = dict(
        ring_edges_m=real_data_ring_edges(fine_step_m, fine_until_m, coarse_edges_m),
        n_direction_sectors=n_dirs,
        grid_cell_m=fine_step_m,
        grid_half_extent_m=fine_until_m,
        grid_outside="drop",
        grid_sparse=True,
        weight_col="weight_s",
        calls_col="call_index",
        # Nhom C (phuong an V5): SSI bo xu huong + cum suy giam cuc bo, bo
        # phieu 2 tren 4. Tren mo phong: lech azimuth 32,5% -> 46,4% ngay
        # su co, che chan 71% -> 87%, bao dong gia ~0,1%. Tren log that
        # (cay suy giam -8 dB): cum cuc bo phat hien 22-47% so voi 5-10%
        # cua SSI. Nguong can hieu chuan lai tren log nhieu ngay.
        ssi_mode="detrended",
        local_change=True,
        shape_votes="separate",
        min_calls_for_detection=30,
        radius_change_floor_m=50.0,
        # Nhom D: baseline theo loai ngay, xac nhan 2 ngay lien tiep, CHS
        # chat luong theo ty le thoi gian + KPI.
        baseline_day_type="weekday_weekend",
        persistence_days=2,
        chs_quality_mode="time_share",
        # Nhom E: thay doi hinh dang tu tu
        drift_detection=True,
        local_pool_days=3,
        # Nhom F
        radial_profile=True,
        sample_shift=True,
        peer_persistence_bypass_radius=0.5,
        peer_bypass_new_cells_only=True,
        # Nhom G
        incident_freeze_days=30,
        rca_reference_fallback_conf=0.5,
        rca_min_confidence=0.3,
        # Nhom H
        ts_robust=True,
        strong_votes_bypass=2,
        combined_votes_required=2,
        sustained_votes_days=4,
        trend_detection=True,
    )
    params.update(overrides)
    return CFSCDConfig(**params)
