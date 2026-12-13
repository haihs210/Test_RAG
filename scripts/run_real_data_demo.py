#!/usr/bin/env python3
"""Chay Trich xuat dac trung vung phu (Buoc 1-2 cua CF-SCD) tren MOT file
xuat POWER/DISTANCE THAT cua Mentor, thay vi du lieu tong hop.

Mot file xuat nhu the nay CHI bao phu MOT khoang thoi gian (vi du mot
gio), nen CHUA co du lich su nhieu ngay de xay dung Baseline / chay Phat
hien bien dong khong gian / Phan tich nguyen nhan / Coverage Health Score
(Buoc 3-6) - nhung buoc do can file xuat nay duoc LAP LAI HANG NGAY trong
1-4+ tuan. Script nay chi minh hoa Buoc 1-2 (Coverage Fingerprint) tren DU
LIEU MANG THAT: RSRP that, khoang cach that, vi tri UE that.

Voi ``--cell-config``, MOI cell duoc do trong cac ban ghi POWER deu duoc
su dung - khong chi EC_0 cua cell dang phuc vu, ma ca EC_1..EC_11 cua MOI
cell lan can/ung vien - voi khoang cach va goc phuong vi duoc tinh BANG
HINH HOC tu toa do tram THAT. Khong co tham so nay, CHI cell dang phuc vu
duoc dung, voi khoang cach lay tu ban ghi DISTANCE va vi tri tram UOC
LUONG (khong chinh xac tuyet doi) de tinh goc phuong vi.

Cach dung:
    python scripts/run_real_data_demo.py path/to/raw_mentor.txt --out out_real/
    python scripts/run_real_data_demo.py path/to/raw_mentor.txt \\
        --cell-config path/to/cell_config.xlsx --out out_real/
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coverage_intelligence.config import CFSCDConfig, real_data_config, real_data_ring_edges  # noqa: E402
from coverage_intelligence.features import compute_fingerprints  # noqa: E402
from coverage_intelligence.loader_cell_config import attach_geometry, load_cell_config_xlsx  # noqa: E402
from coverage_intelligence.mentor_log import (  # noqa: E402
    CleaningRules,
    HotspotRules,
    clean_measurements,
    limit_hotspots,
    read_mentor_log,
    save_measurements,
)
from coverage_intelligence.real_fingerprints import (  # noqa: E402
    attach_ta_distance,
    build_fingerprint_layers,
    kpi_bin_table,
    kpi_cell_features,
    physical_features,
    select_layer,
)
from coverage_intelligence.loader_mentor import (  # noqa: E402
    estimate_site_positions,
    load_mentor_export,
    load_mentor_power_measurements,
)
from coverage_intelligence.real_data_viz import build_fingerprint_report, fig_cell_coverage_report  # noqa: E402


def _write_layer(fp, out_dir, name):
    fp.scalar.reset_index().to_csv(os.path.join(out_dir, f"fingerprint_{name}_scalar.csv"), index=False)
    fp.full_vector().reset_index().to_csv(os.path.join(out_dir, f"fingerprint_{name}_ring_and_direction.csv"), index=False)
    # Ring x Direction dang dai (chi o co du lieu)
    rd = fp.ring_direction
    parts = []
    for metric in ["mean", "density", "count", "calls", "confidence"]:
        cols = [c for c in rd.columns if c.endswith(f"_{metric}")]
        if not cols:
            continue
        s = rd[cols].copy()
        s.columns = [int(c.split("_")[1]) for c in cols]
        parts.append(s.stack().rename(metric))
    long = pd.concat(parts, axis=1).reset_index().rename(columns={"level_2": "rd"})
    long = long[long["count"] > 0]
    long["ring"], long["direction"] = np.divmod(long["rd"].astype(int), fp.n_directions)
    long.to_csv(os.path.join(out_dir, f"fingerprint_{name}_ring_x_direction.csv"), index=False)
    if fp.grid_long is not None:
        fp.grid_long.to_csv(os.path.join(out_dir, f"fingerprint_{name}_grid.csv"), index=False)


def run_with_cell_config(args):
    """Duong day du cho du lieu that (nhom A + B): doc log 1 lan, lam sach,
    gioi han diem hut, gan hinh hoc, dung 3 lop Fingerprint (serving,
    serving_outdoor, radio) co trong so thoi gian, dac trung vat ly va KPI
    uplink/trai nghiem, xuat CSV + bieu do mau."""
    out = args.out
    print(f"[1/6] Doc log {args.mentor_export} (POWER + CQI/PUSCH SINR/UL Pwr Restrict/DROP)...")
    m, kpi = read_mentor_log(args.mentor_export)
    print(f"      -> {len(m):,} phep do POWER, {m['cell_id'].nunique()} cell; {len(kpi):,} ban tin KPI; "
          f"{m['timestamp'].min()} .. {m['timestamp'].max()}")
    if not args.no_clean:
        m, clean_report = clean_measurements(m, CleaningRules())
        clean_report.to_csv(os.path.join(out, "cleaning_report.csv"), index=False, encoding="utf-8-sig")
        print("      A3 - lam sach:")
        for _, r in clean_report.iterrows():
            print(f"         - {r['quy_tac']}: loai {r['so_phep_do_bi_loai']:,} ({r['ty_le']:.1%}), con {r['con_lai']:,}")
    if args.save_parquet:
        save_measurements(m, args.save_parquet)
    m_clean = m
    m, hotspots, hs = limit_hotspots(m, HotspotRules(
        min_calls=args.hotspot_min_calls, policy=args.hotspot_policy,
        max_calls_per_point_cell=args.hotspot_max_calls))
    hotspots.to_csv(os.path.join(out, "hotspot_points.csv"), index=False)
    print(f"      A4 - diem hut (>= {args.hotspot_min_calls} cuoc goi): {hs['so_diem_hut']} diem, "
          f"{hs['phep_do_tai_diem_hut']:,} phep do ({hs['ty_le_phep_do_tai_diem_hut']:.1%}); "
          f"policy={hs['chinh_sach']}, bo {hs['phep_do_bi_bo']:,}")

    print(f"[2/6] Doc file cell {args.cell_config} va tinh khoang cach/phuong vi...")
    cell_config = load_cell_config_xlsx(args.cell_config)
    quality = cell_config.attrs.get("quality_report")
    if quality is not None:
        quality.to_csv(os.path.join(out, "cell_config_quality.csv"), index=False, encoding="utf-8-sig")
        print("      A2 - chat luong file cell:")
        for _, r in quality.iterrows():
            print(f"         - {r['van_de']}: {r['so_cell']}")
    ue = attach_geometry(m, cell_config)
    ue["cell_id"] = ue["cell_id"].astype(str)
    print(f"      -> {len(ue):,}/{len(m):,} phep do khop cell co toa do, {ue['cell_id'].nunique()} cell")
    if args.save_parsed:
        ue.to_csv(os.path.join(out, "ue_reports_parsed.csv"), index=False)

    cfg = real_data_config(fine_step_m=args.ring_step, fine_until_m=args.ring_fine_until,
                           direction_step_deg=args.direction_step)
    print(f"[3/6] Coverage Fingerprint (B1-B4): ring {args.ring_step:g} m toi {args.ring_fine_until:g} m "
          f"({len(cfg.ring_edges_m)} ring) x {cfg.n_direction_sectors} huong; luoi {cfg.grid_cell_m:g} m "
          f"(+/-{cfg.grid_half_extent_m:g} m); trong so thoi gian, do tin cay theo so cuoc goi")
    layers = build_fingerprint_layers(ue, cfg)
    cap = None
    for name, fp in layers.items():
        _write_layer(fp, out, name)
        cap = cap or fp.weight_cap_s
        print(f"      - {name}: {len(fp.scalar)} cell, tran trong so {fp.weight_cap_s:.1f} s")

    print("[4/6] Dac trung vat ly (B5): duong suy hao + huong phuc vu so voi azimuth khai bao...")
    so_clean = select_layer(ue[~ue["is_hotspot"].astype(bool)], "serving_outdoor")
    so_ta = attach_ta_distance(so_clean, kpi)
    print(f"      -> {so_ta['ta_distance_m'].notna().sum():,}/{len(so_ta):,} phep do ACTIVE ghep duoc khoang cach TA")
    phys = physical_features(so_clean, cfg, cell_config, cap, ue_with_ta=so_ta)
    phys.reset_index().to_csv(os.path.join(out, "physical_features.csv"), index=False)
    print(f"      -> {phys['pathloss_exponent'].notna().sum()} cell co fit suy hao (theo TA), "
          f"{phys['est_azimuth_deg'].notna().sum()} cell co huong phuc vu; lech toa do-TA trung vi "
          f"{phys['geo_ta_abs_err_median_m'].median():.0f} m, tuong quan trung vi {phys['geo_ta_corr'].median():.2f}")

    print("[5/6] KPI uplink/trai nghiem (B6): CQI, PUSCH SINR, gioi han cong suat UL, drop...")
    kpi_geom = attach_geometry(kpi[kpi["record_type"].astype(str) != "DISTANCE"], cell_config)
    hot_keys = set(zip(hotspots["ue_x_m"].astype(float), hotspots["ue_y_m"].astype(float)))
    kpi_hot = [(x, y) in hot_keys for x, y in zip(kpi_geom["ue_x_m"].astype(float), kpi_geom["ue_y_m"].astype(float))]
    kpi_cells = kpi_cell_features(kpi_geom, m_clean)
    not_dist = kpi_geom["record_type"].astype(str) != "DISTANCE"
    kpi_bins = kpi_bin_table(kpi_geom[~pd.Series(kpi_hot, index=kpi_geom.index) & not_dist], cfg)
    kpi_bins.to_csv(os.path.join(out, "kpi_ring_direction.csv"), index=False)
    print(f"      -> {len(kpi_cells)} cell, {len(kpi_bins):,} o Ring x Direction co KPI")

    summary = layers["serving"].scalar.add_prefix("serving_").join(
        layers["serving_outdoor"].scalar[["rsrp_mean", "pct_good", "pct_poor", "dist_p90"]].add_prefix("outdoor_"), how="left"
    ).join(layers["radio"].scalar[["sample_count", "rsrp_mean", "dist_p90"]].add_prefix("radio_"), how="left")
    summary = summary.join(phys, how="left").join(kpi_cells, how="left")
    summary.reset_index().to_csv(os.path.join(out, "cell_summary.csv"), index=False)
    print(f"      -> cell_summary.csv: {len(summary)} cell")

    print(f"[6/6] Bieu do Fingerprint (lop serving) cho {args.n_example_cells} cell nhieu o co du lieu nhat...")
    fp = layers["serving"]
    rd_calls = [c for c in fp.ring_direction.columns if c.endswith("_calls")]
    populated = (fp.ring_direction[rd_calls] >= 5).sum(axis=1).sort_values(ascending=False)
    viz_dir = os.path.join(out, "cell_fingerprints")
    os.makedirs(viz_dir, exist_ok=True)
    serving_ue = select_layer(ue, "serving")
    for cell_id, _ in populated.head(args.n_example_cells).index:
        fig = fig_cell_coverage_report(fp, serving_ue, cell_id, cfg)
        safe = cell_id.replace("/", "_")
        fig.write_html(os.path.join(viz_dir, f"{safe}.html"))
        with open(os.path.join(viz_dir, f"{safe}_features.txt"), "w", encoding="utf-8") as f:
            f.write(build_fingerprint_report(fp, cell_id, cfg))
        print(f"      -> {safe}.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mentor_export", type=str, help="Path to a raw Mentor POWER/DISTANCE export (tab-separated)")
    parser.add_argument("--cell-config", type=str, default=None, help="Optional real cell/site config .xlsx (Latitude/Longitude/azimuth/tilt)")
    parser.add_argument("--out", type=str, default="out_real")
    parser.add_argument("--site-max-distance-m", type=float, default=60.0)
    parser.add_argument("--n-example-cells", type=int, default=6, help="How many per-cell 2-panel heatmaps to render")
    parser.add_argument("--no-clean", action="store_true",
                        help="Bo qua bo loc A3 (giu Unidentified, NR, SECONDARY o san RSRQ, Weight=0)")
    parser.add_argument("--hotspot-min-calls", type=int, default=50,
                        help="A4: so cuoc goi toi thieu tai mot toa do de coi la diem hut")
    parser.add_argument("--hotspot-policy", choices=["flag", "cap", "drop"], default="cap",
                        help="A4: cach xu ly diem hut (mac dinh cap)")
    parser.add_argument("--hotspot-max-calls", type=int, default=20,
                        help="A4 (policy=cap): so cuoc goi toi da giu cho moi cap (diem hut, cell)")
    parser.add_argument("--save-parquet", type=str, default=None,
                        help="Luu bang phep do da lam sach (truoc khi gioi han diem hut) ra parquet (can pyarrow)")
    parser.add_argument("--ring-step", type=float, default=50.0,
                        help="Do rong ring min (m); o luoi Grid dung cung kich thuoc nay")
    parser.add_argument("--ring-fine-until", type=float, default=1500.0,
                        help="Ring min den khoang cach nay (m), sau do noi rong 2/3/5 km; luoi phu +/- gia tri nay")
    parser.add_argument("--direction-step", type=float, default=30.0,
                        help="Do rong moi huong (do). Danh gia 20 vs 30 do: scripts/eval_direction_resolution.py")
    parser.add_argument("--save-parsed", action="store_true",
                        help="Ghi bang phep do da gan hinh hoc ra CSV (rat lon, ~1 GB / gio log)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ===== Buoc 1-2/4: Doc du lieu dau vao va tinh goc phuong vi =====
    if args.cell_config:
        run_with_cell_config(args)
        return
    # Khong co file cau hinh cell: dung duong "don gian" - CHI cell
    # dang phuc vu (load_mentor_export), khoang cach lay tu ban ghi
    # DISTANCE, va vi tri tram UOC LUONG (khong chinh xac tuyet doi)
    # tu cac mau do GAN tram nhat (estimate_site_positions).
    print(f"[1/4] Parsing {args.mentor_export} (serving cell only; pass --cell-config "
          "to also use candidate/neighbor EC_1..EC_11 readings) ...")
    ue = load_mentor_export(args.mentor_export)
    print(f"      -> {len(ue):,} UE Report samples, {ue['cell_id'].nunique()} distinct serving cells, "
          f"time span {ue['timestamp'].min()} .. {ue['timestamp'].max()}")

    print("[2/4] No --cell-config given: estimating site position from closest-in samples "
          f"(<= {args.site_max_distance_m:.0f} m) instead of using real coordinates...")
    sites = estimate_site_positions(ue, max_distance_m=args.site_max_distance_m)
    ue = ue.merge(sites[["cell_id", "site_x_m", "site_y_m"]], on="cell_id", how="left")
    dx = ue["ue_x_m"] - ue["site_x_m"]
    dy = ue["ue_y_m"] - ue["site_y_m"]
    ue["bearing_deg"] = np.degrees(np.arctan2(dx, dy)) % 360

    n_with_bearing = ue["bearing_deg"].notna().sum()
    n_cells_with_bearing = ue.loc[ue["bearing_deg"].notna(), "cell_id"].nunique()
    print(f"      -> {n_with_bearing:,}/{len(ue):,} samples have a usable bearing, covering "
          f"{n_cells_with_bearing}/{ue['cell_id'].nunique()} cells")

    # ===== Buoc 3/4: Trich xuat Coverage Fingerprint (Buoc 1-2 cua thuat toan) =====
    print("[3/4] Extracting Coverage Fingerprints (Steps 1-2)...")
    # Dung vong (ring) MIN HON gia tri mac dinh da hieu chuan cua pipeline
    # (config.py) - chi lam duoc dieu nay vi viec gom ca cac mau cell lan
    # can/ung vien (xem buoc 1-2 o tren) da day mat do mau TREN TUNG CELL
    # len CAO HON HAN so voi mot ngay du lieu UE Report san xuat thong
    # thuong (CHI cell phuc vu), nen heatmap van on dinh o do phan giai min nay.
    # B3: vong 50 m (chia du 12 huong) toi 1.500 m, sau do noi rong 2/3/5 km.
    cfg = CFSCDConfig(ring_edges_m=real_data_ring_edges())
    fp = compute_fingerprints(ue, cfg)
    print(f"      -> {len(fp.scalar)} (cell, day) fingerprint rows, "
          f"{len(cfg.ring_edges_m)} rings x {cfg.n_direction_sectors} directions "
          f"({len(cfg.ring_edges_m) * cfg.n_direction_sectors} bins)")

    # Ghi ra cac file CSV ket qua: du lieu UE Report da xu ly, bang scalar
    # (Signal+Distance), va VECTOR FINGERPRINT DAY DU (gom ca Ring/
    # Direction/Grid) cho tung (cell, ngay).
    ue.to_csv(os.path.join(args.out, "ue_reports_parsed.csv"), index=False)
    fp.scalar.reset_index().to_csv(os.path.join(args.out, "coverage_fingerprint_scalar.csv"), index=False)
    fp.full_vector().reset_index().to_csv(os.path.join(args.out, "coverage_fingerprint_full.csv"), index=False)

    print("\nTop 15 cells by sample count:")
    cols = ["sample_count", "rsrp_mean", "rsrp_median", "pct_good", "pct_poor", "dist_mean", "dist_p90"]
    print(fp.scalar.sort_values("sample_count", ascending=False)[cols].head(15).to_string())

    # ===== Buoc 4/4: Xuat bieu do + bao cao chi tiet cho cac cell tieu bieu =====
    if "bearing_deg" in ue.columns and ue["bearing_deg"].notna().any():
        print(f"\n[4/4] Rendering Coverage Fingerprint reports (heatmap + coverage rose + real points, "
              f"plus a full Signal/Distance/Ring/Direction/Grid feature report) for the "
              f"{args.n_example_cells} best-covered cells...")
        # Chon cac cell "duoc bao phu TOT NHAT" de minh hoa - do bang so
        # O (BIN) Ring x Direction CO DU LIEU (density > 0), KHONG phai
        # chi don thuan theo tong so mau - mot cell co the co NHIEU mau
        # nhung tat ca deu tap trung o VAI o giong nhau (vi du UE dung
        # yen tai mot diem), khong the hien duoc "hinh dang" Ring x
        # Direction da dang bang mot cell co so o duoc phu rong hon.
        rd_dens_cols = [c for c in fp.ring_direction.columns if c.endswith("_density")]
        populated_bins = (fp.ring_direction[rd_dens_cols] > 0).sum(axis=1).sort_values(ascending=False)
        example_cells = [cid for cid, _ in populated_bins.head(args.n_example_cells).index]
        viz_dir = os.path.join(args.out, "cell_fingerprints")
        os.makedirs(viz_dir, exist_ok=True)
        for cell_id in example_cells:
            fig = fig_cell_coverage_report(fp, ue, cell_id, cfg)
            safe_name = cell_id.replace("/", "_")  # tranh ky tu "/" trong ten cell bi hieu nham la duong dan thu muc
            out_path = os.path.join(viz_dir, f"{safe_name}.html")
            fig.write_html(out_path)

            report = build_fingerprint_report(fp, cell_id, cfg)
            report_path = os.path.join(viz_dir, f"{safe_name}_features.txt")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)
            print(f"      -> {out_path}  +  {report_path}")
    else:
        print("\n[4/4] No cells have a usable bearing - skipping per-cell heatmaps.")

    print(
        "\nThis is only Coverage Fingerprint extraction (steps 1-2). To run "
        "Baseline / Spatial Change Detection / RCA / Coverage Health Score "
        "(steps 3-6), repeat this same export daily for 1-4+ weeks and feed "
        "the concatenated UE Report tables into "
        "CoverageIntelligencePipeline.run() instead of the synthetic generator."
    )


if __name__ == "__main__":
    main()
