"""Danh gia do phan giai huong (vi du 20 do so voi 30 do) tren du lieu that.

Y tuong: chia ngau nhien cac CUOC GOI thanh hai nua A/B cung mot khoang thoi
gian - moi khac biet giua A va B chi la nhieu. Sau do cay vao nua B mot suy
giam (mac dinh -8 dB) trong mot "nem" huong o vong 150-600 m, quanh huong
phuc vu cua cell, va do xem moi cau hinh huong phat hien duoc bao nhieu.

Chi so cho moi cau hinh:
  * fill_rate        - ty le o (trong ban kinh dist_p90 cua cell) co >= 5 cuoc goi
  * noise_db         - trung vi |mean_A - mean_B| tren o co >= 5 cuoc goi o ca hai nua
  * ssi_null_median  - SSI(A, B) khi khong co bat thuong
  * det_ssi_W        - ty le cell bi phat hien qua SSI (nguong = phan vi 5% cua SSI
                       null -> bao dong gia 5%) voi nem rong W do
  * det_bin_W        - nhu tren, nhung dung "o suy giam manh nhat" (min mean_B - mean_A
                       tren o >= 5 cuoc goi o ca hai nua), nguong = phan vi 5% null

Cach dung:
    python scripts/eval_direction_resolution.py --measurements clean.parquet \\
        --cell-config "cell 4G.xlsx" --steps 30 20 --out out_real/direction_eval.csv
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coverage_intelligence.config import real_data_config  # noqa: E402
from coverage_intelligence.detection import _clusters, _detrend_by_ring  # noqa: E402
from coverage_intelligence.features import compute_fingerprints  # noqa: E402
from coverage_intelligence.loader_cell_config import attach_geometry, load_cell_config_xlsx  # noqa: E402
from coverage_intelligence.mentor_log import HotspotRules, limit_hotspots, load_measurements  # noqa: E402
from coverage_intelligence.real_fingerprints import select_layer, serving_direction  # noqa: E402


def _rd(fp, metric):
    cols = [c for c in fp.ring_direction.columns if c.endswith(f"_{metric}")]
    return fp.ring_direction[cols].droplevel("date")


def _ssi(a_mean, a_dens, b_mean):
    am, bm = a_mean.to_numpy(float), b_mean.reindex(a_mean.index).to_numpy(float)
    w = np.nan_to_num(a_dens.to_numpy(float))
    valid = ~np.isnan(am) & ~np.isnan(bm)
    w = np.where(valid, w, 0.0)
    ws = w.sum(axis=1, keepdims=True)
    w = w / np.where(ws == 0, 1, ws)
    am, bm = np.nan_to_num(am), np.nan_to_num(bm)
    da = am - (w * am).sum(1, keepdims=True)
    db = bm - (w * bm).sum(1, keepdims=True)
    den = np.sqrt((w * da**2).sum(1) * (w * db**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(den > 1e-9, (w * da * db).sum(1) / den, np.nan), index=a_mean.index)


def _ssi_detrended(a_mean, a_dens, b_mean, n_dirs):
    am, bm = a_mean.to_numpy(float), b_mean.reindex(a_mean.index).to_numpy(float)
    w = np.nan_to_num(a_dens.to_numpy(float))
    valid = ~np.isnan(am) & ~np.isnan(bm)
    w = np.where(valid, w, 0.0)
    ws = w.sum(axis=1, keepdims=True)
    w = w / np.where(ws == 0, 1, ws)
    am = _detrend_by_ring(np.nan_to_num(am), w, n_dirs)
    bm = _detrend_by_ring(np.nan_to_num(bm), w, n_dirs)
    den = np.sqrt((w * am**2).sum(1) * (w * bm**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(den > 1e-9, (w * am * bm).sum(1) / den, np.nan), index=a_mean.index)


def _local_cluster_stat(a_mean, a_calls, b_mean, b_calls, n_dirs, sigma_db=9.0, z_thr=2.0, min_calls=5):
    """Cum o suy giam manh nhat (tong z am nhat) - z dung sai so chuan tu
    do lech RSRP giua cac cuoc goi trong o (~9 dB tren log 1 gio)."""
    am, bm = a_mean.to_numpy(float), b_mean.reindex(a_mean.index).to_numpy(float)
    ca, cb = a_calls.to_numpy(float), b_calls.reindex(a_calls.index).to_numpy(float)
    ok = (ca >= min_calls) & (cb >= min_calls) & ~np.isnan(am) & ~np.isnan(bm)
    with np.errstate(all="ignore"):
        z = np.where(ok, (bm - am) / (sigma_db * np.sqrt(1 / np.maximum(ca, 1) + 1 / np.maximum(cb, 1))), np.nan)
    n_rings = am.shape[1] // n_dirs
    out = np.zeros(len(am))
    for i in range(len(am)):
        zz = z[i, : n_rings * n_dirs].reshape(n_rings, n_dirs)
        m = np.nan_to_num(zz, nan=0.0) <= -z_thr
        if m.any():
            out[i] = min(float(np.sum([zz[r, d] for r, d in c])) for c in _clusters(m))
    return pd.Series(out, index=a_mean.index)


def _min_bin_drop(a_mean, a_calls, b_mean, b_calls, min_calls=5):
    am, bm = a_mean.to_numpy(float), b_mean.reindex(a_mean.index).to_numpy(float)
    ok = (a_calls.to_numpy(float) >= min_calls) & (b_calls.reindex(a_calls.index).to_numpy(float) >= min_calls)
    diff = np.where(ok, bm - am, np.nan)
    with np.errstate(all="ignore"):
        return pd.Series(np.nanmin(diff, axis=1), index=a_mean.index)


def evaluate(ue: pd.DataFrame, steps, widths=(20.0, 40.0), drop_db=8.0, min_cell_calls=300, seed=0, fine_step_m=50.0):
    ue = ue.copy()
    ue["cell_id"] = ue["cell_id"].astype(str)
    calls = ue.groupby("cell_id")["call_index"].nunique()
    sd = serving_direction(ue).droplevel("date")
    cells = sorted(set(calls[calls >= min_cell_calls].index) & set(sd.index))
    ue = ue[ue["cell_id"].isin(cells)]
    half = (ue["call_index"].astype("int64").to_numpy() * 2654435761 % (2**32)) % 2
    rng = np.random.default_rng(seed)
    centers = pd.Series(sd.loc[cells, "est_azimuth_deg"].to_numpy() + rng.uniform(-30, 30, len(cells)), index=cells)

    a_ue, b_ue = ue[half == 0], ue[half == 1]
    rows = []
    for step in steps:
        cfg = real_data_config(direction_step_deg=step, fine_step_m=fine_step_m)
        fa = compute_fingerprints(a_ue, cfg)
        fb = compute_fingerprints(b_ue, cfg)
        fall = compute_fingerprints(ue, cfg)
        a_mean, a_dens, a_calls = _rd(fa, "mean"), _rd(fa, "density"), _rd(fa, "calls")
        b_mean, b_calls = _rd(fb, "mean"), _rd(fb, "calls")
        idx = a_mean.index.intersection(b_mean.index)
        a_mean, a_dens, a_calls = a_mean.loc[idx], a_dens.loc[idx], a_calls.loc[idx]

        # Do day du lieu: o trong ban kinh dist_p90 co >= 5 cuoc goi
        all_calls = _rd(fall, "calls").loc[idx]
        r90 = fall.scalar.droplevel("date").loc[idx, "dist_p90"]
        edges = np.array(cfg.ring_edges_m)
        n_dirs = cfg.n_direction_sectors
        fill = []
        for cid in idx:
            n_r = int(np.searchsorted(edges, r90[cid], side="right"))
            vals = all_calls.loc[cid].to_numpy()[: n_r * n_dirs]
            fill.append((vals >= 5).mean() if len(vals) else np.nan)
        both = (a_calls.to_numpy() >= 5) & (b_calls.loc[idx].to_numpy() >= 5)
        noise = np.abs(a_mean.to_numpy() - b_mean.loc[idx].to_numpy())[both]

        ssi_null = _ssi(a_mean, a_dens, b_mean)
        bin_null = _min_bin_drop(a_mean, a_calls, b_mean, b_calls)
        ssid_null = _ssi_detrended(a_mean, a_dens, b_mean, n_dirs)
        loc_null = _local_cluster_stat(a_mean, a_calls, b_mean, b_calls, n_dirs)
        t_ssi, t_bin = np.nanpercentile(ssi_null, 5), np.nanpercentile(bin_null, 5)
        t_ssid, t_loc = np.nanpercentile(ssid_null, 5), np.nanpercentile(loc_null, 5)
        row = {
            "huong_do": step, "so_sector": n_dirs, "so_cell": len(idx),
            "fill_rate": float(np.nanmedian(fill)),
            "calls_per_bin_median": float(np.nanmedian(np.where(all_calls.to_numpy() > 0, all_calls.to_numpy(), np.nan))),
            "noise_db": float(np.median(noise)) if noise.size else np.nan,
            "ssi_null_median": float(np.nanmedian(ssi_null)),
            "ssi_null_p5": float(t_ssi),
        }
        for W in widths:
            b_inj = b_ue.copy()
            c = b_inj["cell_id"].map(centers).to_numpy(float)
            dang = np.abs(((b_inj["bearing_deg"].to_numpy(float) - c + 180.0) % 360.0) - 180.0)
            hit = (dang <= W / 2) & b_inj["distance_m"].between(150, 600).to_numpy()
            b_inj.loc[hit, "rsrp_dbm"] = b_inj.loc[hit, "rsrp_dbm"] - drop_db
            fi = compute_fingerprints(b_inj, cfg)
            i_mean, i_calls = _rd(fi, "mean"), _rd(fi, "calls")
            ssi_inj = _ssi(a_mean, a_dens, i_mean)
            bin_inj = _min_bin_drop(a_mean, a_calls, i_mean, i_calls)
            row[f"det_ssi_{int(W)}"] = float((ssi_inj < t_ssi).mean())
            row[f"det_bin_{int(W)}"] = float((bin_inj < t_bin).mean())
            row[f"ssi_drop_median_{int(W)}"] = float(np.nanmedian(ssi_null - ssi_inj))
            row[f"det_ssid_{int(W)}"] = float((_ssi_detrended(a_mean, a_dens, i_mean, n_dirs) < t_ssid).mean())
            # cum cuc bo: thong ke <= nguong (am hon) va < 0 (co it nhat mot cum)
            loc_inj = _local_cluster_stat(a_mean, a_calls, i_mean, i_calls, n_dirs)
            row[f"det_local_{int(W)}"] = float(((loc_inj <= min(t_loc, -1e-9))).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measurements", required=True, help="Phep do da lam sach A3 (parquet, CHUA gioi han diem hut)")
    p.add_argument("--cell-config", required=True)
    p.add_argument("--steps", type=float, nargs="+", default=[30.0, 20.0])
    p.add_argument("--drop-db", type=float, default=8.0)
    p.add_argument("--seeds", type=int, default=3, help="So lan lap (khac vi tri nem cay)")
    p.add_argument("--fine-step", type=float, nargs="+", default=[50.0],
                   help="Do rong ring (m); ring tho hon ~ nhieu mau hon moi o (gia lap gop nhieu gio/ngay)")
    p.add_argument("--out", default="out_real/direction_eval.csv")
    args = p.parse_args()

    m = load_measurements(args.measurements)
    m, _, _ = limit_hotspots(m, HotspotRules())
    m = select_layer(m, "serving_outdoor")
    cfg_cells = load_cell_config_xlsx(args.cell_config)
    ue = attach_geometry(m, cfg_cells)
    res = pd.concat([
        evaluate(ue, args.steps, drop_db=args.drop_db, seed=s, fine_step_m=fs).assign(seed=s, ring_m=fs)
        for fs in args.fine_step for s in range(args.seeds)
    ])
    summary = res.drop(columns="seed").groupby(["ring_m", "huong_do"], sort=False).mean()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
