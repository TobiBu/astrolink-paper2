#!/usr/bin/env python3
"""Stream-join strict unknown DR3 AstroLink cluster stars with SHBoost 2024 on AIP S3."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import ssl
import time
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

WGET_LIST_URL = "https://s3.data.aip.de:9000/shboost2024/wget-list-parquet.txt"
CA_CERT_FILE = "/etc/ssl/cert.pem"


def fetch_parquet_urls() -> list[str]:
    ctx = ssl.create_default_context(cafile=CA_CERT_FILE) if Path(CA_CERT_FILE).exists() else ssl.create_default_context()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx))
    with opener.open(WGET_LIST_URL, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    urls = [line.strip() for line in text.splitlines() if line.strip().endswith(".parquet")]
    return urls


def mad_std(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    med = np.median(arr)
    return float(1.4826 * np.median(np.abs(arr - med)))


def main() -> None:
    unk_stars_path = PROC_DIR / "dr3_unknown_cluster_stars.parquet"
    unk_clusters_path = PROC_DIR / "dr3_unknown_clusters.parquet"
    out_stars_path = PROC_DIR / "dr3_unknown_shboost_stars.parquet"
    out_summary_parquet = PROC_DIR / "dr3_unknown_shboost_summary.parquet"
    out_summary_csv = PROC_DIR / "dr3_unknown_shboost_summary.csv"

    # Incremental mode: reuse already-matched SHBoost stars for existing clusters
    unk_stars_all = pd.read_parquet(unk_stars_path)
    unk_stars_all["cluster_id"] = unk_stars_all["cluster_id"].astype(str).str.strip()
    unk_stars_all["source_id"] = unk_stars_all["source_id"].astype("int64")

    existing_sh = pd.DataFrame()
    if out_stars_path.exists():
        existing_sh = pd.read_parquet(out_stars_path)
        existing_sh["cluster_id"] = existing_sh["cluster_id"].astype(str).str.strip()
        existing_sh["source_id"] = existing_sh["source_id"].astype("int64")
        # Determine which cluster_ids were already processed in the previous run
        prev_sum_path = PROC_DIR / "dr3_unknown_shboost_summary.parquet"
        if prev_sum_path.exists():
            done_cids = set(pd.read_parquet(prev_sum_path)["cluster_id"].astype(str).str.strip())
        else:
            done_cids = set(existing_sh["cluster_id"].unique())
        todo_stars = unk_stars_all[~unk_stars_all["cluster_id"].isin(done_cids)].copy()
        print(f"Incremental SHBoost join: {len(done_cids)} clusters cached ({len(existing_sh):,} matched stars); {todo_stars['cluster_id'].nunique()} new clusters ({len(todo_stars):,} stars) to query.", flush=True)
    else:
        todo_stars = unk_stars_all.copy()

    if len(todo_stars) == 0:
        matched_df = existing_sh.copy()
        print("All clusters already matched in SHBoost cache.", flush=True)
    else:
        todo_path = PROC_DIR / "_shboost_todo_stars.parquet"
        todo_stars.to_parquet(todo_path, index=False)

        parquet_urls = fetch_parquet_urls()
        print(f"Found {len(parquet_urls)} SHBoost Parquet files on AIP S3.", flush=True)
        print(f"Sample URL: {parquet_urls[0]}", flush=True)

        # Ensure DuckDB httpfs connects directly to AIP S3 port 9000 (not blocked HTTP proxy)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ.pop(k, None)

        def make_con(threads: int = 2) -> duckdb.DuckDBPyConnection:
            c = duckdb.connect()
            c.execute("INSTALL httpfs; LOAD httpfs;")
            c.execute(f"SET threads = {threads};")
            if Path(CA_CERT_FILE).exists():
                c.execute(f"SET ca_cert_file = '{CA_CERT_FILE}';")
            c.execute("SET http_timeout = 120000;")
            c.execute("SET http_retries = 6;")
            c.execute("SET http_retry_wait_ms = 1000;")
            c.execute(
                f"""
                CREATE TABLE unk_stars AS
                SELECT CAST(source_id AS BIGINT) AS source_id, cluster_id
                FROM read_parquet('{todo_path}')
                """
            )
            return c

        con = make_con(threads=2)
        schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{parquet_urls[0]}')").df()
        cols = set(schema_df["column_name"].tolist())
        sid_col = "source_id" if "source_id" in cols else [c for c in cols if "source" in c.lower()][0]
        n_unk_stars = con.execute("SELECT COUNT(*) FROM unk_stars").fetchone()[0]
        con.close()
        print(f"Using SHBoost join key: {sid_col}; querying {n_unk_stars:,} new stars across {len(parquet_urls)} files (8 parallel workers)...", flush=True)

        # Select only physical + flag columns used downstream (skips unused xgbdist_*_mean/std to cut S3 bandwidth ~40%)
        keep_cols = [
            c for c in schema_df["column_name"]
            if c != sid_col and not c.startswith("xgbdist_") and c != "random_index"
        ]
        sh_select = ", ".join([f's."{c}"' for c in keep_cols])

        ckpt_dir = PROC_DIR / ("_shboost_incr_files" if len(existing_sh) else "_shboost_files")
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        def query_one_file(f_idx: int, url: str) -> tuple[int, int]:
            ckpt_path = ckpt_dir / f"part_{f_idx:03d}.parquet"
            if ckpt_path.exists():
                return f_idx, len(pd.read_parquet(ckpt_path))
            last_exc = None
            for attempt in range(1, 5):
                c = make_con(threads=1)
                try:
                    df_f = c.execute(
                        f"""
                        SELECT u.cluster_id, u.source_id, {sh_select}
                        FROM unk_stars u
                        INNER JOIN read_parquet('{url}') s
                          ON u.source_id = CAST(s."{sid_col}" AS BIGINT)
                        """
                    ).df()
                    c.close()
                    df_f.to_parquet(ckpt_path, index=False)
                    return f_idx, len(df_f)
                except Exception as exc:
                    c.close()
                    last_exc = exc
                    time.sleep(2.0 * attempt)
            raise RuntimeError(f"SHBoost file {f_idx} failed after 4 retries: {last_exc}")

        done_f, total_new_hits = 0, 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(query_one_file, idx, u) for idx, u in enumerate(parquet_urls)]
            for fut in as_completed(futs):
                fidx, n_h = fut.result()
                done_f += 1
                total_new_hits += n_h
                if done_f % 16 == 0 or done_f == len(parquet_urls):
                    print(f"  SHBoost progress: {done_f}/{len(parquet_urls)} files ({total_new_hits:,} new matched stars so far)", flush=True)

        matched_batches = [pd.read_parquet(ckpt_dir / f"part_{idx:03d}.parquet") for idx in range(len(parquet_urls))]
        non_empty = [b for b in matched_batches if len(b) > 0]
        new_matched = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
        print(f"\nNew matched stars across SHBoost splits: {len(new_matched):,}", flush=True)
        if len(existing_sh):
            matched_df = pd.concat([existing_sh, new_matched], ignore_index=True)
        else:
            matched_df = new_matched
        print(f"Combined matched stars across all SHBoost splits: {len(matched_df):,}", flush=True)

    # Deduplicate just in case
    before_dedup = len(matched_df)
    if len(matched_df):
        matched_df = matched_df.drop_duplicates(subset=["cluster_id", "source_id"]).reset_index(drop=True)
    if len(matched_df) != before_dedup:
        print(f"Deduplicated {before_dedup - len(matched_df)} duplicate rows.")

    matched_df.to_parquet(out_stars_path, index=False)
    print(f"Saved matched star catalogue to {out_stars_path}")

    # Aggregate per-cluster diagnostics dynamically based on available SHBoost columns
    unk_cl = pd.read_parquet(unk_clusters_path)
    sig_col = [c for c in unk_cl.columns if "significance" in c.lower()][0]

    # Map canonical physical names to actual SHBoost column names if present
    def pick_col(candidates: list[str]) -> str | None:
        lower_map = {c.lower(): c for c in matched_df.columns}
        for cand in candidates:
            if cand.lower() in lower_map:
                return lower_map[cand.lower()]
        return None

    col_map = {
        "ra": pick_col(["ra", "ra_deg"]),
        "dec": pick_col(["dec", "dec_deg"]),
        "glon": pick_col(["l", "glon", "gal_l"]),
        "glat": pick_col(["b", "glat", "gal_b"]),
        "dist": pick_col(["dist", "dist50", "dist_kpc", "d", "r_med_photogeo", "dist_pc"]),
        "xg": pick_col(["xg", "x_gal"]),
        "yg": pick_col(["yg", "y_gal"]),
        "zg": pick_col(["zg", "z_gal"]),
        "mh": pick_col(["mh", "mh50", "met", "met50", "feh", "feh50", "m_h", "fe_h"]),
        "av": pick_col(["av", "av50", "a_v", "a0"]),
        "teff": pick_col(["teff", "teff50", "logteff", "logteff50"]),
        "logg": pick_col(["logg", "logg50"]),
        "mass": pick_col(["mass", "mass50"]),
        "mg0": pick_col(["mg0", "mg"]),
        "bprp0": pick_col(["bprp0", "bp_rp0", "bprp"]),
        "gmag": pick_col(["phot_g_mean_mag", "gmag", "g"]),
    }
    print("Resolved SHBoost physical columns:", col_map)

    rows = []
    grouped = dict(tuple(matched_df.groupby("cluster_id"))) if len(matched_df) else {}
    for _, cl_row in unk_cl.iterrows():
        cid = cl_row["cluster_id"]
        n_stars = int(cl_row["n_stars"])
        sig = float(cl_row[sig_col])
        sub = grouped.get(cid)
        n_sh = len(sub) if sub is not None else 0
        frac = n_sh / n_stars if n_stars > 0 else 0.0

        rec: dict[str, object] = {
            "cluster_id": cid,
            "significance_value": round(sig, 3),
            "n_stars": n_stars,
            "n_shboost": n_sh,
            "shboost_frac": round(frac, 3),
        }

        for key in ["ra", "dec", "glon", "glat", "dist", "xg", "yg", "zg", "mh", "av", "teff", "logg", "mass", "mg0", "bprp0", "gmag"]:
            cname = col_map[key]
            if cname is None:
                continue
            if sub is not None and n_sh > 0:
                vals = pd.to_numeric(sub[cname], errors="coerce").to_numpy(dtype=float)
                finite = vals[np.isfinite(vals)]
                rec[f"{key}_med"] = round(float(np.median(finite)), 4) if len(finite) else np.nan
                if key in {"mh", "av", "dist", "zg", "mg0", "bprp0"}:
                    rec[f"{key}_mad"] = round(mad_std(finite), 4) if len(finite) >= 2 else np.nan
            else:
                rec[f"{key}_med"] = np.nan
                if key in {"mh", "av", "dist", "zg", "mg0", "bprp0"}:
                    rec[f"{key}_mad"] = np.nan

        # Placeholder columns for collaborative vetting
        rec["simbad_vizier_check"] = ""
        rec["arxiv_check"] = ""
        rec["classification"] = ""
        rec["notes"] = ""
        rows.append(rec)

    summary_df = pd.DataFrame(rows)
    summary_df.to_parquet(out_summary_parquet, index=False)
    summary_df.to_csv(out_summary_csv, index=False)

    meta_report = {
        "n_unknown_clusters": int(len(summary_df)),
        "n_unknown_clusters_with_shboost": int((summary_df["n_shboost"] > 0).sum()),
        "n_unknown_clusters_ge5_shboost": int((summary_df["n_shboost"] >= 5).sum()),
        "total_matched_stars": int(len(matched_df)),
        "resolved_columns": col_map,
    }
    (REPORTS_DIR / "shboost_crossmatch_summary.json").write_text(json.dumps(meta_report, indent=2))
    print("\n--- Cross-Match Summary ---")
    print(json.dumps(meta_report, indent=2))
    print("\nTop 15 unknown clusters with SHBoost diagnostics:")
    preview_cols = [c for c in ["cluster_id", "significance_value", "n_stars", "n_shboost", "shboost_frac", "glon_med", "glat_med", "dist_med", "mh_med", "mh_mad", "av_med"] if c in summary_df.columns]
    print(summary_df[preview_cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
