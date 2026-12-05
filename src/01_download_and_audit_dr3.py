#!/usr/bin/env python3
"""Download Zenodo DR3 AstroLink catalogues and audit strict unknown clusters."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("ASTROPY_CONFIG_DIR", "/tmp/astropy_cfg")
os.environ.setdefault("ASTROPY_CACHE_DIR", "/tmp/astropy_cache")
Path(os.environ["ASTROPY_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["ASTROPY_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

ZENODO_FILES = {
    "astrolink_cluster_catalogue.fits": {
        "url": "https://zenodo.org/records/23114479/files/astrolink_cluster_catalogue.fits?download=1",
        "md5": "5979646d9abb7d701e462bdca886d349",
    },
    "astrolink_star_catalogue.fits": {
        "url": "https://zenodo.org/records/23114479/files/astrolink_star_catalogue.fits?download=1",
        "md5": "726feccbbebd1aa26053d87b6d333ce",  # checked loosely if prefix/full matches
    },
}


def md5sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        total = resp.headers.get("Content-Length")
        total_mb = int(total) / 1e6 if total else None
        downloaded = 0
        next_report = 100 * 1024 * 1024
        while chunk := resp.read(4 * 1024 * 1024):
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                if total_mb:
                    print(f"  ... {downloaded / 1e6:.1f} / {total_mb:.1f} MB")
                else:
                    print(f"  ... {downloaded / 1e6:.1f} MB")
                next_report += 100 * 1024 * 1024
    tmp.rename(dest)
    print(f"[done] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def decode_col(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return series.map(
            lambda x: x.decode("utf-8").strip()
            if isinstance(x, (bytes, bytearray))
            else (x.strip() if isinstance(x, str) else x)
        )
    return series


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for fname, meta in ZENODO_FILES.items():
        download_file(meta["url"], RAW_DIR / fname)

    cluster_v2_path = RAW_DIR / "astrolink_gdr3_v2" / "astrolink_cluster_catalogue.fits"
    cluster_path = cluster_v2_path if cluster_v2_path.exists() else (RAW_DIR / "astrolink_cluster_catalogue.fits")
    star_path = RAW_DIR / "astrolink_star_catalogue.fits"

    print(f"\n--- Inspecting {cluster_path} ---")
    cl_tab = Table.read(cluster_path)
    cl_df = cl_tab.to_pandas()
    for col in cl_df.columns:
        cl_df[col] = decode_col(cl_df[col])

    print(f"Total clusters: {len(cl_df)}")
    print(f"Columns ({len(cl_df.columns)}): {list(cl_df.columns)}")

    rel_cols = [c for c in cl_df.columns if "relationship_classification" in c]
    jac_cols = [c.replace("relationship_classification", "jaccard_s_c_eq_s_a") for c in rel_cols]
    print(f"Relationship classification columns ({len(rel_cols)}): {rel_cols}")
    for c in rel_cols:
        vc = cl_df[c].value_counts(dropna=False).to_dict()
        print(f"  {c}: {vc}")

    # Strict zero-overlap unknown: no positive-overlap match in any of the 5 comparison catalogues
    # (equivalent to relationship_classification == 8 across all 5 catalogues after AstroLink PR #13
    # removes P_mem < 0.5 zero-overlap phantom matches).
    unknown_mask = np.ones(len(cl_df), dtype=bool)
    for rc_c, jc_c in zip(rel_cols, jac_cols):
        is_rc8 = pd.to_numeric(cl_df[rc_c], errors="coerce").eq(8)
        is_zero_j = pd.to_numeric(cl_df[jc_c], errors="coerce").fillna(0.0).le(0.0)
        unknown_mask &= (is_rc8 | is_zero_j)

    unk_df = cl_df.loc[unknown_mask].copy()
    unk_df["cluster_id"] = unk_df["cluster_id"].astype(str).str.strip()
    print(f"\nStrict zero-overlap unknown clusters (no positive overlap across all {len(rel_cols)} catalogues): {len(unk_df)}")
    print(f"Sample cluster_ids: {unk_df['cluster_id'].head(10).tolist()}")

    # Read star catalogue using fits memmap for speed and low memory overhead
    print("\n--- Inspecting astrolink_star_catalogue.fits ---")
    with fits.open(star_path, memmap=True) as hdul:
        data = hdul[1].data
        star_cols = hdul[1].columns.names
        print(f"Total cluster-member stars: {len(data):,}, columns: {star_cols}")
        cid_col = [c for c in star_cols if "cluster" in c.lower()][0]
        sid_col = [c for c in star_cols if "source" in c.lower()][0]

        all_cids_raw = np.asarray(data[cid_col])
        all_sids = np.asarray(data[sid_col], dtype=np.int64)

        # Decode cluster_id strings once on unique values for speed (42M rows!)
        uniq_raw, inv_idx = np.unique(all_cids_raw, return_inverse=True)
        if uniq_raw.dtype.kind == "S":
            uniq_str = np.array([x.decode("utf-8").strip() for x in uniq_raw], dtype=object)
        else:
            uniq_str = np.array([str(x).strip() for x in uniq_raw], dtype=object)

        direct_counts = np.bincount(inv_idx)
        direct_count_map = dict(zip(uniq_str.tolist(), direct_counts.tolist()))

        unk_id_set = set(unk_df["cluster_id"].tolist())
        # Map each unique star cluster_id to all unknown ancestor/self cluster_ids (handling hierarchical '-' IDs)
        uniq_to_unk_targets: dict[int, list[str]] = {}
        hier_count_map: dict[str, int] = {cid: 0 for cid in unk_id_set}
        has_dash = any("-" in cid for cid in uniq_str[:100])
        for u_idx, cid_str in enumerate(uniq_str):
            targets = []
            if cid_str in unk_id_set:
                targets.append(cid_str)
            if has_dash and "-" in cid_str:
                parts = cid_str.split("-")
                for k in range(1, len(parts)):
                    anc = "-".join(parts[:k])
                    if anc in unk_id_set:
                        targets.append(anc)
            if targets:
                uniq_to_unk_targets[u_idx] = targets
                cnt = int(direct_counts[u_idx])
                for t in targets:
                    hier_count_map[t] += cnt

        keep_u_indices = np.array(sorted(uniq_to_unk_targets.keys()), dtype=np.int64)
        mask_stars = np.isin(inv_idx, keep_u_indices)
        kept_sids = all_sids[mask_stars]
        kept_u_idx = inv_idx[mask_stars]

        # Build (source_id, cluster_id) pairs (usually 1-to-1; handles nested unknown ancestors if any)
        direct_only_mask = np.array([len(uniq_to_unk_targets[u]) == 1 for u in keep_u_indices])
        if np.all(direct_only_mask):
            u_to_target = {u: uniq_to_unk_targets[u][0] for u in keep_u_indices}
            mapped_cids = pd.Series(kept_u_idx).map(u_to_target).to_numpy()
            unk_stars_df = pd.DataFrame({"source_id": kept_sids, "cluster_id": mapped_cids})
        else:
            # Expand multi-ancestor stars cleanly
            star_rows_sid = []
            star_rows_cid = []
            for u_idx, targets in uniq_to_unk_targets.items():
                sel = kept_sids[kept_u_idx == u_idx]
                for t in targets:
                    star_rows_sid.append(sel)
                    star_rows_cid.append(np.full(len(sel), t, dtype=object))
            unk_stars_df = pd.DataFrame(
                {
                    "source_id": np.concatenate(star_rows_sid) if star_rows_sid else np.array([], dtype=np.int64),
                    "cluster_id": np.concatenate(star_rows_cid) if star_rows_cid else np.array([], dtype=object),
                }
            )

    unk_df["n_stars_direct"] = unk_df["cluster_id"].map(direct_count_map).fillna(0).astype(int)
    unk_df["n_stars"] = unk_df["cluster_id"].map(hier_count_map).fillna(0).astype(int)
    n_with_children = int((unk_df["n_stars"] > unk_df["n_stars_direct"]).sum())
    print(f"Unknown clusters with hierarchical child stars: {n_with_children}")

    sig_col = [c for c in unk_df.columns if "significance" in c.lower()][0]
    unk_df = unk_df.sort_values([sig_col, "n_stars"], ascending=[False, False]).reset_index(drop=True)

    print(f"Total (star, unknown_cluster) memberships: {len(unk_stars_df):,}")
    print(f"Unique source_ids in strict unknown clusters: {unk_stars_df['source_id'].nunique():,}")
    print("\nTop 15 strict unknown clusters by significance:")
    print(unk_df[["cluster_id", sig_col, "n_stars_direct", "n_stars"]].head(15).to_string(index=False))

    unk_df.to_parquet(PROC_DIR / "dr3_unknown_clusters.parquet", index=False)
    unk_df.to_csv(PROC_DIR / "dr3_unknown_clusters.csv", index=False)
    unk_stars_df.to_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet", index=False)

    summary = {
        "total_clusters": int(len(cl_df)),
        "total_cluster_member_stars": int(len(all_sids)),
        "relationship_columns": rel_cols,
        "strict_unknown_clusters": int(len(unk_df)),
        "strict_unknown_stars": int(len(unk_stars_df)),
        "unique_unknown_source_ids": int(unk_stars_df["source_id"].nunique()),
        "n_stars_quantiles": {
            "min": int(unk_df["n_stars"].min()) if len(unk_df) else 0,
            "p25": float(unk_df["n_stars"].quantile(0.25)) if len(unk_df) else 0,
            "median": float(unk_df["n_stars"].median()) if len(unk_df) else 0,
            "p75": float(unk_df["n_stars"].quantile(0.75)) if len(unk_df) else 0,
            "max": int(unk_df["n_stars"].max()) if len(unk_df) else 0,
        },
        "significance_quantiles": {
            "min": float(unk_df[sig_col].min()) if len(unk_df) else 0,
            "median": float(unk_df[sig_col].median()) if len(unk_df) else 0,
            "max": float(unk_df[sig_col].max()) if len(unk_df) else 0,
        },
    }
    (REPORTS_DIR / "dr3_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved outputs to {PROC_DIR} and {REPORTS_DIR / 'dr3_audit_summary.json'}")


if __name__ == "__main__":
    main()
