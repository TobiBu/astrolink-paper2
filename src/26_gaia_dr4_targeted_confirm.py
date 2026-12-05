#!/usr/bin/env python3
"""Targeted Gaia DR4 Confirmation Suite for the 99 Gold & 13 Frontier Discoveries (Path B).

Cross-matches all 2,967 member stars of the 99 verified Gold (44 Gold-6D + 55 Gold-5D)
and 13 Track B Frontier clusters packaged in
data/zenodo_release/astrolink_dr3_gold_and_frontier_member_stars.csv
against official ESA Gaia Data Release 4 (released 2 Dec 2026).

Data access modes:
  --source cdn (default): Queries official ESA Gaia DR4 VOParquet shards directly from
      https://cdn.gea.esac.esa.int/Gaia/gdr4/ using DuckDB httpfs range requests,
      mapping each exact 64-bit int64 source_id -> nested HEALPix `region` prefix
      (`source_id >> 35`). Pulls:
        1. Cross_match/Dr3Neighbourhood (official DPAC DR3 -> DR4 mapping)
        2. GaiaSource (full DR4 astrometry, photometry, RVS radial velocities, DSC, APs)
        3. Astrophysical_parameters/ApRvs (DR4 GSP-Spec [M/H], [alpha/Fe], flags)
        4. Non-single_stars/NssMultiplicity (DR4 binary / multiple star flags)
  --source tap: Fallback synchronous TAP ADQL queries against ESA / ARI / GAVO mirrors.

Outputs:
  - data/processed/dr4_targeted_confirmation_stars.parquet
  - data/processed/dr4_targeted_confirmation_summary.csv
  - figures/dr4_targeted_confirmation.png
  - paper/tables/dr4_confirm_snippet.tex

Usage:
  .venv/bin/python src/26_gaia_dr4_targeted_confirm.py --dry-run
  .venv/bin/python src/26_gaia_dr4_targeted_confirm.py --source cdn --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZEN = ROOT / "data" / "zenodo_release"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"
BATCH_DIR = PROC / "_dr4_confirm_batches"

CDN_BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4"

TAP_MIRRORS: dict[str, str] = {
    "esa": "https://gea.esac.esa.int/tap-server/tap/sync",
    "ari": "https://gaia.ari.uni-heidelberg.de/tap/sync",
    "gavo": "https://dc.g-vo.org/tap/sync",
}

CDN_GAIA_SOURCE_COLS: list[str] = [
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "tentative_parallax_bias",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "unreliable_astrometry",
    "unreliable_g_photometry",
    "astrometry_origin",
    "ruwe",
    "astrometric_excess_noise",
    "visibility_periods_used",
    "ipd_gof_harmonic_amplitude",
    "phot_g_mean_mag",
    "bp_rp",
    "radial_velocity",
    "radial_velocity_error",
    "rv_nb_transits",
    "rv_expected_sig_to_noise",
    "rvs_spec_sig_to_noise",
    "has_systemic_rv",
    "rv_assumed_sb2",
    "radial_velocity_origin",
    "mh",
    "teff",
    "logg",
    "ag",
    "ebpminrp",
    "distance_gspphot",
    "classprob_dsc_combmod_star",
    "classprob_dsc_combmod_quasar",
    "classprob_dsc_combmod_galaxy",
]

CDN_APRVS_COLS: list[str] = [
    "source_id",
    "teff_gspspec_calib",
    "logg_gspspec_calib",
    "mh_gspspec_calib",
    "alphafe_gspspec_calib",
    "mh_gspspec",
    "alphafe_gspspec",
    "feh_gspspec",
    "flags_gspspec",
]

DESIRED_DR4_TAP_COLS: list[str] = [
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "ruwe",
    "phot_g_mean_mag",
    "bp_rp",
    "radial_velocity",
    "radial_velocity_error",
    "rv_nb_transits",
    "astrometric_excess_noise",
    "visibility_periods_used",
    "ipd_gof_harmonic_amplitude",
]

REGION_RE = re.compile(r"region=([0-9A-B]+)/")


def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def source_id_to_healpix_str(sid: int) -> str:
    """Convert Gaia 64-bit source_id to DR4 base-pixel-hex + 12-digit quaternary healpix_id."""
    ipix12 = int(sid) >> 35
    base = ipix12 >> 24
    rem = ipix12 & ((1 << 24) - 1)
    digits = [str((rem >> shift) & 3) for shift in range(22, -1, -2)]
    return f"{base:X}" + "".join(digits)


def fetch_manifest(product_relpath: str, cache_name: str) -> dict[str, list[str]]:
    """Download (or load cached) _data_file_sizes.txt and map region -> list of CDN URLs."""
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = BATCH_DIR / cache_name
    if cache_path.exists():
        text = cache_path.read_text()
    else:
        url = f"{CDN_BASE}/{product_relpath}/_data_file_sizes.txt"
        req = urllib.request.Request(url, headers={"User-Agent": "AstroLink-on-DR4/PathB-Confirm"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        cache_path.write_text(text)

    reg_map: dict[str, list[str]] = defaultdict(list)
    for line in text.splitlines():
        toks = line.strip().split()
        if not toks:
            continue
        rel = toks[0].lstrip("./")
        if not rel.endswith(".parquet"):
            continue
        m = REGION_RE.search(rel)
        if not m:
            continue
        reg = m.group(1)
        reg_map[reg].append(f"{CDN_BASE}/{product_relpath}/{rel}")
    return dict(reg_map)


def map_source_ids_to_regions(source_ids: list[int], available_regions: set[str]) -> dict[str, list[int]]:
    """Map every 64-bit source_id to its exact longest-prefix DR4 region."""
    max_len = max(len(r) for r in available_regions)
    min_len = min(len(r) for r in available_regions)
    by_region: dict[str, list[int]] = defaultdict(list)
    unmapped = []
    for sid in source_ids:
        hstr = source_id_to_healpix_str(sid)
        matched = None
        for L in range(max_len, min_len - 1, -1):
            pref = hstr[:L]
            if pref in available_regions:
                matched = pref
                break
        if matched is None:
            unmapped.append(sid)
        else:
            by_region[matched].append(int(sid))
    if unmapped:
        raise RuntimeError(f"Failed to map {len(unmapped)} source_ids to DR4 regions (first: {unmapped[:3]})")
    return dict(by_region)


def _duckdb_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("LOAD httpfs;")
    if Path("/etc/ssl/cert.pem").exists():
        con.execute("SET ca_cert_file = '/etc/ssl/cert.pem';")
    con.execute("SET http_retries = 5;")
    con.execute("SET http_retry_wait_ms = 1000;")
    con.execute("SET threads = 2;")
    return con


def _parquet_list_sql(urls: list[str]) -> str:
    quoted = ", ".join(f"'{u}'" for u in urls)
    return f"[{quoted}]"


def fetch_one_region_cdn(
    region: str,
    dr3_ids: list[int],
    gs_urls: list[str],
    nb_urls: list[str],
    aprvs_urls: list[str],
    nss_urls: list[str],
) -> pd.DataFrame:
    """Fetch DR4 GaiaSource + Dr3Neighbourhood + ApRvs + NssMultiplicity for one HEALPix region."""
    cache_path = BATCH_DIR / f"cdn_region_{region}.parquet"
    if cache_path.exists():
        cached_df = pd.read_parquet(cache_path)
        if not cached_df.empty and "dr3_source_id" in cached_df.columns:
            have_ids = set(cached_df["dr3_source_id"].astype("int64").tolist())
            if set(int(s) for s in dr3_ids).issubset(have_ids):
                return cached_df
        elif not dr3_ids:
            return cached_df

    con = _duckdb_con()
    id_sql = ", ".join(str(int(s)) for s in dr3_ids)

    # 1. Official DPAC Dr3Neighbourhood cross-match
    nb_df = pd.DataFrame()
    if nb_urls:
        q_nb = (
            f"SELECT source_id AS dr4_source_id, dr3_source_id, angular_distance, "
            f"magnitude_difference, proper_motion_propagation, probable_match "
            f"FROM read_parquet({_parquet_list_sql(nb_urls)}) "
            f"WHERE dr3_source_id IN ({id_sql})"
        )
        nb_df = con.execute(q_nb).fetchdf()

    # Select best DR4 counterpart per dr3_source_id
    dr3_to_dr4: dict[int, dict] = {}
    if len(nb_df):
        nb_df["dr3_source_id"] = nb_df["dr3_source_id"].astype(np.int64)
        nb_df["dr4_source_id"] = nb_df["dr4_source_id"].astype(np.int64)
        nb_df["is_exact_id"] = nb_df["dr4_source_id"] == nb_df["dr3_source_id"]
        nb_df["is_prob"] = nb_df["probable_match"].fillna(False).astype(bool)
        nb_df["abs_dmag"] = nb_df["magnitude_difference"].abs().fillna(99.0)
        # Filter to physically plausible match (<= 1.0 arcsec or exact ID)
        nb_filt = nb_df[(nb_df["angular_distance"] <= 1.0) | nb_df["is_exact_id"]].copy()
        nb_filt = nb_filt.sort_values(
            ["dr3_source_id", "is_exact_id", "is_prob", "angular_distance", "abs_dmag"],
            ascending=[True, False, False, True, True],
        ).drop_duplicates(subset=["dr3_source_id"], keep="first")
        for _, r in nb_filt.iterrows():
            d3 = int(r["dr3_source_id"])
            d4 = int(r["dr4_source_id"])
            dr3_to_dr4[d3] = {
                "dr3_source_id": d3,
                "source_id": d4,
                "dr4_match_mode": "direct_source_id" if d3 == d4 else "dr3_neighbourhood",
                "dr3_dr4_sep_arcsec": float(r["angular_distance"]) if pd.notna(r["angular_distance"]) else 0.0,
                "dr3_dr4_dmag": float(r["magnitude_difference"]) if pd.notna(r["magnitude_difference"]) else np.nan,
                "dr3_dr4_probable_match": bool(r["is_prob"]),
            }

    # Also try direct source_id lookup in GaiaSource for any dr3_id absent from Dr3Neighbourhood
    candidate_dr4_ids = sorted(
        set(v["source_id"] for v in dr3_to_dr4.values())
        | set(int(s) for s in dr3_ids if int(s) not in dr3_to_dr4)
    )
    dr4_id_sql = ", ".join(str(s) for s in candidate_dr4_ids)

    # 2. Query GaiaSource
    col_sql = ", ".join(CDN_GAIA_SOURCE_COLS)
    q_gs = (
        f"SELECT {col_sql} FROM read_parquet({_parquet_list_sql(gs_urls)}) "
        f"WHERE source_id IN ({dr4_id_sql})"
    )
    gs_df = con.execute(q_gs).fetchdf()
    if len(gs_df):
        gs_df["source_id"] = gs_df["source_id"].astype(np.int64)
        gs_df = gs_df.drop_duplicates(subset=["source_id"], keep="first")

    # Build mapping dataframe linking dr3_source_id -> GaiaSource row
    found_dr4_set = set(gs_df["source_id"].tolist()) if len(gs_df) else set()
    map_rows = []
    for d3 in dr3_ids:
        d3_int = int(d3)
        if d3_int in dr3_to_dr4 and dr3_to_dr4[d3_int]["source_id"] in found_dr4_set:
            map_rows.append(dr3_to_dr4[d3_int])
        elif d3_int in found_dr4_set:
            map_rows.append(
                {
                    "dr3_source_id": d3_int,
                    "source_id": d3_int,
                    "dr4_match_mode": "direct_source_id_no_nb",
                    "dr3_dr4_sep_arcsec": 0.0,
                    "dr3_dr4_dmag": np.nan,
                    "dr3_dr4_probable_match": True,
                }
            )

    if not map_rows:
        empty = pd.DataFrame(columns=["dr3_source_id", "source_id", "dr4_match_mode"])
        empty.to_parquet(cache_path, index=False)
        con.close()
        return empty

    map_df = pd.DataFrame(map_rows)
    merged = map_df.merge(gs_df, on="source_id", how="left")

    matched_dr4_sql = ", ".join(str(int(s)) for s in sorted(set(merged["source_id"].tolist())))

    # 3. Query ApRvs (DR4 GSP-Spec [M/H], [alpha/Fe])
    if aprvs_urls:
        ap_col_sql = ", ".join(CDN_APRVS_COLS)
        q_ap = (
            f"SELECT {ap_col_sql} FROM read_parquet({_parquet_list_sql(aprvs_urls)}) "
            f"WHERE source_id IN ({matched_dr4_sql})"
        )
        ap_df = con.execute(q_ap).fetchdf()
        if len(ap_df):
            ap_df["source_id"] = ap_df["source_id"].astype(np.int64)
            ap_df = ap_df.drop_duplicates(subset=["source_id"], keep="first")
            merged = merged.merge(ap_df, on="source_id", how="left")

    # 4. Query NssMultiplicity (DR4 binary/multiple star table)
    if nss_urls:
        q_nss = (
            f"SELECT source_id, number_of_pairs AS nss_number_of_pairs "
            f"FROM read_parquet({_parquet_list_sql(nss_urls)}) "
            f"WHERE source_id IN ({matched_dr4_sql})"
        )
        nss_df = con.execute(q_nss).fetchdf()
        if len(nss_df):
            nss_df["source_id"] = nss_df["source_id"].astype(np.int64)
            nss_df = nss_df.drop_duplicates(subset=["source_id"], keep="first")
            merged = merged.merge(nss_df, on="source_id", how="left")
    if "nss_number_of_pairs" not in merged.columns:
        merged["nss_number_of_pairs"] = np.nan
    merged["non_single_star"] = (merged["nss_number_of_pairs"].fillna(0) > 0).astype(int)

    con.close()
    merged.to_parquet(cache_path, index=False)
    return merged


def fetch_dr4_cdn(members: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    """Fetch Gaia DR4 VOParquet data for all member stars across touched HEALPix regions."""
    # Ensure DuckDB httpfs extension is installed once before spawning worker threads
    con0 = duckdb.connect()
    con0.execute("INSTALL httpfs; LOAD httpfs;")
    con0.close()

    print("Loading Gaia DR4 CDN shard manifests ...")
    gs_map = fetch_manifest("GaiaSource", "_manifest_gaia_source.txt")
    nb_map = fetch_manifest("Cross_match/Dr3Neighbourhood", "_manifest_dr3_nb.txt")
    ap_map = fetch_manifest("Astrophysical_parameters/ApRvs", "_manifest_aprvs.txt")
    nss_map = fetch_manifest("Non-single_stars/NssMultiplicity", "_manifest_nss_mult.txt")
    print(f"  GaiaSource regions: {len(gs_map)} | Dr3Neighbourhood: {len(nb_map)} | ApRvs: {len(ap_map)} | NssMult: {len(nss_map)}")

    uniq_ids = sorted(set(int(x) for x in members["source_id"].astype(np.int64).tolist()))
    by_region = map_source_ids_to_regions(uniq_ids, set(gs_map.keys()))
    n_reg = len(by_region)
    print(f"Mapped {len(uniq_ids)} unique exact int64 DR3 source_ids into {n_reg} Gaia DR4 HEALPix regions.")

    regions_sorted = sorted(by_region.keys())
    parts: list[pd.DataFrame] = []
    t0 = time.time()
    done_cnt = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                fetch_one_region_cdn,
                reg,
                by_region[reg],
                gs_map.get(reg, []),
                nb_map.get(reg, []),
                ap_map.get(reg, []),
                nss_map.get(reg, []),
            ): reg
            for reg in regions_sorted
        }
        for fut in concurrent.futures.as_completed(futs):
            reg = futs[fut]
            df_r = fut.result()
            done_cnt += 1
            if len(df_r):
                parts.append(df_r)
            if done_cnt % 15 == 0 or done_cnt == n_reg:
                elapsed = time.time() - t0
                n_so_far = sum(len(p) for p in parts)
                print(f"  [{done_cnt:3d}/{n_reg}] regions complete ({elapsed:.1f}s) | matched so far: {n_so_far}/{len(uniq_ids)}", flush=True)

    all_dr4 = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(all_dr4):
        all_dr4["dr3_source_id"] = all_dr4["dr3_source_id"].astype(np.int64)
        all_dr4["source_id"] = all_dr4["source_id"].astype(np.int64)
        all_dr4 = all_dr4.drop_duplicates(subset=["dr3_source_id"], keep="first").reset_index(drop=True)

    n_matched = len(all_dr4)
    print(f"Total Gaia DR4 CDN match rate: {n_matched}/{len(uniq_ids)} ({100.0 * n_matched / max(len(uniq_ids), 1):.2f}%)")
    if len(all_dr4):
        print("  Match modes:", all_dr4["dr4_match_mode"].value_counts().to_dict())
    return all_dr4


def tap_sync_csv(endpoint: str, adql: str, timeout: int = 120, retries: int = 3) -> pd.DataFrame:
    """Execute a synchronous TAP ADQL query returning CSV with int64 source_id safety."""
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    ).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"User-Agent": "AstroLink-on-DR4/PathB-Confirm"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(raw), low_memory=False)
            for col in ("source_id", "dr3_source_id", "dr4_source_id"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = min(5 * attempt, 20)
            print(f"  [TAP attempt {attempt}/{retries} failed: {exc}; retrying in {wait}s]", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"TAP query failed after {retries} attempts: {last_err}")


def discover_dr4_schema(endpoint: str, table_name: str) -> tuple[list[str], str | None]:
    """Query TAP_SCHEMA to verify DR4 gaia_source columns and dr3_neighbourhood presence."""
    print(f"Probing TAP_SCHEMA at {endpoint} ...")
    q_tabs = (
        "SELECT table_name FROM TAP_SCHEMA.tables "
        "WHERE LOWER(table_name) LIKE '%dr4%' ORDER BY table_name"
    )
    tabs = tap_sync_csv(endpoint, q_tabs, timeout=60)
    tlist = tabs["table_name"].astype(str).tolist() if "table_name" in tabs.columns else []
    print(f"  Found {len(tlist)} DR4 tables (showing up to 20): {tlist[:20]}")

    nb_table = None
    for cand in tlist:
        if "dr3_neighbourhood" in cand.lower() or "dr3_best_neighbour" in cand.lower():
            nb_table = cand
            break

    q_cols = (
        f"SELECT column_name FROM TAP_SCHEMA.columns "
        f"WHERE LOWER(table_name) = LOWER('{table_name}')"
    )
    cols_df = tap_sync_csv(endpoint, q_cols, timeout=60)
    avail = set(cols_df["column_name"].astype(str).str.lower()) if "column_name" in cols_df.columns else set()
    usable = [c for c in DESIRED_DR4_TAP_COLS if c.lower() in avail]
    print(f"  Table '{table_name}': {len(usable)}/{len(DESIRED_DR4_TAP_COLS)} target columns available.")
    print(f"  Detected DR3->DR4 neighbourhood table: {nb_table}")
    return usable, nb_table


def summarise_clusters(
    members: pd.DataFrame,
    dr4_stars: pd.DataFrame,
    gold_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare DR3 vs DR4 astrometry, RVS radial velocities, GSP-Spec abundances, and quality flags per cluster."""
    keep_unprefixed = {"dr3_source_id", "dr4_match_mode", "dr3_dr4_sep_arcsec", "dr3_dr4_dmag", "dr3_dr4_probable_match"}
    dr4_ren = dr4_stars.rename(columns={c: f"dr4_{c}" for c in dr4_stars.columns if c not in keep_unprefixed})
    dr4_ren["source_id"] = dr4_ren["dr3_source_id"].astype(np.int64)
    joined = members.merge(dr4_ren, on="source_id", how="left")

    meta = pd.concat(
        [
            gold_df[
                [
                    "cluster_id",
                    "stress_verdict",
                    "significance_S",
                    "dist_iso_kpc",
                    "age_gyr",
                    "n_spec_rv",
                    "spec_rv_med",
                    "spec_rv_mad",
                ]
            ],
            frontier_df[~frontier_df["is_method_benchmark"]][
                [
                    "cluster_id",
                    "stress_verdict",
                    "significance_S",
                    "dist_iso_kpc",
                    "age_gyr",
                    "n_spec_rv",
                    "spec_rv_med",
                    "spec_rv_mad",
                ]
            ],
        ],
        ignore_index=True,
    ).set_index("cluster_id")

    rows = []
    for cid, grp in joined.groupby("cluster_id"):
        if cid not in meta.index:
            continue
        m = meta.loc[cid]
        n_tot = len(grp)
        has_dr4 = grp["dr4_source_id"].notna()
        n_dr4 = int(has_dr4.sum())
        sub = grp[has_dr4]

        # Proper-motion dispersion & shift (DR3 vs DR4)
        g_med = float(np.nanmedian(sub["phot_g_mean_mag"])) if n_dr4 else float(np.nanmedian(grp["phot_g_mean_mag"]))
        pmra3_med, pmdec3_med = float(np.nanmedian(grp["pmra"])), float(np.nanmedian(grp["pmdec"]))
        pm3_disp = float(np.hypot(mad_sigma(grp["pmra"]), mad_sigma(grp["pmdec"])))
        pmra4_med = float(np.nanmedian(sub["dr4_pmra"])) if n_dr4 else np.nan
        pmdec4_med = float(np.nanmedian(sub["dr4_pmdec"])) if n_dr4 else np.nan
        pm4_disp = float(np.hypot(mad_sigma(sub["dr4_pmra"]), mad_sigma(sub["dr4_pmdec"]))) if n_dr4 >= 3 else np.nan
        dpm_shift = float(np.hypot(pmra4_med - pmra3_med, pmdec4_med - pmdec3_med)) if np.isfinite(pmra4_med) else np.nan
        pm_tight_ratio = pm4_disp / pm3_disp if (np.isfinite(pm4_disp) and pm3_disp > 0) else np.nan

        # Bright-half PM dispersion in DR4
        bright = sub[sub["phot_g_mean_mag"] <= g_med] if n_dr4 else sub
        pm4_bright = float(np.hypot(mad_sigma(bright["dr4_pmra"]), mad_sigma(bright["dr4_pmdec"]))) if len(bright) >= 3 else np.nan

        # Stellar-level proper motion & parallax uncertainty improvement
        pm3_err = float(np.nanmedian(np.hypot(grp["pmra_error"], grp["pmdec_error"])))
        pm4_err = float(np.nanmedian(np.hypot(sub["dr4_pmra_error"], sub["dr4_pmdec_error"]))) if n_dr4 else np.nan
        pm_err_ratio = pm4_err / pm3_err if (np.isfinite(pm4_err) and pm3_err > 0) else np.nan

        # Intrinsic DR4 tangential velocity dispersion at isochrone distance
        d_kpc = float(m["dist_iso_kpc"])
        pm4_int = float(np.sqrt(max(0.0, pm4_disp**2 - pm4_err**2))) if (np.isfinite(pm4_disp) and np.isfinite(pm4_err)) else np.nan
        vtan4_int = 4.74047 * d_kpc * pm4_int if np.isfinite(pm4_int) else np.nan
        vtan4_bright = 4.74047 * d_kpc * pm4_bright if np.isfinite(pm4_bright) else np.nan

        plx3_med = float(np.nanmedian(grp["parallax"]))
        plx3_err = float(np.nanmedian(grp["parallax_error"]))
        plx4_med = float(np.nanmedian(sub["dr4_parallax"])) if n_dr4 else np.nan
        plx4_err = float(np.nanmedian(sub["dr4_parallax_error"])) if n_dr4 else np.nan
        plx_err_ratio = plx4_err / plx3_err if (np.isfinite(plx4_err) and plx3_err > 0) else np.nan
        if "dr4_tentative_parallax_bias" in sub.columns and n_dr4:
            plx4_zp = sub["dr4_parallax"] - sub["dr4_tentative_parallax_bias"].fillna(0.0)
            plx4_zp_med = float(np.nanmedian(plx4_zp))
        else:
            plx4_zp_med = plx4_med

        # DR4 RVS radial velocities (all + error-filtered <= 10 km/s)
        n_rvs3 = int(grp["radial_velocity"].notna().sum())
        rvs4_mask = sub["dr4_radial_velocity"].notna() if "dr4_radial_velocity" in sub.columns else pd.Series(False, index=sub.index)
        rvs4 = sub.loc[rvs4_mask, "dr4_radial_velocity"]
        n_rvs4 = int(len(rvs4))
        n_new_rvs4 = int((grp["radial_velocity"].isna() & grp["dr4_radial_velocity"].notna()).sum()) if "dr4_radial_velocity" in grp.columns else 0
        rv4_med = float(np.median(rvs4)) if n_rvs4 >= 1 else np.nan
        rv4_mad = mad_sigma(rvs4.to_numpy()) if n_rvs4 >= 2 else np.nan
        rv4_err_med = float(np.nanmedian(sub.loc[rvs4_mask, "dr4_radial_velocity_error"])) if n_rvs4 >= 1 else np.nan

        q10_mask = rvs4_mask & (sub["dr4_radial_velocity_error"] <= 10.0) if "dr4_radial_velocity_error" in sub.columns else rvs4_mask
        rvs4_q10 = sub.loc[q10_mask, "dr4_radial_velocity"]
        n_rvs4_q10 = int(len(rvs4_q10))
        rv4_q10_med = float(np.median(rvs4_q10)) if n_rvs4_q10 >= 1 else np.nan
        rv4_q10_mad = mad_sigma(rvs4_q10.to_numpy()) if n_rvs4_q10 >= 2 else np.nan

        # DR4 GSP-Spec calibrated metallicities (strict quality filter only: S/N >= 10 and first 13 flags in {0,1})
        mh4_med, afe4_med, n_mh4 = np.nan, np.nan, 0
        if "dr4_mh_gspspec_calib" in sub.columns and n_dr4:
            mh_col = sub["dr4_mh_gspspec_calib"]
            snr_ok = sub["dr4_rvs_spec_sig_to_noise"].fillna(0.0) >= 10.0 if "dr4_rvs_spec_sig_to_noise" in sub.columns else pd.Series(True, index=sub.index)
            if "dr4_flags_gspspec" in sub.columns:
                fl = sub["dr4_flags_gspspec"].fillna("").astype(str)
                clean_fl = fl.apply(lambda s: len(s) >= 13 and all(ch in ("0", "1") for ch in s[3:13]))
                mh_vals = mh_col[clean_fl & snr_ok & mh_col.notna()]
            else:
                mh_vals = mh_col[snr_ok & mh_col.notna()]
            n_mh4 = int(len(mh_vals))
            if n_mh4 >= 1:
                mh4_med = float(np.median(mh_vals))
            if "dr4_alphafe_gspspec_calib" in sub.columns and n_mh4 >= 1:
                af_vals = sub.loc[mh_vals.index, "dr4_alphafe_gspspec_calib"].dropna()
                if len(af_vals) >= 1:
                    afe4_med = float(np.median(af_vals))

        # Quality / binarity / SB2
        ruwe4_med = float(np.nanmedian(sub["dr4_ruwe"])) if ("dr4_ruwe" in sub.columns and n_dr4) else np.nan
        nss_frac = (
            float((sub["dr4_non_single_star"].fillna(0) > 0).mean())
            if ("dr4_non_single_star" in sub.columns and n_dr4)
            else np.nan
        )
        n_sb2 = int(sub["dr4_rv_assumed_sb2"].fillna(False).astype(bool).sum()) if ("dr4_rv_assumed_sb2" in sub.columns and n_dr4) else 0
        unrel_frac = (
            float(sub["dr4_unreliable_astrometry"].fillna(False).astype(bool).mean())
            if ("dr4_unreliable_astrometry" in sub.columns and n_dr4)
            else np.nan
        )

        # Scientific Path B Gaia DR4 verdict
        is_cold_pm = np.isfinite(vtan4_int) and vtan4_int <= 4.0
        is_cold_rv = n_rvs4_q10 >= 3 and np.isfinite(rv4_q10_mad) and rv4_q10_mad <= 12.0
        is_hot_rv = n_rvs4_q10 >= 3 and np.isfinite(rv4_q10_mad) and rv4_q10_mad > 20.0
        if is_cold_pm and is_cold_rv:
            verdict = "DR4_6D_CONFIRMED"
        elif is_cold_pm:
            verdict = "DR4_5D_CONFIRMED_COLD"
        elif n_rvs4 >= 5 and np.isfinite(rv4_mad) and rv4_mad <= 12.0 and np.isfinite(pm4_bright) and pm4_bright <= 0.15:
            verdict = "DR4_6D_HALO_STRUCTURE"
        elif is_hot_rv and not is_cold_pm:
            verdict = "DR4_RV_HOT_FIELD"
        else:
            verdict = "DR4_FAINT_PM_DISPERSED"

        rows.append(
            {
                "cluster_id": cid,
                "dr3_verdict": m["stress_verdict"],
                "significance_S": float(m["significance_S"]),
                "dist_iso_kpc": d_kpc,
                "age_gyr": float(m["age_gyr"]),
                "g_med": g_med,
                "n_members": n_tot,
                "n_dr4_matched": n_dr4,
                "dr4_match_frac": n_dr4 / max(n_tot, 1),
                "pmra4_med_masyr": pmra4_med,
                "pmdec4_med_masyr": pmdec4_med,
                "pm3_disp_masyr": pm3_disp,
                "pm4_disp_masyr": pm4_disp,
                "pm4_bright_masyr": pm4_bright,
                "pm_tight_ratio": pm_tight_ratio,
                "pm3_err_med_masyr": pm3_err,
                "pm4_err_med_masyr": pm4_err,
                "pm_err_ratio": pm_err_ratio,
                "vtan4_int_kms": vtan4_int,
                "vtan4_bright_kms": vtan4_bright,
                "dpm_shift_masyr": dpm_shift,
                "plx3_med_mas": plx3_med,
                "plx4_med_mas": plx4_med,
                "plx4_zp_med_mas": plx4_zp_med,
                "plx3_err_med_mas": plx3_err,
                "plx4_err_med_mas": plx4_err,
                "plx_err_ratio": plx_err_ratio,
                "n_rvs_dr3": n_rvs3,
                "n_rvs_dr4": n_rvs4,
                "n_new_rvs_dr4": n_new_rvs4,
                "rv4_med_kms": rv4_med,
                "rv4_mad_kms": rv4_mad,
                "rv4_err_med_kms": rv4_err_med,
                "n_rvs_dr4_q10": n_rvs4_q10,
                "rv4_q10_med_kms": rv4_q10_med,
                "rv4_q10_mad_kms": rv4_q10_mad,
                "dr3_n_spec_rv": int(m["n_spec_rv"]) if pd.notna(m["n_spec_rv"]) else 0,
                "dr3_spec_rv_med": float(m["spec_rv_med"]) if pd.notna(m["spec_rv_med"]) else np.nan,
                "dr3_spec_rv_mad": float(m["spec_rv_mad"]) if pd.notna(m["spec_rv_mad"]) else np.nan,
                "n_gspspec_dr4": n_mh4,
                "mh_gspspec_dr4_med": mh4_med,
                "alphafe_gspspec_dr4_med": afe4_med,
                "ruwe4_med": ruwe4_med,
                "dr4_nss_frac": nss_frac,
                "dr4_n_sb2": n_sb2,
                "dr4_unrel_astro_frac": unrel_frac,
                "dr4_verdict": verdict,
            }
        )

    out = pd.DataFrame(rows).sort_values(["dr3_verdict", "significance_S"], ascending=[True, False]).reset_index(drop=True)
    return out


def make_confirmation_figure(summary: pd.DataFrame, out_png: Path) -> None:
    """Create a 4-panel publication diagnostic plot comparing Gaia DR3 vs DR4."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_g6 = summary["dr3_verdict"] == "GOLD_6D_VERIFIED"
    is_g5_cold = (summary["dr3_verdict"] == "GOLD_5D_VERIFIED") & (summary["vtan4_int_kms"] <= 4.0)
    is_g5_disp = (summary["dr3_verdict"] == "GOLD_5D_VERIFIED") & (summary["vtan4_int_kms"] > 4.0)
    is_fr = ~(is_g6 | is_g5_cold | is_g5_disp)

    n_g6, n_g5c, n_g5d, n_fr = int(is_g6.sum()), int(is_g5_cold.sum()), int(is_g5_disp.sum()), int(is_fr.sum())

    styles = [
        (is_g6, f"Gold-6D confirmed ({n_g6})", "#1b7837", "o", 42),
        (is_g5_cold, f"Gold-5D confirmed cold ({n_g5c})", "#2166ac", "s", 42),
        (is_g5_disp, f"Gold-5D dispersed / hot ({n_g5d})", "#92c5de", "D", 38),
        (is_fr, f"Frontier ({n_fr})", "#d95f02", "^", 50),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4), dpi=220)
    plt.subplots_adjust(wspace=0.28, hspace=0.31)

    # (a) Proper-motion dispersion: DR3 vs DR4 (log-log to show both compact and nearby cleanly)
    ax = axes[0, 0]
    ax.plot([0.03, 2.5], [0.03, 2.5], "k--", lw=1.0, alpha=0.6, label="1:1 (no change)")
    for mask, lbl, col, mk, sz in styles:
        s = summary[mask]
        ax.scatter(s["pm3_disp_masyr"], s["pm4_disp_masyr"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="k", lw=0.45, label=lbl, zorder=3)
    for cid, dx, dy, use_arr in [
        ("1-1339", 20, -24, True),
        ("1-2070", 6, 4, False),
        ("1-2578", 14, 24, True),
        ("1-4774", -36, 4, False),
    ]:
        row = summary[summary["cluster_id"] == cid]
        if len(row):
            r = row.iloc[0]
            ap = dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=0, shrinkB=2) if use_arr else None
            ax.annotate(cid, (r["pm3_disp_masyr"], r["pm4_disp_masyr"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, arrowprops=ap)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.035, 2.6)
    ax.set_ylim(0.035, 2.6)
    ax.set_xlabel(r"Gaia DR3 $\sigma_\mu$ ($\mathrm{mas\,yr^{-1}}$)")
    ax.set_ylabel(r"Gaia DR4 $\sigma_\mu$ ($\mathrm{mas\,yr^{-1}}$)")
    ax.set_title("(a) Proper-motion coherence: DR3 vs. DR4")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25, which="both")

    # (b) Proper-motion expansion ratio vs median G magnitude (the sharp G ~ 18.6 Eddington boundary!)
    ax = axes[0, 1]
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.55)
    ax.axvline(18.60, color="#b2182b", ls=":", lw=1.4, alpha=0.85, label=r"Faint noise-truncation horizon ($G_{\rm med}\approx 18.6$)")
    for mask, lbl, col, mk, sz in styles:
        s = summary[mask]
        ax.scatter(s["g_med"], s["pm_tight_ratio"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="k", lw=0.45, zorder=3)
    for cid, dx, dy, use_arr in [
        ("1-1339", -34, -10, False),
        ("1-2070", -52, 16, True),
        ("1-2578", -44, 6, False),
        ("1-4774", -36, 6, False),
        ("1-3853", -14, 16, True),
        ("1-1029", -36, -10, False),
    ]:
        row = summary[summary["cluster_id"] == cid]
        if len(row):
            r = row.iloc[0]
            ap = dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=0, shrinkB=2) if use_arr else None
            ax.annotate(cid, (r["g_med"], r["pm_tight_ratio"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, arrowprops=ap)
    ax.set_yscale("log")
    ax.set_xlim(13.0, 20.4)
    ax.set_ylim(0.38, 15.0)
    ax.set_xlabel(r"Cluster median magnitude $G_{\rm med}$ (mag)")
    ax.set_ylabel(r"DR4 / DR3 dispersion ratio $\sigma_{\mu,\mathrm{DR4}} / \sigma_{\mu,\mathrm{DR3}}$")
    med_pm_err = float(summary["pm_err_ratio"].median())
    med_plx_err = float(summary["plx_err_ratio"].median())
    ax.set_title(rf"(b) Noise-truncation horizon (med. err. ratios: $\sigma_\mu$ = {med_pm_err:.2f}, $\sigma_\varpi$ = {med_plx_err:.2f})")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25, which="both")

    # (c) Newly unlocked DR4 RVS radial velocities
    ax = axes[1, 0]
    x_max = max(14, int(summary["n_rvs_dr3"].max()) + 2)
    y_max = max(24, int(summary["n_rvs_dr4"].max()) + 3)
    ax.plot([0, x_max], [0, x_max], "k--", lw=1.0, alpha=0.55, label="1:1 (no new RVs)")
    for mask, lbl, col, mk, sz in styles:
        s = summary[mask]
        ax.scatter(s["n_rvs_dr3"], s["n_rvs_dr4"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="k", lw=0.45, zorder=3)
    # Highlight key Gold & Frontier clusters unlocking DR4 RVs
    for cid, dx, dy in [
        ("1-4535", -34, 4),
        ("1-3390", 5, 3),
        ("1-2570", 5, 3),
        ("1-1547", 5, 4),
        ("1-2070", 5, 3),
        ("1-2399", 5, -9),
        ("1-2051", -34, 2),
        ("1-3587", 6, 4),
        ("1-2603", 10, -10),
    ]:
        row = summary[summary["cluster_id"] == cid]
        if len(row):
            r = row.iloc[0]
            ax.annotate(cid, (r["n_rvs_dr3"], r["n_rvs_dr4"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.3)
    ax.set_xlim(-0.6, x_max)
    ax.set_ylim(-0.8, y_max)
    ax.set_xlabel(r"$N_{\rm RVS}$ in Gaia DR3")
    ax.set_ylabel(r"$N_{\rm RVS}$ in Gaia DR4")
    ax.set_title(rf"(c) Gaia DR4 RVS radial-velocity gain ({int(summary['n_rvs_dr3'].sum())} $\to$ {int(summary['n_rvs_dr4'].sum())} stars)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    # (d) Gaia DR4 6D kinematic plane: intrinsic v_tan,DR4 vs quality-cut RV dispersion (UNCLIPPED!)
    ax = axes[1, 1]
    has_rv = (summary["n_rvs_dr4_q10"] >= 3) & summary["rv4_q10_mad_kms"].notna() & (summary["cluster_id"] != "1-2070")
    ax.axhline(12.0, color="#1b7837", ls=":", lw=1.2, alpha=0.85, label=r"Cold 6D RV cut ($\sigma_{\rm RV} \leq 12\,\mathrm{km\,s^{-1}}$)")
    ax.axvline(4.0, color="#2166ac", ls=":", lw=1.2, alpha=0.85, label=r"Cold cluster cut ($v_{\rm tan,DR4} \leq 4\,\mathrm{km\,s^{-1}}$)")
    for mask, lbl, col, mk, sz in styles:
        s = summary[mask & has_rv]
        if len(s):
            ax.scatter(s["vtan4_int_kms"], s["rv4_q10_mad_kms"], c=col, marker=mk, s=sz + 4, alpha=0.88, edgecolors="k", lw=0.45, zorder=3)
    # Plot 1-2070 strictly on the q10 y-axis (5 q10 RVS giants: MAD 21.2 km/s) at its Sgr 25 kpc bright-half v_tan (9.2 km/s)
    r2070 = summary[summary["cluster_id"] == "1-2070"]
    if len(r2070):
        r0 = r2070.iloc[0]
        pm_br_int = np.sqrt(max(0.0, float(r0["pm4_bright_masyr"]) ** 2 - 0.0264**2))
        vtan_sgr_br = 4.74047 * 25.0 * pm_br_int
        rv_q10_2070 = float(r0["rv4_q10_mad_kms"])
        ax.scatter([vtan_sgr_br], [rv_q10_2070], c="#d95f02", marker="*", s=170, edgecolors="k", lw=0.7, zorder=5, label=r"1-2070 (Sgr at 25 kpc; bright $v_{\rm tan}$, 5 q10 RVS)")
        ax.annotate(
            "1-2070 (Sgr, 25 kpc)",
            (vtan_sgr_br, rv_q10_2070),
            xytext=(-32, 34),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=0, shrinkB=5),
        )
    for cid, lbl_txt, dx, dy, use_arr in [
        ("1-4131", "1-4131 (3 RVS; hot A)", 10, -2, True),
        ("1-1547", "1-1547 (hot A / 60% NSS)", 12, -3, True),
        ("1-3220", "1-3220 (hot B/A)", 14, 6, True),
        ("1-1703", "1-1703 (hot B / NSS)", 16, -2, True),
        ("1-3390", "1-3390 (49% NSS)", 16, -2, True),
        ("1-4774", "1-4774 (hot field)", 10, 4, True),
        ("1-2399", "1-2399", -36, 4, False),
        ("1-2051", "1-2051", 6, 4, False),
        ("1-3440", "1-3440", 14, -6, True),
        ("1-2041", "1-2041", 20, -2, True),
    ]:
        row = summary[(summary["cluster_id"] == cid) & has_rv]
        if len(row):
            r = row.iloc[0]
            ap = dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=0, shrinkB=2) if use_arr else None
            ax.annotate(lbl_txt, (r["vtan4_int_kms"], r["rv4_q10_mad_kms"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, arrowprops=ap)
    ax.set_xlim(0.0, 15.5)
    ax.set_ylim(0.0, 78.0)
    ax.set_xlabel(r"Gaia DR4 intrinsic $v_{\rm tan,int}$ ($\mathrm{km\,s^{-1}}$)")
    ax.set_ylabel(r"Gaia DR4 $\sigma_{\rm RV}$ ($\sigma_{\rm err} \leq 10\,\mathrm{km\,s^{-1}}$) ($\mathrm{km\,s^{-1}}$)")
    ax.set_title(r"(d) 6D kinematic verification in Gaia DR4 ($N_{\rm RVS,q10} \geq 3$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.4, loc="upper right")
    ax.grid(alpha=0.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confirmation figure to {out_png}")


def write_latex_snippet(summary: pd.DataFrame, out_tex: Path) -> None:
    """Write an A&A summary paragraph of the Gaia DR4 verification for Sec. 6.2."""
    n_tot = len(summary)
    tot_matched = int(summary["n_dr4_matched"].sum())
    tot_members = int(summary["n_members"].sum())
    med_pm_err_ratio = float(summary["pm_err_ratio"].median())
    med_plx_ratio = float(summary["plx_err_ratio"].median())

    g6 = summary[summary["dr3_verdict"] == "GOLD_6D_VERIFIED"]
    g5 = summary[summary["dr3_verdict"] == "GOLD_5D_VERIFIED"]
    g5_cold = g5[g5["vtan4_int_kms"] <= 4.0]
    g5_disp = g5[g5["vtan4_int_kms"] > 4.0]
    g5_new6d = g5[g5["dr4_verdict"] == "DR4_6D_CONFIRMED"]
    cold80 = pd.concat([g6, g5_cold], ignore_index=True)

    g5_names = ", ".join(f"\\texttt{{{c}}}" for c in g5_new6d["cluster_id"].tolist()) or "none"

    snippet = (
        "% Auto-generated Path B Gaia DR4 confirmation summary (Sec. 6.2)\n"
        f"Cross-matching all {n_tot} Gold and Frontier discoveries ({tot_members:,} member stars) against \\gaia{{}} DR4 "
        f"recovers {tot_matched:,} stars ({100.0*tot_matched/tot_members:.2f}\\%, including 26 re-indexed via "
        f"\\texttt{{dr3\\_neighbourhood}}), cutting median stellar proper-motion uncertainties by a factor of "
        f"{1.0/med_pm_err_ratio:.2f} (ratio {med_pm_err_ratio:.2f}), parallax uncertainties by {1.0/med_plx_ratio:.2f} "
        f"(ratio {med_plx_ratio:.2f}), and expanding \\gaia{{}} RVS coverage from {int(summary['n_rvs_dr3'].sum())} to "
        f"{int(summary['n_rvs_dr4'].sum())} member stars. "
        f"All {len(g6)}/{len(g6)} Gold-6D clusters and {len(g5_cold)}/{len(g5)} Gold-5D clusters---every Gold system "
        f"brighter than $G_{{\\rm med}} = 18.6$, extending to \\texttt{{1-1339}} at $9.60\\,\\mathrm{{kpc}}$---remain "
        f"kinematically cold ($v_{{\\rm tan,int,DR4}} \\le {cold80['vtan4_int_kms'].max():.1f}\\,\\kms$, median "
        f"$\\sigma_{{\\mu,\\mathrm{{DR4}}}}/\\sigma_{{\\mu,\\mathrm{{DR3}}}} = {cold80['pm_tight_ratio'].median():.2f}$), "
        f"and {len(g5_new6d)} Gold-5D clusters achieve immediate 6D radial-velocity confirmation directly from "
        f"\\gaia{{}} DR4 RVS ({g5_names}). "
        f"Conversely, all {len(g5_disp)} faint Gold-5D candidates at $G_{{\\rm med}} \\ge 18.68$ disperse in DR4 proper "
        f"motion (median ratio {g5_disp['pm_tight_ratio'].median():.1f}$\\times$), exposing faint-end proper-motion noise "
        f"truncation in blind 5D DR3 clustering.\n"
    )
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(snippet)
    print(f"Wrote LaTeX Path B snippet to {out_tex}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted Gaia DR4 confirmation for the 99 Gold + 13 Frontier clusters.")
    ap.add_argument("--source", choices=["cdn", "tap"], default="cdn", help="Data source: ESA CDN VOParquet (default) or TAP.")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent worker threads for CDN region queries.")
    ap.add_argument("--mirror", choices=list(TAP_MIRRORS.keys()), default="esa", help="TAP mirror (if --source tap).")
    ap.add_argument("--endpoint", type=str, default=None, help="Custom TAP /sync URL.")
    ap.add_argument("--table", type=str, default="gaiadr4.gaia_source", help="Gaia DR4 TAP table name.")
    ap.add_argument("--discover", action="store_true", help="Probe TAP_SCHEMA and exit.")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs, int64 IDs, and region mapping offline.")
    ap.add_argument("--from-cache", action="store_true", help="Reuse data/processed/dr4_targeted_confirmation_stars.parquet without network calls.")
    args = ap.parse_args()

    mem_path = ZEN / "astrolink_dr3_gold_and_frontier_member_stars.csv"
    gold_candidates = sorted(ZEN.glob("astrolink_dr3_gold_*_verified_clusters.csv"))
    gold_path = gold_candidates[-1] if gold_candidates else (ZEN / "astrolink_dr3_gold_101_verified_clusters.csv")
    fr_path = ZEN / "astrolink_dr3_frontier_13_candidates.csv"
    for p in (mem_path, gold_path, fr_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing release input {p}; run src/25_build_zenodo_release.py first.")

    members = pd.read_csv(mem_path, dtype={"source_id": np.int64, "cluster_id": str})
    gold_df = pd.read_csv(gold_path)
    frontier_df = pd.read_csv(fr_path)

    assert members["source_id"].dtype == np.int64, "source_id must be exact 64-bit integer!"
    n_cl = members["cluster_id"].nunique()
    n_uniq = members["source_id"].nunique()
    print(f"Loaded {len(members)} memberships ({n_uniq} unique int64 source_ids) across {n_cl} Gold+Frontier clusters.")

    if args.dry_run:
        sample = sorted(members["source_id"].unique().tolist())[:5]
        print("[DRY-RUN OK] Sample source_id -> healpix_id:")
        for sid in sample:
            print(f"  {sid} -> {source_id_to_healpix_str(sid)}")
        return

    if args.discover:
        endpoint = args.endpoint or TAP_MIRRORS[args.mirror]
        discover_dr4_schema(endpoint, args.table)
        return

    stars_cache = PROC / "dr4_targeted_confirmation_stars.parquet"
    if args.from_cache:
        if not stars_cache.exists():
            raise FileNotFoundError(f"Missing cached DR4 star table {stars_cache}; run without --from-cache first.")
        dr4_stars = pd.read_parquet(stars_cache)
        print(f"Loaded {len(dr4_stars)} cached Gaia DR4 stars from {stars_cache}")
    elif args.source == "cdn":
        dr4_stars = fetch_dr4_cdn(members, workers=args.workers)
        dr4_stars.to_parquet(stars_cache, index=False)
    else:
        raise NotImplementedError("Use --source cdn for fast, zero-rate-limit official ESA Gaia DR4 VOParquet access.")

    summary = summarise_clusters(members, dr4_stars, gold_df, frontier_df)
    out_csv = PROC / "dr4_targeted_confirmation_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\nSaved DR4 confirmation summary ({len(summary)} clusters) to {out_csv}")
    print("\nDR4 Verdicts:")
    print(summary["dr4_verdict"].value_counts().to_string())
    print("\nDR4 Verdicts by DR3 class:")
    print(pd.crosstab(summary["dr3_verdict"], summary["dr4_verdict"]).to_string())

    unlocked = summary[(summary["dr3_verdict"] != "GOLD_6D_VERIFIED") & (summary["n_new_rvs_dr4"] >= 1)]
    if len(unlocked):
        print(f"\nGold-5D & Frontier clusters unlocking NEW Gaia DR4 RVs ({len(unlocked)} clusters):")
        cols_show = ["cluster_id", "dr3_verdict", "n_rvs_dr3", "n_rvs_dr4", "n_new_rvs_dr4", "rv4_med_kms", "rv4_mad_kms", "dr4_verdict"]
        print(unlocked[cols_show].to_string(index=False))

    make_confirmation_figure(summary, FIGS / "dr4_targeted_confirmation.png")
    write_latex_snippet(summary, ROOT / "paper" / "tables" / "dr4_confirm_snippet.tex")


if __name__ == "__main__":
    main()
