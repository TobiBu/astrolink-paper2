#!/usr/bin/env python3
"""All-1,249 Spectroscopic & Known-Catalogue Cross-Match Pipeline:
1. Local download of authoritative star-cluster catalogues from CfA VizieR (1x download, exact 5D sky+PM match):
   - Hunt & Reffert 2024 (J/A+A/686/A42/clusters, 7,167 clusters with exact PM & parallax!)
   - Kharchenko+2013 MWSC (J/A+A/558/A53/catalog, 3,006 clusters)
   - Bica+2019 (J/ApJS/245/32/table1, 10,978 MW/Magellanic clusters, associations, embedded clusters)
   - Vasiliev & Baumgardt 2021 GCs (J/MNRAS/505/5978/tablea1, 170 Galactic GCs with Gaia EDR3 PMs)
2. SIMBAD TAP (CfA mirror) batched cone search across ALL 1,249 clusters for clusters, GCs, galaxies, UFDs, HII regions.
3. GALAH DR3 & DR4 (DataCentral TAP) exact 64-bit source_id cross-match across ALL non-QSO MW stars.
4. DESI DR1 (CfA VizieR V/161/zcatdr1 + I/370/spdist) across ALL ~695 clusters at Dec >= -33 deg (checkpointed!).

Outputs:
- data/processed/dr3_all1249_catalog_matches.csv
- data/processed/dr3_all1249_galah_stars.parquet
- data/processed/dr3_all1249_desi_stars.csv & dr3_all1249_desi_cluster_summary.csv
- data/processed/dr3_all1249_spec_summary.csv
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
REF_DIR = ROOT / "data" / "raw" / "ref_catalogs"
DESI_BATCH_DIR = PROC_DIR / "_desi1249_batches"
GALAH_BATCH_DIR = PROC_DIR / "_galah1249_batches"

DC_TAP = "https://datacentral.org.au/vo/tap/sync"
SIMBAD_TAP = "https://simbad.harvard.edu/simbad/sim-tap/sync"
VIZIER_ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
HDRS = {"User-Agent": "AstroLink-on-DR4/0.2 (All-1249 Cross-Match)"}
C_KMS = 299792.458


def mad_std(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    med = np.median(arr)
    return float(1.4826 * np.median(np.abs(arr - med)))


def parse_vizier_tsv(raw: str) -> pd.DataFrame:
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 4:
        return pd.DataFrame()
    hdr = [c.strip() for c in lines[0].split("\t")]
    ds = 1
    for i in range(1, min(5, len(lines))):
        if set(lines[i].replace("\t", "").strip()) <= {"-"}:
            ds = i + 1
            break
    if ds >= len(lines):
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO("\n".join(["\t".join(hdr)] + lines[ds:])), sep="\t", dtype=str, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        return df
    except Exception:
        return pd.DataFrame()


def vizier_fetch(params: dict, timeout: int = 45, retries: int = 3) -> pd.DataFrame:
    url = f"{VIZIER_ASU}?{urllib.parse.urlencode(params)}"
    for att in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
            return parse_vizier_tsv(raw)
        except Exception:
            if att == retries:
                return pd.DataFrame()
            time.sleep(1.5 * att)
    return pd.DataFrame()


def tap_csv(url: str, adql: str, timeout: int = 60, retries: int = 3) -> pd.DataFrame:
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    ).encode("utf-8")
    for att in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=payload, headers=HDRS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return pd.DataFrame()
            return pd.read_csv(io.StringIO(raw))
        except Exception:
            if att == retries:
                return pd.DataFrame()
            time.sleep(2.0 * att)
    return pd.DataFrame()


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def download_ref_catalog(name: str, source: str, out_cols: str) -> pd.DataFrame:
    cache = REF_DIR / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    print(f"  Downloading {name} ({source}) from CfA VizieR...", flush=True)
    df = vizier_fetch(
        {"-source": source, "-out.max": "unlimited", "-out": out_cols, "-out.form": "Tab-Separated-Values"},
        timeout=90,
    )
    if not df.empty:
        df.to_parquet(cache, index=False)
        print(f"    -> {len(df):,} rows cached to {cache.name}", flush=True)
    else:
        print(f"    -> WARNING: {name} returned empty!", flush=True)
    return df


def run_known_catalog_crossmatch(cl_df: pd.DataFrame) -> pd.DataFrame:
    """Download HR24, MWSC13, Bica19, VB21 once and perform exact local 5D (sky+PM) + SIMBAD TAP matching."""
    REF_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Cross-matching all 1,249 clusters against HR24, MWSC13, Bica19, VB21 & SIMBAD...", flush=True)

    hr24 = download_ref_catalog(
        "hr24", "J/A+A/686/A42/clusters", "Name,Type,RA_ICRS,DE_ICRS,r50,pmRA,pmDE,Plx,CST"
    )
    mwsc = download_ref_catalog(
        "mwsc13", "J/A+A/558/A53/catalog", "Name,Type,_RAJ2000,_DEJ2000,r2,pmRA,pmDE"
    )
    bica = download_ref_catalog(
        "bica19", "J/ApJS/245/32/table1", "Name,Type,_RAJ2000,_DEJ2000,MajAxis"
    )
    vb21 = download_ref_catalog(
        "vb21", "J/MNRAS/505/5978/tablea1", "Name,RAJ2000,DEJ2000,pmRA,pmDE"
    )

    cl_xyz = radec_to_xyz(cl_df["ra_deg"].to_numpy(dtype=float), cl_df["dec_deg"].to_numpy(dtype=float))

    def match_cat(cat: pd.DataFrame, ra_col: str, dec_col: str, name_col: str, pmra_col: str | None = None, pmdec_col: str | None = None, rad_arcmin_cap: float = 15.0):
        if cat.empty or ra_col not in cat.columns or dec_col not in cat.columns:
            return [""] * len(cl_df), [np.nan] * len(cl_df), [False] * len(cl_df)
        ra = pd.to_numeric(cat[ra_col], errors="coerce").to_numpy(dtype=float)
        dec = pd.to_numeric(cat[dec_col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(ra) & np.isfinite(dec)
        cat = cat.loc[ok].reset_index(drop=True)
        xyz = radec_to_xyz(ra[ok], dec[ok])
        tree = cKDTree(xyz)
        names_out, seps_out, pm_ok_out = [], [], []
        for i, row in cl_df.iterrows():
            r_lim = min(max(float(row["r50_arcmin"]) * 1.5, 6.0), rad_arcmin_cap)
            chord_lim = 2.0 * np.sin(np.radians(r_lim / 60.0) / 2.0)
            idxs = tree.query_ball_point(cl_xyz[i], chord_lim)
            if not idxs:
                names_out.append("")
                seps_out.append(np.nan)
                pm_ok_out.append(False)
                continue
            best_hit = None
            best_score = 1e9
            for j in idxs:
                d_chord = np.linalg.norm(xyz[j] - cl_xyz[i])
                sep_am = float(np.degrees(2.0 * np.arcsin(min(1.0, d_chord / 2.0))) * 60.0)
                pm_match = False
                if pmra_col and pmdec_col and pmra_col in cat.columns and pmdec_col in cat.columns:
                    p1 = pd.to_numeric(cat.iloc[j][pmra_col], errors="coerce")
                    p2 = pd.to_numeric(cat.iloc[j][pmdec_col], errors="coerce")
                    if pd.notna(p1) and pd.notna(p2) and pd.notna(row["pmra_med_masyr"]):
                        dpm = float(np.hypot(p1 - row["pmra_med_masyr"], p2 - row["pmdec_med_masyr"]))
                        tol = max(1.0, 3.0 * float(row["pm_disp_tot_masyr"])) if pd.notna(row["pm_disp_tot_masyr"]) else 1.5
                        pm_match = dpm <= tol
                        score = sep_am + (0.0 if pm_match else 50.0 + dpm * 5.0)
                    else:
                        score = sep_am + 20.0
                else:
                    score = sep_am
                if score < best_score:
                    best_score = score
                    nm = str(cat.iloc[j][name_col]).strip()
                    tp = str(cat.iloc[j]["Type"]).strip() if "Type" in cat.columns and pd.notna(cat.iloc[j]["Type"]) else ""
                    best_hit = (f"{nm} ({tp})" if tp else nm, round(sep_am, 2), pm_match)
            names_out.append(best_hit[0])
            seps_out.append(best_hit[1])
            pm_ok_out.append(best_hit[2])
        return names_out, seps_out, pm_ok_out

    hr_n, hr_s, hr_pm = match_cat(hr24, "RA_ICRS", "DE_ICRS", "Name", "pmRA", "pmDE", rad_arcmin_cap=20.0)
    mw_n, mw_s, mw_pm = match_cat(mwsc, "_RAJ2000", "_DEJ2000", "Name", "pmRA", "pmDE", rad_arcmin_cap=15.0)
    bi_n, bi_s, _ = match_cat(bica, "_RAJ2000", "_DEJ2000", "Name", None, None, rad_arcmin_cap=8.0)
    vb_n, vb_s, vb_pm = match_cat(vb21, "RAJ2000", "DEJ2000", "Name", "pmRA", "pmDE", rad_arcmin_cap=20.0)

    # SIMBAD TAP batched queries (incremental: reuse cached matches for previously queried clusters)
    print(f"  Querying SIMBAD TAP (CfA mirror) for {len(cl_df)} clusters...", flush=True)
    otypes = "'GlC','OpC','Cl*','ClG','G','IG','GiG','Ass','St*','SyG','HII','SFR'"
    simbad_cache = PROC_DIR / "_simbad1249_matches.parquet"
    prev_cat_csv = PROC_DIR / "dr3_all1249_catalog_matches.csv"
    sim_map = {}
    queried_sim_cids: set[str] = set()
    if simbad_cache.exists():
        sim_map = pd.read_parquet(simbad_cache).set_index("cluster_id").to_dict(orient="index")
        if prev_cat_csv.exists():
            queried_sim_cids = set(pd.read_csv(prev_cat_csv, usecols=["cluster_id"])["cluster_id"].astype(str).str.strip())
        else:
            queried_sim_cids = set(sim_map.keys())
    todo_sim = cl_df[~cl_df["cluster_id"].isin(queried_sim_cids)]
    if len(todo_sim) > 0:
        print(f"    -> Incremental SIMBAD query: {len(queried_sim_cids)} cached, {len(todo_sim)} new clusters", flush=True)
        cl_records = todo_sim[["cluster_id", "ra_deg", "dec_deg", "r50_arcmin"]].to_dict(orient="records")
        batches = [cl_records[i : i + 30] for i in range(0, len(cl_records), 30)]

        def query_simbad_batch(batch: list[dict]) -> dict[str, dict]:
            conds = []
            for r in batch:
                rad_deg = min(max(float(r["r50_arcmin"]), 4.0), 12.0) / 60.0
                conds.append(f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {r['ra_deg']:.4f}, {r['dec_deg']:.4f}, {rad_deg:.4f})) = 1")
            q = f"SELECT main_id, otype, ra, dec FROM basic WHERE otype IN ({otypes}) AND (" + " OR ".join(conds) + ")"
            df = tap_csv(SIMBAD_TAP, q, timeout=60)
            out = {}
            if df.empty:
                return out
            sra = pd.to_numeric(df["ra"], errors="coerce").to_numpy(dtype=float)
            sdec = pd.to_numeric(df["dec"], errors="coerce").to_numpy(dtype=float)
            for r in batch:
                rad_am = min(max(float(r["r50_arcmin"]), 4.0), 12.0)
                r1, d1 = np.radians(r["ra_deg"]), np.radians(r["dec_deg"])
                r2, d2 = np.radians(sra), np.radians(sdec)
                a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
                seps = np.degrees(2 * np.arcsin(np.clip(np.sqrt(a), 0, 1))) * 60.0
                hits = np.where(seps <= rad_am)[0]
                if len(hits):
                    prio = {"GlC": 0, "OpC": 1, "Cl*": 2, "Ass": 3, "G": 4, "GiG": 5, "IG": 5, "HII": 6, "SFR": 6, "St*": 7, "ClG": 8, "SyG": 8}
                    hits_sorted = sorted(hits, key=lambda k: (prio.get(str(df.iloc[k]["otype"]).strip(), 9), seps[k]))
                    best = hits_sorted[0]
                    out[r["cluster_id"]] = {
                        "simbad_id": str(df.iloc[best]["main_id"]).strip(),
                        "simbad_otype": str(df.iloc[best]["otype"]).strip(),
                        "simbad_sep_arcmin": round(float(seps[best]), 2),
                        "simbad_n_hits": int(len(hits)),
                    }
            return out

        with ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(query_simbad_batch, batches):
                sim_map.update(res)
        sim_df_save = pd.DataFrame([{"cluster_id": k, **v} for k, v in sim_map.items()]) if sim_map else pd.DataFrame(columns=["cluster_id", "simbad_id", "simbad_otype", "simbad_sep_arcmin", "simbad_n_hits"])
        sim_df_save.to_parquet(simbad_cache, index=False)
        print(f"    -> SIMBAD matches found for {len(sim_map)} / {len(cl_df)} clusters", flush=True)

    out = pd.DataFrame(
        {
            "cluster_id": cl_df["cluster_id"].values,
            "hr24_match": hr_n,
            "hr24_sep_arcmin": hr_s,
            "hr24_pm_match": hr_pm,
            "mwsc_match": mw_n,
            "mwsc_sep_arcmin": mw_s,
            "mwsc_pm_match": mw_pm,
            "bica19_match": bi_n,
            "bica19_sep_arcmin": bi_s,
            "vb21_match": vb_n,
            "vb21_sep_arcmin": vb_s,
            "vb21_pm_match": vb_pm,
            "simbad_id": [sim_map.get(c, {}).get("simbad_id", "") for c in cl_df["cluster_id"]],
            "simbad_otype": [sim_map.get(c, {}).get("simbad_otype", "") for c in cl_df["cluster_id"]],
            "simbad_sep_arcmin": [sim_map.get(c, {}).get("simbad_sep_arcmin", np.nan) for c in cl_df["cluster_id"]],
            "simbad_n_hits": [sim_map.get(c, {}).get("simbad_n_hits", 0) for c in cl_df["cluster_id"]],
        }
    )
    out.to_csv(PROC_DIR / "dr3_all1249_catalog_matches.csv", index=False)
    print(
        f"  Catalog hits: HR24 PM-matched={int(out['hr24_pm_match'].sum())}, "
        f"MWSC PM-matched={int(out['mwsc_pm_match'].sum())}, "
        f"VB21 PM-matched={int(out['vb21_pm_match'].sum())}, "
        f"Bica19 (<8')={int((out['bica19_match']!='').sum())}, "
        f"SIMBAD={int((out['simbad_id']!='').sum())}",
        flush=True,
    )
    return out


def run_galah_all(mem_mw: pd.DataFrame) -> pd.DataFrame:
    GALAH_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    galah_out = PROC_DIR / "dr3_all1249_galah_stars.parquet"
    prev_cat_csv = PROC_DIR / "dr3_all1249_catalog_matches.csv"
    existing_galah = pd.read_parquet(galah_out) if galah_out.exists() else pd.DataFrame(columns=["source_id"])

    # Determine which clusters' stars were already queried in previous GALAH run
    galah_done_marker = PROC_DIR / "_galah_queried_sids.parquet"
    if galah_done_marker.exists():
        done_sids = set(pd.read_parquet(galah_done_marker)["source_id"].astype("int64").tolist())
    elif galah_out.exists() and (PROC_DIR / "_gaia1249_batches").exists():
        # All original 1,249-cluster stars were queried during the initial all-1249 GALAH run
        orig_parts = [pd.read_parquet(p, columns=["source_id"]) for p in sorted((PROC_DIR / "_gaia1249_batches").glob("batch_*.parquet"))]
        done_sids = set(pd.concat(orig_parts, ignore_index=True)["source_id"].astype("int64").tolist()) if orig_parts else set()
    else:
        done_sids = set()

    all_sids = sorted(mem_mw["source_id"].unique().tolist())
    todo_sids = sorted(set(all_sids) - done_sids)
    print(f"2. Cross-matching MW stars against GALAH DR3 & DR4 (DataCentral TAP): {len(done_sids):,} cached, {len(todo_sids):,} new stars...", flush=True)

    if todo_sids:
        bdir = PROC_DIR / "_galah_incr_batches" if len(done_sids) else GALAH_BATCH_DIR
        bdir.mkdir(parents=True, exist_ok=True)
        chunks = [(i, todo_sids[i * 1500 : (i + 1) * 1500]) for i in range((len(todo_sids) + 1499) // 1500)]

        def fetch_galah(idx: int, sids: list[int]) -> int:
            out = bdir / f"galah_{idx:04d}.parquet"
            if out.exists():
                return len(pd.read_parquet(out))
            id_s = ",".join(map(str, sids))
            q4 = (
                "SELECT gaiadr3_source_id AS source_id, rv_comp_1 AS g4_rv, teff AS g4_teff, logg AS g4_logg, "
                "fe_h AS g4_feh, flag_sp AS g4_flag_sp, flag_fe_h AS g4_flag_feh "
                f"FROM galah_dr4.mainstartable WHERE gaiadr3_source_id IN ({id_s})"
            )
            p4 = tap_csv(DC_TAP, q4, timeout=50)
            q3 = (
                "SELECT source_id, rv_galah AS g3_rv, fe_h AS g3_feh, alpha_fe AS g3_afe, "
                "flag_sp AS g3_flag_sp, flag_fe_h AS g3_flag_feh "
                f"FROM galah_dr3.main_star WHERE source_id IN ({id_s})"
            )
            p3 = tap_csv(DC_TAP, q3, timeout=50)
            if not p4.empty:
                p4["source_id"] = p4["source_id"].astype("int64")
            if not p3.empty:
                p3["source_id"] = p3["source_id"].astype("int64")
            if not p4.empty and not p3.empty:
                df = p4.merge(p3, on="source_id", how="outer")
            elif not p4.empty:
                df = p4
            elif not p3.empty:
                df = p3
            else:
                df = pd.DataFrame(columns=["source_id"])
            df.to_parquet(out, index=False)
            return len(df)

        done = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_galah, i, s) for i, s in chunks]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 5 == 0 or done == len(chunks):
                    print(f"  GALAH progress: {done}/{len(chunks)} batches", flush=True)

        parts = [pd.read_parquet(bdir / f"galah_{i:04d}.parquet") for i, _ in chunks]
        non_empty = [p for p in parts if not p.empty]
        new_galah = pd.concat(non_empty, ignore_index=True).drop_duplicates("source_id") if non_empty else pd.DataFrame(columns=["source_id"])
        galah_df = pd.concat([d for d in (existing_galah, new_galah) if not d.empty], ignore_index=True).drop_duplicates("source_id") if (not existing_galah.empty or not new_galah.empty) else pd.DataFrame(columns=["source_id"])
        pd.DataFrame({"source_id": sorted(done_sids | set(todo_sids))}).to_parquet(galah_done_marker, index=False)
    else:
        galah_df = existing_galah

    galah_df.to_parquet(galah_out, index=False)
    print(f"  Total GALAH DR3/DR4 matched stars across all clusters: {len(galah_df)}", flush=True)
    return galah_df


def sky_match_nearest(c_stars: pd.DataFrame, cat_df: pd.DataFrame, ra_col: str, dec_col: str, max_arcsec: float = 1.5) -> pd.DataFrame:
    if cat_df.empty or ra_col not in cat_df.columns or dec_col not in cat_df.columns:
        return pd.DataFrame()
    cra = pd.to_numeric(cat_df[ra_col], errors="coerce").to_numpy(dtype=float)
    cdec = pd.to_numeric(cat_df[dec_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(cra) & np.isfinite(cdec)
    cat_df = cat_df.loc[ok].reset_index(drop=True)
    if cat_df.empty:
        return pd.DataFrame()
    c_xyz = radec_to_xyz(cra[ok], cdec[ok])
    s_xyz = radec_to_xyz(c_stars["ra"].to_numpy(dtype=float), c_stars["dec"].to_numpy(dtype=float))
    tree = cKDTree(c_xyz)
    chord_lim = 2.0 * np.sin(np.radians(max_arcsec / 3600.0) / 2.0)
    dists, idxs = tree.query(s_xyz, k=1, distance_upper_bound=chord_lim)
    rows = []
    for i, (d, j) in enumerate(zip(dists, idxs)):
        if np.isfinite(d) and j < len(cat_df):
            rec = cat_df.iloc[int(j)].to_dict()
            rec["cluster_id"] = str(c_stars.iloc[i]["cluster_id"])
            rec["source_id"] = int(c_stars.iloc[i]["source_id"])
            rows.append(rec)
    return pd.DataFrame(rows)


def run_desi_all(cl_df: pd.DataFrame, mem_gaia: pd.DataFrame) -> pd.DataFrame:
    DESI_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    in_desi = cl_df[cl_df["dec_deg"] >= -33.0].copy()
    print(f"3. Cross-matching ALL {len(in_desi)} clusters at Dec >= -33° against DESI DR1 (V/161/zcatdr1 + I/370/spdist)...", flush=True)

    # Pre-group stars by cluster_id for fast lookup
    stars_by_cid = {
        cid: grp[["cluster_id", "source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp"]].dropna(subset=["ra", "dec"]).reset_index(drop=True)
        for cid, grp in mem_gaia[mem_gaia["cluster_id"].isin(set(in_desi["cluster_id"]))].groupby("cluster_id")
    }
    zcat_cols = "TargetID,RAICRS,DEICRS,z,e_z,ZWARN,OType,SubType,ZCAT_PRIM"
    spdist_cols = "TargetID,GaiaDR3,fGood,Teff-cor,logg-cor,Gmag-dered,Mag-50"

    def query_one_desi(row: dict) -> int:
        cid = row["cluster_id"]
        safe_cid = cid.replace("/", "_")
        out = DESI_BATCH_DIR / f"desi_{safe_cid}.parquet"
        if out.exists():
            return len(pd.read_parquet(out))
        c_stars = stars_by_cid.get(cid)
        if c_stars is None or c_stars.empty:
            pd.DataFrame().to_parquet(out, index=False)
            return 0
        ra0, dec0 = float(row["ra_deg"]), float(row["dec_deg"])
        rad = float(np.clip(float(row["rmax_arcmin"]) + 1.5, 6.0, 90.0))

        zcat = vizier_fetch(
            {"-source": "V/161/zcatdr1", "-c": f"{ra0:.5f} {dec0:+.5f}", "-c.rm": f"{rad:.2f}", "-out.max": "20000", "-out": zcat_cols, "-out.form": "Tab-Separated-Values"},
            timeout=35,
        )
        if not zcat.empty and "ZCAT_PRIM" in zcat.columns:
            zcat = zcat.sort_values("ZCAT_PRIM", ascending=False)
        m_z = sky_match_nearest(c_stars, zcat, "RAICRS", "DEICRS", max_arcsec=1.5)

        spd = vizier_fetch(
            {"-source": "I/370/spdist", "-c": f"{ra0:.5f} {dec0:+.5f}", "-c.rm": f"{rad:.2f}", "-out.max": "20000", "-out": spdist_cols, "-out.form": "Tab-Separated-Values"},
            timeout=35,
        )
        m_sp = pd.DataFrame()
        if not spd.empty and "GaiaDR3" in spd.columns:
            spd["GaiaDR3_c"] = spd["GaiaDR3"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            tmp = c_stars[["cluster_id", "source_id"]].copy()
            tmp["sid_s"] = tmp["source_id"].astype(str)
            m_sp = tmp.merge(spd, left_on="sid_s", right_on="GaiaDR3_c", how="inner").drop(columns=["sid_s", "GaiaDR3_c"]).drop_duplicates(["cluster_id", "source_id"])

        if not m_z.empty and not m_sp.empty:
            keep_sp = [c for c in ["cluster_id", "source_id", "fGood", "Teff-cor", "logg-cor", "Gmag-dered", "Mag-50"] if c in m_sp.columns]
            df = m_z.merge(m_sp[keep_sp], on=["cluster_id", "source_id"], how="outer")
        elif not m_z.empty:
            df = m_z
        elif not m_sp.empty:
            df = m_sp
        else:
            df = pd.DataFrame()

        if not df.empty:
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].where(df[col].isna(), df[col].astype(str))
        df.to_parquet(out, index=False)
        return len(df)

    recs = in_desi[["cluster_id", "ra_deg", "dec_deg", "rmax_arcmin"]].to_dict(orient="records")
    done, total_hits = 0, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(query_one_desi, r) for r in recs]
        for fut in as_completed(futs):
            total_hits += fut.result()
            done += 1
            if done % 100 == 0 or done == len(recs):
                print(f"  DESI DR1 progress: {done}/{len(recs)} clusters ({total_hits} total object hits so far)", flush=True)

    parts = []
    for r in recs:
        p = DESI_BATCH_DIR / f"desi_{r['cluster_id'].replace('/', '_')}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            if not d.empty:
                parts.append(d)
    desi_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not desi_df.empty:
        for col in ["z", "e_z", "ZWARN", "Teff-cor", "logg-cor", "Gmag-dered", "Mag-50"]:
            if col in desi_df.columns:
                desi_df[col] = pd.to_numeric(desi_df[col], errors="coerce")
        desi_df["OType"] = desi_df.get("OType", pd.Series("", index=desi_df.index)).fillna("").astype(str).str.strip()
        desi_df["desi_rv_kms"] = np.where(desi_df["OType"] == "STAR", desi_df["z"] * C_KMS, np.nan)
        dm_sp = desi_df.get("Gmag-dered", np.nan) - desi_df.get("Mag-50", np.nan)
        desi_df["desi_dist_kpc"] = np.where(pd.notna(dm_sp) & (dm_sp > 0) & (dm_sp < 22), 10 ** ((dm_sp + 5.0) / 5.0) / 1000.0, np.nan)
        desi_df.to_csv(PROC_DIR / "dr3_all1249_desi_stars.csv", index=False)
    print(f"  Total DESI DR1 matches across all {len(in_desi)} clusters: {len(desi_df)} rows", flush=True)
    return desi_df


def main() -> None:
    cl_df = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_cluster_stats.parquet")
    cl_df["cluster_id"] = cl_df["cluster_id"].astype(str).str.strip()
    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    gaia_stars = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_stars.parquet")
    gaia_stars["source_id"] = gaia_stars["source_id"].astype("int64")
    mem_gaia = mem.merge(gaia_stars[["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp"]], on="source_id", how="left")

    # 1. Known star cluster catalogues (HR24, MWSC13, Bica19, VB21) + SIMBAD TAP
    cat_df = run_known_catalog_crossmatch(cl_df)

    # 2. GALAH DR3 & DR4 on non-extragalactic MW stars
    eg_cids = set(cl_df[(cl_df["frac_qso"] >= 0.40) | (cl_df["frac_gal"] >= 0.40)]["cluster_id"])
    mem_mw = mem[~mem["cluster_id"].isin(eg_cids)]
    galah_df = run_galah_all(mem_mw)

    # 3. DESI DR1 across ALL clusters with Dec >= -33 deg (including extragalactic!)
    desi_df = run_desi_all(cl_df, mem_gaia)

    # 4. Build unified per-cluster spectroscopic summary (Gaia RVS/GSP-Spec + GALAH DR3/DR4 + DESI DR1)
    print("4. Aggregating unified all-1,249 spectroscopic summary...", flush=True)
    galah_by_sid = galah_df.set_index("source_id") if not galah_df.empty else pd.DataFrame()
    desi_by_cid = {cid: grp for cid, grp in desi_df.groupby("cluster_id")} if not desi_df.empty else {}
    mem_full = mem.merge(
        gaia_stars[["source_id", "radial_velocity", "radial_velocity_error", "teff_gspspec", "mh_gspspec", "alphafe_gspspec", "flags_gspspec"]],
        on="source_id",
        how="left",
    )
    if not galah_df.empty:
        mem_full = mem_full.merge(galah_df, on="source_id", how="left")

    spec_rows = []
    for cid, grp in mem_full.groupby("cluster_id"):
        # Collect per-star best RV & clean [Fe/H] from Gaia RVS/GSP-Spec + GALAH + DESI
        star_rv_map: dict[int, tuple[float, bool]] = {}
        star_feh_map: dict[int, float] = {}

        n_g3 = int(grp["g3_rv"].notna().sum()) if "g3_rv" in grp.columns else 0
        n_g4 = int(grp["g4_rv"].notna().sum()) if "g4_rv" in grp.columns else 0

        for _, sr in grp.iterrows():
            sid = int(sr["source_id"])
            # RV priority: GALAH4 > GALAH3 > Gaia RVS
            for col in ("g4_rv", "g3_rv", "radial_velocity"):
                if col in grp.columns and pd.notna(sr.get(col)) and abs(float(sr[col])) < 1000:
                    hiq = True
                    if col == "radial_velocity":
                        rve = sr.get("radial_velocity_error")
                        hiq = pd.isna(rve) or float(rve) <= 10.0
                    star_rv_map[sid] = (float(sr[col]), hiq)
                    break
            # Clean [Fe/H]: GALAH4 (flag_sp=0, flag_feh=0) > GALAH3 (flag_sp=0, flag_feh=0) > Gaia GSP-Spec (3500<=Teff<=7000, flags[0:6]<=1)
            feh = None
            if "g4_feh" in grp.columns and pd.notna(sr.get("g4_feh")):
                if (pd.isna(sr.get("g4_flag_sp")) or sr["g4_flag_sp"] == 0) and (pd.isna(sr.get("g4_flag_feh")) or sr["g4_flag_feh"] == 0):
                    feh = float(sr["g4_feh"])
            if feh is None and "g3_feh" in grp.columns and pd.notna(sr.get("g3_feh")):
                if (pd.isna(sr.get("g3_flag_sp")) or sr["g3_flag_sp"] == 0) and (pd.isna(sr.get("g3_flag_feh")) or sr["g3_flag_feh"] == 0):
                    feh = float(sr["g3_feh"])
            if feh is None and pd.notna(sr.get("mh_gspspec")):
                teff = sr.get("teff_gspspec")
                flg = str(sr.get("flags_gspspec", "")).strip()
                if pd.notna(teff) and 3500 <= float(teff) <= 7000 and len(flg) >= 6 and all(c in ("0", "1") for c in flg[:6]):
                    feh = float(sr["mh_gspspec"])
            if feh is not None and -4.5 < feh < 1.5:
                star_feh_map[sid] = feh

        # Add DESI DR1 hits
        d_grp = desi_by_cid.get(cid)
        n_desi_star = n_desi_qso = n_desi_gal = 0
        desi_dist_med = np.nan
        if d_grp is not None and not d_grp.empty:
            st = d_grp[(d_grp["OType"] == "STAR") & (d_grp["ZWARN"].isna() | (d_grp["ZWARN"] == 0))]
            n_desi_star = len(st)
            n_desi_qso = int((d_grp["OType"] == "QSO").sum())
            n_desi_gal = int((d_grp["OType"] == "GALAXY").sum())
            for _, dr in st.iterrows():
                if pd.notna(dr.get("desi_rv_kms")) and abs(float(dr["desi_rv_kms"])) < 1000:
                    sid = int(dr["source_id"])
                    if sid not in star_rv_map:
                        star_rv_map[sid] = (float(dr["desi_rv_kms"]), True)
            dd = st["desi_dist_kpc"].dropna().to_numpy(dtype=float)
            if len(dd):
                desi_dist_med = round(float(np.median(dd)), 2)

        all_rvs = [v for v, _ in star_rv_map.values()]
        hiq_rvs = [v for v, ok in star_rv_map.values() if ok]
        rv_use = hiq_rvs if len(hiq_rvs) >= 3 else all_rvs
        fehs = list(star_feh_map.values())

        spec_rows.append(
            {
                "cluster_id": cid,
                "n_spec_rv": len(all_rvs),
                "spec_rv_med": round(float(np.median(rv_use)), 1) if rv_use else np.nan,
                "spec_rv_mad": round(mad_std(np.array(rv_use)), 1) if len(rv_use) >= 2 else np.nan,
                "n_spec_feh_clean": len(fehs),
                "spec_feh_med": round(float(np.median(fehs)), 2) if fehs else np.nan,
                "spec_feh_mad": round(mad_std(np.array(fehs)), 2) if len(fehs) >= 2 else np.nan,
                "n_galah3": n_g3,
                "n_galah4": n_g4,
                "n_desi_star": n_desi_star,
                "n_desi_qso": n_desi_qso,
                "n_desi_gal": n_desi_gal,
                "desi_dist_kpc_med": desi_dist_med,
            }
        )

    spec_df = pd.DataFrame(spec_rows)
    spec_df.to_csv(PROC_DIR / "dr3_all1249_spec_summary.csv", index=False)
    print("\n=== ALL-1249 SPECTROSCOPIC & DESI SUMMARY ===", flush=True)
    print(f"Clusters with >=1 spec RV (Gaia+GALAH+DESI): {int((spec_df['n_spec_rv']>=1).sum())}")
    print(f"Clusters with >=3 spec RVs: {int((spec_df['n_spec_rv']>=3).sum())}")
    print(f"Clusters with >=5 spec RVs & MAD <= 6 km/s: {int(((spec_df['n_spec_rv']>=5)&(spec_df['spec_rv_mad']<=6.0)).sum())}")
    print(f"Clusters with >=3 spec RVs & MAD > 35 km/s (hot field): {int(((spec_df['n_spec_rv']>=3)&(spec_df['spec_rv_mad']>35.0)).sum())}")
    print(f"Clusters with clean spec [Fe/H]: {int((spec_df['n_spec_feh_clean']>=1).sum())}")
    print(f"Clusters with DESI stars: {int((spec_df['n_desi_star']>=1).sum())} | DESI QSO/Gal: {int(((spec_df['n_desi_qso']+spec_df['n_desi_gal'])>=1).sum())}")


if __name__ == "__main__":
    main()
