#!/usr/bin/env python3
"""Bulk-fetch exact Gaia DR3 astrometry, photometry, DSC extragalactic flags, RVS RVs,
and GSP-Spec/FLAME astrophysical parameters for ALL 1,249 strict unknown AstroLink DR3 clusters
(112,337 unique Gaia DR3 source_ids) via Heidelberg ARI TAP.

Checkpoints every batch under data/processed/_gaia1249_batches/ so runs are 100% resumable.

Outputs:
- data/processed/dr3_all1249_gaia_stars.parquet (112,337 unique stars)
- data/processed/dr3_all1249_gaia_cluster_stats.parquet & .csv (1,249 clusters)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
BATCH_DIR = PROC_DIR / "_gaia1249_batches"
AP_BATCH_DIR = PROC_DIR / "_gaia1249_ap_batches"

ARI_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
GAIA_SOURCE_TABLE = "gaia_dr3_source"
GAIA_AP_TABLE = "gaia_dr3_astrophys_param"
HDRS = {"User-Agent": "AstroLink-on-DR4/0.3 (All-1409 Bulk Gaia DR3 Fetch)"}


def mad_std(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    med = np.median(arr)
    return float(1.4826 * np.median(np.abs(arr - med)))


def tap_csv(adql: str, timeout: int = 90, retries: int = 4) -> pd.DataFrame:
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    ).encode("utf-8")
    for att in range(1, retries + 1):
        try:
            req = urllib.request.Request(ARI_TAP, data=payload, headers=HDRS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return pd.DataFrame()
            return pd.read_csv(io.StringIO(raw), dtype={"flags_gspspec": str})
        except Exception as exc:
            if att == retries:
                raise RuntimeError(f"ARI TAP failed after {retries} tries: {exc}") from exc
            time.sleep(2.0 * att)
    return pd.DataFrame()


def fetch_gaia_batch(batch_idx: int, sids: list[int]) -> tuple[int, int]:
    out = BATCH_DIR / f"batch_{batch_idx:04d}.parquet"
    if out.exists():
        return batch_idx, len(pd.read_parquet(out))
    id_str = ",".join(map(str, sids))
    q = (
        "SELECT source_id, ra, dec, l, b, parallax, parallax_error, pmra, pmra_error, "
        "pmdec, pmdec_error, ruwe, phot_g_mean_mag, bp_rp, "
        "radial_velocity, radial_velocity_error, rv_nb_transits, "
        "in_qso_candidates, in_galaxy_candidates, "
        "classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_star "
        f"FROM gaiadr3.gaia_source WHERE source_id IN ({id_str})"
    )
    df = tap_csv(q, timeout=90)
    if not df.empty:
        df["source_id"] = df["source_id"].astype("int64")
        for bcol in ["in_qso_candidates", "in_galaxy_candidates"]:
            if bcol in df.columns:
                df[bcol] = df[bcol].astype(str).str.lower().isin(["true", "1", "t"])
    df.to_parquet(out, index=False)
    return batch_idx, len(df)


def fetch_ap_batch(batch_idx: int, sids: list[int]) -> tuple[int, int]:
    out = AP_BATCH_DIR / f"ap_{batch_idx:04d}.parquet"
    if out.exists():
        return batch_idx, len(pd.read_parquet(out))
    id_str = ",".join(map(str, sids))
    q = (
        "SELECT source_id, teff_gspspec, logg_gspspec, mh_gspspec, alphafe_gspspec, "
        "flags_gspspec, age_flame, mass_flame "
        f"FROM gaiadr3.astrophysical_parameters WHERE source_id IN ({id_str}) "
        "AND (mh_gspspec IS NOT NULL OR age_flame IS NOT NULL)"
    )
    df = tap_csv(q, timeout=90)
    if not df.empty:
        df["source_id"] = df["source_id"].astype("int64")
        if "flags_gspspec" in df.columns:
            df["flags_gspspec"] = df["flags_gspspec"].where(df["flags_gspspec"].isna(), df["flags_gspspec"].astype(str))
    df.to_parquet(out, index=False)
    return batch_idx, len(df)


def circular_mean_deg(lon_deg: np.ndarray) -> float:
    rad = np.radians(lon_deg)
    ang = np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
    return float(ang % 360.0)


def angular_sep_arcmin(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.radians(ra1), np.radians(dec1)
    r2, d2 = np.radians(ra2), np.radians(dec2)
    a = np.sin((d2 - d1) / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2.0) ** 2
    return np.degrees(2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))) * 60.0


def main() -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    AP_BATCH_DIR.mkdir(parents=True, exist_ok=True)

    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    unique_sids = sorted(mem["source_id"].unique().tolist())
    n_cl_tot = mem["cluster_id"].nunique()
    print(f"All-unknown pool: {n_cl_tot} clusters, {len(mem):,} memberships, {len(unique_sids):,} unique Gaia DR3 stars", flush=True)

    stars_out = PROC_DIR / "dr3_all1249_gaia_stars.parquet"
    existing_gaia = pd.DataFrame()
    if stars_out.exists():
        existing_gaia = pd.read_parquet(stars_out)
        existing_gaia["source_id"] = existing_gaia["source_id"].astype("int64")
        cached_sids = set(existing_gaia["source_id"].tolist())
        missing_sids = sorted(set(unique_sids) - cached_sids)
        print(f"Incremental Gaia fetch: {len(cached_sids):,} stars cached; {len(missing_sids):,} new stars to fetch.", flush=True)
    else:
        missing_sids = unique_sids

    if missing_sids:
        incr_batch_dir = PROC_DIR / "_gaia_incr_batches" if len(existing_gaia) else BATCH_DIR
        incr_ap_dir = PROC_DIR / "_gaia_incr_ap_batches" if len(existing_gaia) else AP_BATCH_DIR
        incr_batch_dir.mkdir(parents=True, exist_ok=True)
        incr_ap_dir.mkdir(parents=True, exist_ok=True)

        # -------------------------------------------------------------------------
        # Step 1: Bulk fetch gaiadr3.gaia_source in chunks of 1,500 (6 parallel threads)
        # -------------------------------------------------------------------------
        chunk_size = 1000
        chunks = [(i, missing_sids[i * chunk_size : (i + 1) * chunk_size]) for i in range((len(missing_sids) + chunk_size - 1) // chunk_size)]
        print(f"Step 1: Fetching {GAIA_SOURCE_TABLE} for {len(missing_sids):,} stars in {len(chunks)} batches (4 threads)...", flush=True)

        def _fetch_g(bidx: int, sids: list[int]) -> tuple[int, int]:
            out = incr_batch_dir / f"batch_{bidx:04d}.parquet"
            if out.exists():
                return bidx, len(pd.read_parquet(out))
            id_str = ",".join(map(str, sids))
            q = (
                "SELECT source_id, ra, dec, l, b, parallax, parallax_error, pmra, pmra_error, "
                "pmdec, pmdec_error, ruwe, phot_g_mean_mag, bp_rp, "
                "radial_velocity, radial_velocity_error, rv_nb_transits, "
                "in_qso_candidates, in_galaxy_candidates, "
                "classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_star "
                f"FROM {GAIA_SOURCE_TABLE} WHERE source_id IN ({id_str})"
            )
            df = tap_csv(q, timeout=90)
            if not df.empty:
                df["source_id"] = df["source_id"].astype("int64")
                for bcol in ["in_qso_candidates", "in_galaxy_candidates"]:
                    if bcol in df.columns:
                        df[bcol] = df[bcol].astype(str).str.lower().isin(["true", "1", "t"])
            df.to_parquet(out, index=False)
            return bidx, len(df)

        done = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_fetch_g, idx, sids) for idx, sids in chunks]
            for fut in as_completed(futs):
                bidx, n = fut.result()
                done += 1
                if done % 3 == 0 or done == len(chunks):
                    print(f"  gaia_source progress: {done}/{len(chunks)} batches (last batch #{bidx}: {n} rows)", flush=True)

        parts = [pd.read_parquet(incr_batch_dir / f"batch_{idx:04d}.parquet") for idx, _ in chunks]
        new_gaia_df = pd.concat(parts, ignore_index=True).drop_duplicates("source_id")
        print(f"Fetched {len(new_gaia_df):,} / {len(missing_sids):,} new unique Gaia DR3 stars!", flush=True)

        # -------------------------------------------------------------------------
        # Step 2: Fetch astrophysical_parameters for bright/RVS subset
        # -------------------------------------------------------------------------
        ap_mask = new_gaia_df["radial_velocity"].notna() | (new_gaia_df["phot_g_mean_mag"] < 15.6)
        ap_sids = sorted(new_gaia_df.loc[ap_mask, "source_id"].unique().tolist())
        ap_chunks = [(i, ap_sids[i * 1000 : (i + 1) * 1000]) for i in range((len(ap_sids) + 999) // 1000)]
        print(f"Step 2: Fetching {GAIA_AP_TABLE} for {len(ap_sids):,} bright/RVS stars in {len(ap_chunks)} batches...", flush=True)

        def _fetch_ap(bidx: int, sids: list[int]) -> tuple[int, int]:
            out = incr_ap_dir / f"ap_{bidx:04d}.parquet"
            if out.exists():
                return bidx, len(pd.read_parquet(out))
            id_str = ",".join(map(str, sids))
            q = (
                "SELECT source_id, teff_gspspec, logg_gspspec, mh_gspspec, alphafe_gspspec, "
                "flags_gspspec, age_flame, mass_flame "
                f"FROM {GAIA_AP_TABLE} WHERE source_id IN ({id_str}) "
                "AND (mh_gspspec IS NOT NULL OR age_flame IS NOT NULL)"
            )
            df = tap_csv(q, timeout=90)
            if not df.empty:
                df["source_id"] = df["source_id"].astype("int64")
                if "flags_gspspec" in df.columns:
                    df["flags_gspspec"] = df["flags_gspspec"].where(df["flags_gspspec"].isna(), df["flags_gspspec"].astype(str))
            df.to_parquet(out, index=False)
            return bidx, len(df)

        done_ap = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_fetch_ap, idx, sids) for idx, sids in ap_chunks]
            for fut in as_completed(futs):
                fut.result()
                done_ap += 1
                if done_ap % 5 == 0 or done_ap == len(ap_chunks):
                    print(f"  astrophysical_parameters progress: {done_ap}/{len(ap_chunks)} batches", flush=True)

        ap_parts = [pd.read_parquet(incr_ap_dir / f"ap_{idx:04d}.parquet") for idx, _ in ap_chunks]
        ap_df = pd.concat([p for p in ap_parts if not p.empty], ignore_index=True).drop_duplicates("source_id") if ap_parts else pd.DataFrame()
        print(f"Fetched {len(ap_df):,} new GSP-Spec/FLAME rows.", flush=True)

        if not ap_df.empty:
            new_gaia_df = new_gaia_df.merge(ap_df, on="source_id", how="left")
        for col in new_gaia_df.columns:
            if new_gaia_df[col].dtype == object:
                new_gaia_df[col] = new_gaia_df[col].where(new_gaia_df[col].isna(), new_gaia_df[col].astype(str))

        if len(existing_gaia):
            gaia_df = pd.concat([existing_gaia, new_gaia_df], ignore_index=True).drop_duplicates("source_id")
        else:
            gaia_df = new_gaia_df
    else:
        gaia_df = existing_gaia.copy()
        print("All unique Gaia DR3 stars already present in cache!", flush=True)

    gaia_df = gaia_df[gaia_df["source_id"].isin(set(unique_sids))].reset_index(drop=True)
    gaia_df.to_parquet(stars_out, index=False)
    print(f"Saved {len(gaia_df):,} unique Gaia DR3 stars -> {stars_out}", flush=True)

    # -------------------------------------------------------------------------
    # Step 3: Aggregate per-cluster astrometric, photometric, DSC & Gaia spec stats for ALL 1,249 clusters
    # -------------------------------------------------------------------------
    print("Step 3: Computing per-cluster Gaia DR3 summary statistics across all 1,249 clusters...", flush=True)
    full = mem.merge(gaia_df, on="source_id", how="left")

    rows = []
    for cid, g in full.groupby("cluster_id"):
        n_tot = len(g)
        ra_v = g["ra"].dropna().to_numpy(dtype=float)
        dec_v = g["dec"].dropna().to_numpy(dtype=float)
        ra0 = circular_mean_deg(ra_v) if len(ra_v) else np.nan
        dec0 = float(np.median(dec_v)) if len(dec_v) else np.nan
        l0 = circular_mean_deg(g["l"].dropna().to_numpy(dtype=float)) if g["l"].notna().any() else np.nan
        b0 = float(np.median(g["b"].dropna().to_numpy(dtype=float))) if g["b"].notna().any() else np.nan

        if np.isfinite(ra0) and len(ra_v):
            seps = angular_sep_arcmin(ra0, dec0, ra_v, dec_v)
            r50 = float(np.percentile(seps, 50))
            r90 = float(np.percentile(seps, 90))
            rmax = float(np.max(seps))
        else:
            r50 = r90 = rmax = np.nan

        plx = g["parallax"].to_numpy(dtype=float)
        plxe = g["parallax_error"].to_numpy(dtype=float)
        ok_p = np.isfinite(plx) & np.isfinite(plxe) & (plxe > 0)
        if np.any(ok_p):
            w = 1.0 / (plxe[ok_p] ** 2)
            plx_w = float(np.sum(w * plx[ok_p]) / np.sum(w))
            plx_we = float(1.0 / np.sqrt(np.sum(w)))
            plx_med = float(np.median(plx[ok_p]))
            plx_mad = mad_std(plx[ok_p])
        else:
            plx_w = plx_we = plx_med = plx_mad = np.nan

        pmra = g["pmra"].dropna().to_numpy(dtype=float)
        pmdec = g["pmdec"].dropna().to_numpy(dtype=float)
        pmra_med = float(np.median(pmra)) if len(pmra) else np.nan
        pmdec_med = float(np.median(pmdec)) if len(pmdec) else np.nan
        pmra_mad = mad_std(pmra)
        pmdec_mad = mad_std(pmdec)
        pm_disp = float(np.hypot(pmra_mad, pmdec_mad)) if np.isfinite(pmra_mad) and np.isfinite(pmdec_mad) else np.nan

        ruwe = g["ruwe"].dropna().to_numpy(dtype=float)
        ruwe_med = float(np.median(ruwe)) if len(ruwe) else np.nan
        frac_ruwe_gt14 = float(np.mean(ruwe > 1.4)) if len(ruwe) else np.nan

        gmag = g["phot_g_mean_mag"].dropna().to_numpy(dtype=float)
        bprp = g["bp_rp"].dropna().to_numpy(dtype=float)

        # DSC extragalactic flags
        frac_qso = float(g["in_qso_candidates"].fillna(False).mean())
        frac_gal = float(g["in_galaxy_candidates"].fillna(False).mean())
        p_qso = float(np.nanmedian(g["classprob_dsc_combmod_quasar"])) if g["classprob_dsc_combmod_quasar"].notna().any() else np.nan
        p_gal = float(np.nanmedian(g["classprob_dsc_combmod_galaxy"])) if g["classprob_dsc_combmod_galaxy"].notna().any() else np.nan
        p_star = float(np.nanmedian(g["classprob_dsc_combmod_star"])) if g["classprob_dsc_combmod_star"].notna().any() else np.nan

        # Gaia RVS (all + high-precision err <= 10 km/s)
        rv_all = g["radial_velocity"].dropna().to_numpy(dtype=float)
        rv_hiq = g.loc[g["radial_velocity"].notna() & (g["radial_velocity_error"].isna() | (g["radial_velocity_error"] <= 10.0)), "radial_velocity"].to_numpy(dtype=float)
        rv_use = rv_hiq if len(rv_hiq) >= 3 else rv_all

        # Quality-filtered GSP-Spec [M/H]
        gsp_mhs, gsp_afes = [], []
        if "mh_gspspec" in g.columns:
            for _, sr in g[g["mh_gspspec"].notna()].iterrows():
                teff = sr.get("teff_gspspec")
                flg = str(sr.get("flags_gspspec", "")).strip()
                if pd.notna(teff) and 3500 <= float(teff) <= 7000 and len(flg) >= 6 and all(c in ("0", "1") for c in flg[:6]):
                    gsp_mhs.append(float(sr["mh_gspspec"]))
                    if pd.notna(sr.get("alphafe_gspspec")):
                        gsp_afes.append(float(sr["alphafe_gspspec"]))

        fl_ages = g["age_flame"].dropna().to_numpy(dtype=float) if "age_flame" in g.columns else np.array([])

        rows.append(
            {
                "cluster_id": cid,
                "n_stars": n_tot,
                "n_gaia": int(g["ra"].notna().sum()),
                "ra_deg": round(ra0, 5) if np.isfinite(ra0) else np.nan,
                "dec_deg": round(dec0, 5) if np.isfinite(dec0) else np.nan,
                "glon_deg": round(l0, 4) if np.isfinite(l0) else np.nan,
                "glat_deg": round(b0, 4) if np.isfinite(b0) else np.nan,
                "r50_arcmin": round(r50, 2) if np.isfinite(r50) else np.nan,
                "r90_arcmin": round(r90, 2) if np.isfinite(r90) else np.nan,
                "rmax_arcmin": round(rmax, 2) if np.isfinite(rmax) else np.nan,
                "parallax_med_mas": round(plx_med, 4) if np.isfinite(plx_med) else np.nan,
                "parallax_mad_mas": round(plx_mad, 4) if np.isfinite(plx_mad) else np.nan,
                "parallax_wmean_mas": round(plx_w, 4) if np.isfinite(plx_w) else np.nan,
                "parallax_werr_mas": round(plx_we, 4) if np.isfinite(plx_we) else np.nan,
                "pmra_med_masyr": round(pmra_med, 3) if np.isfinite(pmra_med) else np.nan,
                "pmra_mad_masyr": round(pmra_mad, 3) if np.isfinite(pmra_mad) else np.nan,
                "pmdec_med_masyr": round(pmdec_med, 3) if np.isfinite(pmdec_med) else np.nan,
                "pmdec_mad_masyr": round(pmdec_mad, 3) if np.isfinite(pmdec_mad) else np.nan,
                "pm_disp_tot_masyr": round(pm_disp, 3) if np.isfinite(pm_disp) else np.nan,
                "ruwe_med": round(ruwe_med, 3) if np.isfinite(ruwe_med) else np.nan,
                "frac_ruwe_gt14": round(frac_ruwe_gt14, 3) if np.isfinite(frac_ruwe_gt14) else np.nan,
                "g_med": round(float(np.median(gmag)), 2) if len(gmag) else np.nan,
                "g_min": round(float(np.min(gmag)), 2) if len(gmag) else np.nan,
                "g_max": round(float(np.max(gmag)), 2) if len(gmag) else np.nan,
                "bprp_med": round(float(np.median(bprp)), 3) if len(bprp) else np.nan,
                "bprp_mad": round(mad_std(bprp), 3) if len(bprp) >= 2 else np.nan,
                "frac_qso": round(frac_qso, 3),
                "frac_gal": round(frac_gal, 3),
                "p_qso_med": round(p_qso, 3) if np.isfinite(p_qso) else np.nan,
                "p_gal_med": round(p_gal, 3) if np.isfinite(p_gal) else np.nan,
                "p_star_med": round(p_star, 3) if np.isfinite(p_star) else np.nan,
                "n_gaia_rvs": int(len(rv_all)),
                "gaia_rv_med_kms": round(float(np.median(rv_use)), 1) if len(rv_use) else np.nan,
                "gaia_rv_mad_kms": round(mad_std(rv_use), 1) if len(rv_use) >= 2 else np.nan,
                "n_gaia_gspspec_clean": int(len(gsp_mhs)),
                "gaia_gspspec_mh_med": round(float(np.median(gsp_mhs)), 2) if gsp_mhs else np.nan,
                "gaia_gspspec_afe_med": round(float(np.median(gsp_afes)), 2) if gsp_afes else np.nan,
                "n_flame_age": int(len(fl_ages)),
                "flame_age_gyr_med": round(float(np.median(fl_ages)), 2) if len(fl_ages) else np.nan,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(PROC_DIR / "dr3_all1249_gaia_cluster_stats.parquet", index=False)
    out_df.to_csv(PROC_DIR / "dr3_all1249_gaia_cluster_stats.csv", index=False)

    print("\n=== ALL-1249 GAIA DR3 BULK FETCH SUMMARY ===", flush=True)
    print(f"Clusters summarized: {len(out_df)}")
    print(f"Likely extragalactic (frac_qso >= 0.30 or frac_gal >= 0.30 or p_star_med < 0.35): {int(((out_df['frac_qso']>=0.30)|(out_df['frac_gal']>=0.30)|(out_df['p_star_med']<0.35)).sum())}")
    print(f"Clusters with >=1 Gaia RVS RV: {int((out_df['n_gaia_rvs']>=1).sum())}")
    print(f"Clusters with >=3 Gaia RVS RVs: {int((out_df['n_gaia_rvs']>=3).sum())}")
    print(f"Clusters with >=5 Gaia RVS RVs & RV MAD <= 6 km/s: {int(((out_df['n_gaia_rvs']>=5)&(out_df['gaia_rv_mad_kms']<=6.0)).sum())}")
    print(f"Clusters with clean GSP-Spec [M/H]: {int((out_df['n_gaia_gspspec_clean']>=1).sum())}")


if __name__ == "__main__":
    main()
