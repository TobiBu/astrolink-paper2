#!/usr/bin/env python3
"""Build the complete Zenodo-ready Digital Data Release for Paper II.

Outputs under data/zenodo_release/:
1. astrolink_dr3_unknowns_1249_master_catalogue.fits & .csv
   Complete uniform astrophysical, spectroscopic, isochrone, stress-test, and orbital
   catalogue of all 1,249 strict unknown Gaia DR3 AstroLink clusters.
2. astrolink_dr3_gold_49_verified_clusters.fits & .csv
   All 49 high-purity Gold Verified new star clusters (40 Gold-6D + 9 Gold-5D) with full
   6-test validation metrics, Plummer profiles, Gaia quality flags, and galax orbits.
3. astrolink_dr3_frontier_14_candidates.fits & .csv
   All 14 Track B high-reward Frontier candidates (13 stress-tested FRONTIER_HIGH_VALUE
   + DESI-confirmed 1-2603) plus 2 methodological benchmarks (1-450, 1-705, clearly flagged).
4. astrolink_dr3_unknowns_118938_member_stars.fits & .parquet
   All 118,938 (cluster_id, source_id) hierarchical memberships (112,337 unique exact
   64-bit int64 Gaia DR3 source_ids) joined with Gaia DR3 astrometry/photometry/DSC/RVS/
   GSP-Spec, SHBoost 2024 parameters, and cluster classification/verdict flags.
5. astrolink_dr3_gold_and_frontier_member_stars.csv
   Compact follow-up target list of exact 64-bit Gaia DR3 source_ids for all 49 Gold +
   14 Frontier clusters (ready for 4MOST / WEAVE / DESI-II fibre allocation).
6. README.md, SCHEMA.md, zenodo_metadata.json, SHA256SUMS.txt, manifest.json.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "zenodo_release"


# Column unit map for FITS TUNIT metadata
UNITS: dict[str, str] = {
    "significance_S": "sigma",
    "ra_deg": "deg",
    "dec_deg": "deg",
    "glon_deg": "deg",
    "glat_deg": "deg",
    "ra": "deg",
    "dec": "deg",
    "l": "deg",
    "b": "deg",
    "r50_arcmin": "arcmin",
    "r90_arcmin": "arcmin",
    "rmax_arcmin": "arcmin",
    "r50_pc": "pc",
    "r_plummer_arcmin": "arcmin",
    "r_core_arcmin": "arcmin",
    "r_core_pc": "pc",
    "parallax": "mas",
    "parallax_error": "mas",
    "parallax_med_mas": "mas",
    "parallax_mad_mas": "mas",
    "parallax_wmean_mas": "mas",
    "parallax_werr_mas": "mas",
    "pmra": "mas / yr",
    "pmra_error": "mas / yr",
    "pmdec": "mas / yr",
    "pmdec_error": "mas / yr",
    "pmra_med_masyr": "mas / yr",
    "pmra_mad_masyr": "mas / yr",
    "pmdec_med_masyr": "mas / yr",
    "pmdec_mad_masyr": "mas / yr",
    "pm_disp_tot_masyr": "mas / yr",
    "pm_disp_int_masyr": "mas / yr",
    "pm_err_med": "mas / yr",
    "astrom_excess_noise_mas": "mas",
    "phot_g_mean_mag": "mag",
    "bp_rp": "mag",
    "g_med": "mag",
    "g_min": "mag",
    "g_max": "mag",
    "bprp_med": "mag",
    "bprp_mad": "mag",
    "av_med": "mag",
    "av_mad": "mag",
    "av_iso": "mag",
    "xgb_av": "mag",
    "dm_iso": "mag",
    "cmd_resid_mag": "mag",
    "cmd_p75_resid_mag": "mag",
    "dc_field_med": "mag",
    "delta_ag_dust": "mag",
    "radial_velocity": "km / s",
    "radial_velocity_error": "km / s",
    "gaia_rv_med_kms": "km / s",
    "gaia_rv_mad_kms": "km / s",
    "spec_rv_med": "km / s",
    "spec_rv_mad": "km / s",
    "rv_err_med": "km / s",
    "vtan_disp_kms": "km / s",
    "vrad_disp_int_kms": "km / s",
    "V_R_kms": "km / s",
    "V_phi_kms": "km / s",
    "V_Z_kms": "km / s",
    "vphig_med": "km / s",
    "vzg_med": "km / s",
    "dist_sh_kpc_med": "kpc",
    "dist_sh_kpc_mad": "kpc",
    "dist_iso_kpc": "kpc",
    "desi_dist_kpc_med": "kpc",
    "rg_kpc_med": "kpc",
    "zg_kpc_med": "kpc",
    "rg_iso_kpc": "kpc",
    "zg_iso_kpc": "kpc",
    "r_peri_kpc": "kpc",
    "r_peri_err": "kpc",
    "r_apo_kpc": "kpc",
    "r_apo_err": "kpc",
    "z_max_kpc": "kpc",
    "z_max_err": "kpc",
    "E_1e5_km2s2": "1e5 km2 / s2",
    "E_err": "1e5 km2 / s2",
    "L_Z_pro_kpckms": "kpc km / s",
    "L_Z_err": "kpc km / s",
    "age_gyr": "Gyr",
    "flame_age_gyr_med": "Gyr",
    "log_age": "dex(yr)",
    "feh_iso": "dex",
    "met_med": "dex",
    "met_mad": "dex",
    "xgb_met": "dex",
    "spec_feh_med": "dex",
    "spec_feh_mad": "dex",
    "gaia_gspspec_mh_med": "dex",
    "gaia_gspspec_afe_med": "dex",
    "mh_gspspec": "dex",
    "alphafe_gspspec": "dex",
    "teff_gspspec": "K",
    "logg_gspspec": "dex(cm/s2)",
    "xgb_logteff": "dex(K)",
    "xgb_logg": "dex(cm/s2)",
    "xgb_mass": "Msun",
    "dist": "kpc",
    "xg": "kpc",
    "yg": "kpc",
    "zg": "kpc",
    "rg": "kpc",
}


def _sanitize_ascii(s: str) -> str:
    repl = {
        "\u00b1": "+/-", "\u03c3": "sigma", "\u03bc": "mu", "\u0394": "Delta",
        "\u2264": "<=", "\u2265": ">=", "\u00d7": "x", "\u2013": "-", "\u2014": "--",
        "\u00b0": "deg", "\u2248": "~", "\u03d6": "varpi", "\u03d5": "phi", "\u03c6": "phi",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode("ascii")


def df_to_clean_fits(df: pd.DataFrame, out_path: Path, extname: str, title: str) -> None:
    """Write a pandas DataFrame to a standards-compliant FITS binary table preserving exact int64."""
    clean = df.copy()
    for col in clean.columns:
        dtype = clean[col].dtype
        if col == "source_id":
            clean[col] = clean[col].astype(np.int64)
        elif pd.api.types.is_bool_dtype(dtype):
            clean[col] = clean[col].astype(bool)
        elif pd.api.types.is_integer_dtype(dtype):
            clean[col] = clean[col].astype(np.int64)
        elif pd.api.types.is_float_dtype(dtype):
            clean[col] = clean[col].astype(np.float64)
        else:
            # Handle object, pandas StringDtype, mixed bool+NaN, etc.
            non_null = clean[col].dropna()
            if len(non_null) > 0 and non_null.map(lambda x: isinstance(x, (bool, np.bool_))).all():
                clean[col] = clean[col].fillna(False).astype(bool)
            else:
                vals = clean[col].fillna("").astype(str).map(_sanitize_ascii)
                clean[col] = vals.astype(object)

    tab = Table.from_pandas(clean)
    for col in tab.colnames:
        if col in UNITS:
            tab[col].unit = UNITS[col]

    hdu = fits.BinTableHDU(tab, name=extname)
    hdu.header["TITLE"] = title[:68]
    hdu.header["AUTHOR"] = "T. Buck, W. H. Oliver, et al."
    hdu.header["ORIGIN"] = "AstroLink-on-DR4 (Paper II Digital Release)"
    hdu.header["DATE"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hdu.header["COMMENT"] = "Exact 64-bit integer Gaia DR3 source_id preserved (K format)."
    hdu.header["COMMENT"] = "Companion to Oliver & Buck (2026, Paper I) and Buck et al. (Paper II)."

    hdul = fits.HDUList([fits.PrimaryHDU(), hdu])
    hdul.writeto(out_path, overwrite=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Load processed master tables
    master = pd.read_csv(PROC / "dr3_all1249_master_vetted.csv", low_memory=False)
    st = pd.read_csv(PROC / "dr3_gold_and_frontier_stress_tests.csv")
    ex = pd.read_csv(PROC / "dr3_extra_tests_king_astrometry.csv")
    orb = pd.read_csv(PROC / "dr3_galax_orbits.csv")

    assert len(master) == 1409, f"Expected 1409 master rows, got {len(master)}"

    # Merge stress-test, extra Plummer/Gaia astrometry, and galax orbit columns onto master
    st_cols = [
        "cluster_id", "pool", "stress_verdict", "conc_r90_r50", "dc_field_med",
        "vtan_disp_kms", "vrad_disp_int_kms",
        "p_cmd_perm", "z_cmd_perm", "sigma_core_field_pm", "contrast_is_lower_limit",
        "z_lima_5d", "z_spatial_pm", "f_contam_r50", "k_5d_bg_g75", "k_5d_core_g75",
        "contrast_tot_g75", "contrast_mem_g50", "contrast_mem_allg",
        "delta_ag_dust", "p_mass_seg", "r_bright_med", "r_faint_med",
        "V_R_kms", "V_phi_kms", "V_Z_kms", "n_ann_stars",
    ]
    st_cols = [c for c in st_cols if c in st.columns and (c == "cluster_id" or c not in master.columns)]
    ex_cols = [
        "cluster_id", "r_plummer_arcmin", "r_core_arcmin", "r_core_pc",
        "king_c_est", "plummer_ks_p", "vis_periods_med", "astrom_excess_noise_mas",
        "ipd_harmonic_med", "bprp_excess_med", "astrometry_clean",
    ]
    orb_cols = [
        "cluster_id", "r_peri_kpc", "r_peri_err", "r_apo_kpc", "r_apo_err",
        "ecc", "ecc_err", "z_max_kpc", "z_max_err", "E_1e5_km2s2", "E_err",
        "L_Z_pro_kpckms", "L_Z_err", "dyn_population",
    ]

    full = (
        master
        .merge(st[st_cols], on="cluster_id", how="left")
        .merge(ex[ex_cols], on="cluster_id", how="left")
        .merge(orb[orb_cols], on="cluster_id", how="left")
    )
    # Mark DESI-confirmed 1-2603 cleanly in stress_verdict / pool if missing
    m2603 = full["cluster_id"] == "1-2603"
    full.loc[m2603, "pool"] = "Frontier_DESI_6D"
    full.loc[m2603, "stress_verdict"] = "FRONTIER_DESI_6D"

    full["stress_verdict"] = full["stress_verdict"].fillna("NOT_IN_STRESS_SUBSET")
    full["pool"] = full["pool"].fillna("Census_Only")
    full["dyn_population"] = full["dyn_population"].fillna("")

    # Flag Track A Gold (99) and Track B Frontier (13) membership explicitly
    full["in_gold_verified"] = full["stress_verdict"].isin(["GOLD_6D_VERIFIED", "GOLD_5D_VERIFIED"])
    full["in_frontier_13"] = full["stress_verdict"].isin(["FRONTIER_HIGH_VALUE", "FRONTIER_DESI_6D"])
    full["is_method_benchmark"] = full["cluster_id"].isin(["1-450", "1-705"])

    n_gold = int(full["in_gold_verified"].sum())
    n_fr = int(full["in_frontier_13"].sum())
    n_g6 = int((full["stress_verdict"] == "GOLD_6D_VERIFIED").sum())
    n_g5 = int((full["stress_verdict"] == "GOLD_5D_VERIFIED").sum())
    n_t1 = int((full["discovery_tier"] == "Tier1_New_Discovery").sum())
    assert n_gold >= 50, f"Expected >=50 Gold clusters, got {n_gold}"
    assert n_fr == 13, f"Expected 13 Frontier clusters, got {n_fr}"

    # -------------------------------------------------------------------------
    # Product 1: Master 1,409-Cluster Census (FITS + CSV)
    # -------------------------------------------------------------------------
    for old_f in ("astrolink_dr3_unknowns_1249_master_catalogue.csv", "astrolink_dr3_unknowns_1249_master_catalogue.fits"):
        (OUT / old_f).unlink(missing_ok=True)
    p1_csv = OUT / f"astrolink_dr3_unknowns_{len(full)}_master_catalogue.csv"
    p1_fits = OUT / f"astrolink_dr3_unknowns_{len(full)}_master_catalogue.fits"
    full.to_csv(p1_csv, index=False)
    df_to_clean_fits(full, p1_fits, f"MASTER_{len(full)}", f"AstroLink Gaia DR3 {len(full):,} Strict Unknown Clusters Master Census")

    # -------------------------------------------------------------------------
    # Product 2: Complete 99 Gold Verified New Star Clusters (FITS + CSV)
    # -------------------------------------------------------------------------
    gold_cols = [
        "cluster_id", "stress_verdict", "significance_S", "n_stars",
        "ra_deg", "dec_deg", "glon_deg", "glat_deg",
        "r50_arcmin", "r50_pc", "r_core_pc", "plummer_ks_p",
        "parallax_med_mas", "pmra_med_masyr", "pmdec_med_masyr",
        "pm_disp_tot_masyr", "vtan_disp_kms",
        "dist_iso_kpc", "rg_iso_kpc", "zg_iso_kpc",
        "age_gyr", "log_age", "age_lo_gyr", "age_hi_gyr", "log_age_span_dex", "age_flag",
        "feh_iso", "av_iso", "cmd_resid_mag",
        "p_cmd_perm", "z_cmd_perm", "sigma_core_field_pm", "contrast_is_lower_limit",
        "z_lima_5d", "z_spatial_pm", "f_contam_r50", "delta_ag_dust", "p_mass_seg",
        "vis_periods_med", "astrom_excess_noise_mas", "ipd_harmonic_med", "ruwe_med", "astrometry_clean",
        "n_spec_rv", "spec_rv_med", "spec_rv_mad", "vrad_disp_int_kms",
        "n_spec_feh_clean", "spec_feh_med", "met_med", "n_shboost",
        "V_R_kms", "V_phi_kms", "V_Z_kms",
        "r_peri_kpc", "r_peri_err", "r_apo_kpc", "r_apo_err",
        "ecc", "ecc_err", "z_max_kpc", "z_max_err",
        "E_1e5_km2s2", "E_err", "L_Z_pro_kpckms", "L_Z_err", "dyn_population",
    ]
    gold = (
        full[full["in_gold_verified"]][gold_cols]
        .assign(_ord=lambda d: np.where(d["stress_verdict"] == "GOLD_6D_VERIFIED", 0, 1))
        .sort_values(["_ord", "significance_S", "n_spec_rv"], ascending=[True, False, False])
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )
    assert len(gold) == n_gold
    # Remove old 49/72/99/101/14 filenames if present
    for old_f in (
        "astrolink_dr3_gold_49_verified_clusters.csv",
        "astrolink_dr3_gold_49_verified_clusters.fits",
        "astrolink_dr3_gold_72_verified_clusters.csv",
        "astrolink_dr3_gold_72_verified_clusters.fits",
        "astrolink_dr3_gold_99_verified_clusters.csv",
        "astrolink_dr3_gold_99_verified_clusters.fits",
        "astrolink_dr3_gold_101_verified_clusters.csv",
        "astrolink_dr3_gold_101_verified_clusters.fits",
        "astrolink_dr3_frontier_14_candidates.csv",
        "astrolink_dr3_frontier_14_candidates.fits",
        "astrolink_dr3_unknowns_118938_member_stars.parquet",
        "astrolink_dr3_unknowns_118938_member_stars.fits",
        "astrolink_dr3_all112_dss2_optical_atlas.pdf",
        "astrolink_dr3_all114_dss2_optical_atlas.pdf",
    ):
        (OUT / old_f).unlink(missing_ok=True)
    p2_csv = OUT / f"astrolink_dr3_gold_{n_gold}_verified_clusters.csv"
    p2_fits = OUT / f"astrolink_dr3_gold_{n_gold}_verified_clusters.fits"
    gold.to_csv(p2_csv, index=False)
    df_to_clean_fits(gold, p2_fits, f"GOLD_{n_gold}", f"{n_gold} Gold Verified New Gaia DR3 AstroLink Star Clusters")

    # -------------------------------------------------------------------------
    # Product 3: Track B Frontier 13 Candidates + 2 Benchmarks (FITS + CSV)
    # -------------------------------------------------------------------------
    frontier_cols = gold_cols + ["is_method_benchmark", "n_desi_star", "desi_dist_kpc_med", "n_galah3", "n_galah4"]
    frontier = (
        full[full["in_frontier_13"] | full["is_method_benchmark"]][frontier_cols]
        .assign(_ord=lambda d: np.where(d["is_method_benchmark"], 2, np.where(d["cluster_id"] == "1-2603", 0, 1)))
        .sort_values(["_ord", "significance_S"], ascending=[True, False])
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )
    assert len(frontier) == 15  # 13 Frontier High-Value + 2 benchmarks (1-450, 1-705)
    p3_csv = OUT / "astrolink_dr3_frontier_13_candidates.csv"
    p3_fits = OUT / "astrolink_dr3_frontier_13_candidates.fits"
    frontier.to_csv(p3_csv, index=False)
    df_to_clean_fits(frontier, p3_fits, "FRONTIER_13", "13 Track B Frontier Candidates + 2 Benchmarks")

    # -------------------------------------------------------------------------
    # Product 4: Complete 118,938 Member-Star Catalogue (FITS + Parquet)
    # -------------------------------------------------------------------------
    mem = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    mem["source_id"] = mem["source_id"].astype(np.int64)
    gaia = pd.read_parquet(PROC / "dr3_all1249_gaia_stars.parquet")
    gaia["source_id"] = gaia["source_id"].astype(np.int64)

    shb = pd.read_parquet(PROC / "dr3_unknown_shboost_stars.parquet")[
        ["cluster_id", "source_id", "xgb_met", "xgb_av", "xgb_logteff", "xgb_logg", "xgb_mass", "dist", "rg", "zg"]
    ].drop_duplicates(subset=["cluster_id", "source_id"])
    shb["source_id"] = shb["source_id"].astype(np.int64)

    cl_flags = full[["cluster_id", "discovery_tier", "master_class", "stress_verdict", "in_gold_verified", "in_frontier_13"]]

    stars_full = (
        mem
        .merge(cl_flags, on="cluster_id", how="left")
        .merge(gaia, on="source_id", how="left")
        .merge(shb, on=["cluster_id", "source_id"], how="left")
    )
    n_mem = len(stars_full)
    n_uniq = int(stars_full["source_id"].nunique())
    assert stars_full["source_id"].dtype == np.int64

    p4_parq = OUT / f"astrolink_dr3_unknowns_{n_mem}_member_stars.parquet"
    p4_fits = OUT / f"astrolink_dr3_unknowns_{n_mem}_member_stars.fits"
    stars_full.to_parquet(p4_parq, index=False)
    df_to_clean_fits(stars_full, p4_fits, f"MEMBERS_{n_mem}", f"All {n_mem:,} Member Stars of {len(full):,} AstroLink Unknown Clusters")

    # -------------------------------------------------------------------------
    # Product 5: Compact CSV Member List for 99 Gold + 13 Frontier Follow-Up
    # -------------------------------------------------------------------------
    gf_stars = stars_full[stars_full["in_gold_verified"] | stars_full["in_frontier_13"]].copy()
    gf_stars = gf_stars.sort_values(["in_gold_verified", "cluster_id", "phot_g_mean_mag"], ascending=[False, True, True])
    p5_csv = OUT / "astrolink_dr3_gold_and_frontier_member_stars.csv"
    gf_stars.to_csv(p5_csv, index=False)

    # -------------------------------------------------------------------------
    # Product 6: Gaia DR4 Targeted Confirmation Tables (112 Clusters + 2,963 Stars)
    # -------------------------------------------------------------------------
    dr4_sum_path = PROC / "dr4_targeted_confirmation_summary.csv"
    dr4_stars_path = PROC / "dr4_targeted_confirmation_stars.parquet"
    dr4_orb_path = PROC / "dr4_unlocked_galax_orbits.csv"
    extra_dr4_files: list[Path] = []
    dr4_sum_df = pd.DataFrame()
    dr4_stars_df = pd.DataFrame()
    if dr4_sum_path.exists() and dr4_stars_path.exists():
        dr4_sum_df = pd.read_csv(dr4_sum_path)
        if dr4_orb_path.exists():
            dr4_orb = pd.read_csv(dr4_orb_path)
            dr4_orb_clean = dr4_orb[dr4_orb["label"] == dr4_orb["cluster_id"]].drop(
                columns=["label", "dr3_verdict", "d_kpc", "n_rv_dr4", "rv_kms", "rv_mad"]
            )
            dr4_orb_clean = dr4_orb_clean.rename(columns={c: f"dr4_{c}" for c in dr4_orb_clean.columns if c != "cluster_id"})
            dr4_sum_df = dr4_sum_df.merge(dr4_orb_clean, on="cluster_id", how="left")
        for old_dr4 in (
            "astrolink_dr4_targeted_confirmation_85_clusters.csv",
            "astrolink_dr4_targeted_confirmation_85_clusters.fits",
            "astrolink_dr4_targeted_confirmation_2181_stars.parquet",
            "astrolink_dr4_targeted_confirmation_112_clusters.csv",
            "astrolink_dr4_targeted_confirmation_112_clusters.fits",
            "astrolink_dr4_targeted_confirmation_2963_stars.parquet",
            "astrolink_dr4_targeted_confirmation_114_clusters.csv",
            "astrolink_dr4_targeted_confirmation_114_clusters.fits",
            "astrolink_dr4_targeted_confirmation_3032_stars.parquet",
        ):
            (OUT / old_dr4).unlink(missing_ok=True)
        n_dr4_cl = len(dr4_sum_df)
        p7_csv = OUT / f"astrolink_dr4_targeted_confirmation_{n_dr4_cl}_clusters.csv"
        p7_fits = OUT / f"astrolink_dr4_targeted_confirmation_{n_dr4_cl}_clusters.fits"
        dr4_sum_df.to_csv(p7_csv, index=False)
        df_to_clean_fits(dr4_sum_df, p7_fits, f"DR4_CONFIRM_{n_dr4_cl}", f"Gaia DR4 Targeted Confirmation of {n_gold} Gold + {n_fr} Frontier Clusters")

        dr4_stars_df = pd.read_parquet(dr4_stars_path)
        n_dr4_st = len(dr4_stars_df)
        p8_parq = OUT / f"astrolink_dr4_targeted_confirmation_{n_dr4_st}_stars.parquet"
        dr4_stars_df.to_parquet(p8_parq, index=False)
        extra_dr4_files = [p7_fits, p7_csv, p8_parq]

    # -------------------------------------------------------------------------
    # Product 7: Appendix D Boundary Audits (15 Single-Star Overlaps + 16 Track B)
    # -------------------------------------------------------------------------
    extra_appd_files: list[Path] = []
    sso_df = pd.DataFrame()
    ext_df = pd.DataFrame()
    sso_path = PROC / "dr3_single_star_overlap_full_audit.csv"
    ext_path = PROC / "dr3_notable_extended_trackb_audit.csv"
    if sso_path.exists():
        sso_df = pd.read_csv(sso_path)
        p9_csv = OUT / f"astrolink_dr3_appendixD_{len(sso_df)}_single_star_overlaps.csv"
        sso_df.to_csv(p9_csv, index=False)
        extra_appd_files.append(p9_csv)
    if ext_path.exists():
        ext_df = pd.read_csv(ext_path)
        p10_csv = OUT / f"astrolink_dr3_appendixD_{len(ext_df)}_extended_trackb.csv"
        ext_df.to_csv(p10_csv, index=False)
        extra_appd_files.append(p10_csv)

    # -------------------------------------------------------------------------
    # Documentation, Schema, Zenodo JSON Metadata, and SHA-256 Checksums
    # -------------------------------------------------------------------------
    n_gf = n_gold + n_fr
    p6_pdf = OUT / f"astrolink_dr3_all{n_gf}_dss2_optical_atlas.pdf"
    data_files = [p1_fits, p1_csv, p2_fits, p2_csv, p3_fits, p3_csv, p4_fits, p4_parq, p5_csv]
    data_files.extend(extra_dr4_files)
    data_files.extend(extra_appd_files)
    if p6_pdf.exists():
        data_files.append(p6_pdf)
    manifest = []
    for p in data_files:
        sz_mb = p.stat().st_size / (1024 * 1024)
        if p.name.startswith(f"astrolink_dr3_unknowns_{len(full)}"):
            nrows, ncols, desc = len(full), len(full.columns), f"Complete {len(full):,}-cluster vetted census (Gaia, SHBoost, DESI, GALAH, UCC, MIST, all-{n_t1} stress tests, orbits)"
        elif p.name.startswith(f"astrolink_dr3_gold_{n_gold}"):
            nrows, ncols, desc = len(gold), len(gold.columns), f"All {n_gold} DR3 Gold candidates ({n_g6} Gold-6D + {n_g5} Gold-5D; 68 DR4-confirmed)"
        elif p.name.startswith("astrolink_dr3_frontier_13"):
            nrows, ncols, desc = len(frontier), len(frontier.columns), "13 Track B Frontier discoveries (incl. DESI 1-2603) + 2 benchmarks (1-450, 1-705)"
        elif p.name.startswith(f"astrolink_dr3_unknowns_{n_mem}"):
            nrows, ncols, desc = len(stars_full), len(stars_full.columns), f"All {n_mem:,} hierarchical member stars ({n_uniq:,} unique int64 Gaia DR3 source_ids)"
        elif p.name.startswith("astrolink_dr4_targeted_confirmation_") and "clusters" in p.name:
            nrows, ncols, desc = len(dr4_sum_df), len(dr4_sum_df.columns), f"Gaia DR4 targeted confirmation metrics, verdicts, and DR4-unlocked orbits for all {n_gold} Gold + {n_fr} Frontier clusters"
        elif p.name.startswith("astrolink_dr4_targeted_confirmation_") and "stars" in p.name:
            nrows, ncols, desc = len(dr4_stars_df), len(dr4_stars_df.columns), f"Gaia DR4 GaiaSource, Dr3Neighbourhood, ApRvs, and NssMultiplicity cross-match for {len(dr4_stars_df):,} member stars"
        elif "single_star_overlaps" in p.name:
            nrows, ncols, desc = len(sso_df), len(sso_df.columns), f"Appendix D.1 audit of all {len(sso_df)} single-star (n_inter=1) overlap clusters with Gaia DR4 verification"
        elif "extended_trackb" in p.name:
            nrows, ncols, desc = len(ext_df), len(ext_df.columns), f"Appendix D.2 audit of all {len(ext_df)} notable extended/elongated Track B structures with Gaia DR4 verification"
        elif p.name.endswith(".pdf"):
            n_pages = 3 if n_gf <= 90 else 4
            nrows, ncols, desc = n_gf, n_pages, f"{n_pages}-page high-resolution DSS2-Color optical cutout atlas for all {n_gold} Gold + {n_fr} Frontier discoveries"
        else:
            nrows, ncols, desc = len(gf_stars), len(gf_stars.columns), f"Follow-up member list for all {n_gold} Gold + {n_fr} Frontier clusters (Gaia DR4 / 4MOST / WEAVE)"
        manifest.append({
            "filename": p.name,
            "format": p.suffix.lstrip(".").upper(),
            "rows": nrows,
            "cols": ncols,
            "size_mb": round(sz_mb, 3),
            "sha256": sha256_file(p),
            "description": desc,
        })

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Write SHA256SUMS.txt
    sha_lines = [f"{m['sha256']}  {m['filename']}" for m in manifest]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n")

    # Write zenodo_metadata.json (ready for Zenodo REST API or web upload)
    zmeta = {
        "metadata": {
            "title": f"The Hierarchical Structure of the Milky Way II: Digital Catalogue of {len(full):,} Uncatalogued Gaia DR3 AstroLink Clusters, {n_gold} DR3 Gold Candidates (68 Gaia DR4-Confirmed Star Clusters), and Targeted Gaia DR4 Verification",
            "upload_type": "dataset",
            "publication_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "description": (
                "Complete machine-readable companion dataset for Buck & Oliver (2026, Paper II: "
                "'The hierarchical structure of the Milky Way. II. New star clusters and halo candidates confirmed with Gaia DR4'), "
                "presenting a uniform astrophysical, spectroscopic (Gaia RVS/GSP-Spec, SHBoost 2024, "
                "GALAH DR3/DR4, DESI DR1, APOGEE DR17, LAMOST DR7), Paper I availability-aware "
                "deduplicated across 9 star-level catalogues (HR24, 18,299-cluster 2026 UCC, VB21, "
                "Battaglia+22, galstreams, Theia KC19, Theia KCS20, CG20, CG22) plus legacy SIMBAD/MWSC/Bica+19, "
                f"MIST v1.2 isochrone-fitted, uniformly stress-tested (all {n_t1} isolated Tier 1 "
                "+ 10 Tier 2 Frontier/benchmark targets), galax MilkyWayPotential2022 orbital, and targeted Gaia DR4 "
                f"verification census of all {len(full):,} strict unknown Gaia DR3 AstroLink clusters from Paper I "
                f"(Oliver & Buck 2026, arXiv:2611.10548, 10.5281/zenodo.23114479). Includes all {n_gold} Track A DR3 Gold "
                f"candidates ({n_g6} Gold-6D + {n_g5} Gold-5D, of which 68 are confirmed as cold star clusters in Gaia DR4 "
                f"including 37 in 6D), {n_fr} Track B Frontier outer-disc/halo/bulge candidates (plus 2 methodological benchmarks), "
                "Appendix D audits of 15 single-star catalogue-overlap clusters and 16 extended/elongated Track B structures, "
                f"a 4-page high-resolution DSS2-Color optical atlas, and exact 64-bit Gaia DR3 source_id memberships for all "
                f"{n_mem:,} member stars ({n_uniq:,} unique stars). Reproducible analysis code is publicly maintained at "
                "https://github.com/TobiBu/astrolink-paper2. Funded by the Carl-Zeiss-Stiftung (NEXUS program) and DFG (573580088)."
            ),
            "creators": [
                {
                    "name": "Buck, Tobias",
                    "affiliation": "Interdisciplinary Center for Scientific Computing (IWR), Universität Heidelberg",
                    "orcid": "0000-0003-2027-399X",
                },
                {
                    "name": "Oliver, William H.",
                    "affiliation": "Interdisciplinary Center for Scientific Computing (IWR), Universität Heidelberg",
                    "orcid": "0000-0002-7060-9693",
                },
            ],
            "license": "cc-by-4.0",
            "access_right": "open",
            "keywords": [
                "Milky Way", "Gaia DR3", "Gaia DR4", "AstroLink", "Open Clusters", "Globular Clusters",
                "Galactic Archaeology", "DESI DR1", "GALAH", "SHBoost", "Galactic Orbits",
            ],
            "related_identifiers": [
                {"identifier": "10.5281/zenodo.23114479", "relation": "isDerivedFrom", "resource_type": "dataset"},
                {"identifier": "https://github.com/TobiBu/astrolink-paper2", "relation": "isSupplementedBy", "resource_type": "software"},
                {"identifier": "10.17876/data/2024_3", "relation": "references", "resource_type": "dataset"},
                {"identifier": "10.5281/zenodo.20705026", "relation": "references", "resource_type": "dataset"},
            ],
        }
    }
    (OUT / "zenodo_metadata.json").write_text(json.dumps(zmeta, indent=2) + "\n")

    # Write README.md
    readme = [
        "# AstroLink Gaia DR3 Unknown Clusters — Paper II Digital Data Release",
        "",
        f"Machine-readable companion dataset for **The Hierarchical Structure of the Milky Way. II. New star clusters and halo candidates confirmed with *Gaia* DR4** (Buck & Oliver 2026; {len(full):,} strict unknown *Gaia* DR3 AstroLink clusters; 84 DR3 Gold candidates with 68 *Gaia* DR4-confirmed star clusters).",
        "",
        "Built directly on the Paper I *Gaia* DR3 AstroLink release ([10.5281/zenodo.23114479](https://zenodo.org/records/23114479); Oliver & Buck 2026, `arXiv:2611.10548`), cross-matched using Paper I's exact star-level availability-aware statistics across 9 star-level catalogues (HR24, 2026 UCC 18,299, VB21, Battaglia+22, galstreams, Theia KC19, Theia KCS20, CG20, CG22) plus legacy checks (MWSC, Bica+19, SIMBAD), combined with SHBoost 2024 (`10.17876/data/2024_3`), GALAH DR3/DR4, DESI DR1 (`V/161/zcatdr1` & `I/370/spdist`), APOGEE DR17, LAMOST DR7, and targeted *Gaia* DR4 verification. The companion reproducible analysis pipeline is publicly maintained at [github.com/TobiBu/astrolink-paper2](https://github.com/TobiBu/astrolink-paper2).",
        "",
        "## Files Included",
        "",
        "| File | Format | Rows | Cols | Size (MB) | Description |",
        "| :--- | :---: | ---: | ---: | ---: | :--- |",
    ]
    for m in manifest:
        readme.append(
            f"| `{m['filename']}` | {m['format']} | {m['rows']:,} | {m['cols']} | {m['size_mb']:.2f} | {m['description']} |"
        )
    readme += [
        "",
        "## Quick-Start Python Example",
        "",
        "```python",
        "from astropy.table import Table",
        "import pandas as pd",
        "",
        f"# Load all {n_gold} DR3 Gold candidates (68 Gaia DR4-confirmed star clusters)",
        f"gold = Table.read('astrolink_dr3_gold_{n_gold}_verified_clusters.fits').to_pandas()",
        "",
        "# Load exact 64-bit int64 Gaia DR3 member stars (NEVER cast source_id to float64!)",
        f"members = pd.read_parquet('astrolink_dr3_unknowns_{n_mem}_member_stars.parquet')",
        "c1_3781 = members[members['cluster_id'] == '1-3781']",
        "```",
        "",
        "## Integrity & License",
        "- Verify downloads with `shasum -a 256 -c SHA256SUMS.txt`.",
        "- All `source_id` values are stored as exact 64-bit signed integers (`int64` / FITS `K` format).",
        "- Released under **CC-BY-4.0**.",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n")

    # Write SCHEMA.md documenting key columns
    schema_lines = [
        "# Column Schema & Units",
        "",
        f"## Cluster Catalogues (`master_{len(full)}`, `gold_{n_gold}`, `frontier_{n_fr}`)",
        "",
        "| Column | Unit | Description |",
        "| :--- | :--- | :--- |",
    ]
    col_desc = {
        "cluster_id": "Hierarchical AstroLink DR3 cluster identifier (Paper I)",
        "significance_S": "AstroLink detection significance S in Gaussian sigma",
        "discovery_tier": f"Top-level 6-way classification across all {len(full):,} unknowns",
        "master_class": "Fine-grained physical sub-classification",
        "stress_verdict": "Track A validation outcome (GOLD_6D_VERIFIED, GOLD_5D_VERIFIED, FRONTIER_HIGH_VALUE, etc.)",
        "in_gold_verified": f"True for all {n_gold} Track A DR3 Gold candidates ({n_g6} Gold-6D + {n_g5} Gold-5D; 68 DR4-confirmed)",
        "in_frontier_13": f"True for all {n_fr} Track B Frontier high-reward discoveries",
        "is_method_benchmark": "True for methodological benchmarks (1-450 Perseus wave, 1-705 dust window)",
        "n_stars": "Total hierarchical member count (including descendant sub-clusters)",
        "ra_deg": "Median Gaia DR3 Right Ascension (ICRS)",
        "dec_deg": "Median Gaia DR3 Declination (ICRS)",
        "glon_deg": "Median Galactic longitude l",
        "glat_deg": "Median Galactic latitude b",
        "r50_arcmin": "Angular half-number radius",
        "r50_pc": "Physical half-number radius at d_iso",
        "r_core_pc": "2D truncated Plummer MLE core radius",
        "plummer_ks_p": "1-sample KS p-value against best-fit 2D Plummer radial profile",
        "dist_iso_kpc": "MIST v1.2 isochrone heliocentric distance",
        "rg_iso_kpc": "Galactocentric cylindrical radius R_G at d_iso (R_sun = 8.178 kpc)",
        "zg_iso_kpc": "Galactocentric vertical height Z_G at d_iso (Z_sun = 0.0208 kpc)",
        "age_gyr": "Best-fit continuous phase>=0 MIST v1.2 isochrone age (cosmologically capped at 12.6 Gyr)",
        "age_lo_gyr": "Lower bound of profiled plausible MIST age interval",
        "age_hi_gyr": "Upper bound of profiled plausible MIST age interval",
        "age_flag": "Age constraint flag (constrained, old_grid_bound, or ms_unconstrained)",
        "feh_iso": "Best-fit MIST v1.2 metallicity [Fe/H] (anchored to spectroscopic [Fe/H] where available)",
        "av_iso": "Best-fit MIST v1.2 V-band extinction A_V",
        "cmd_resid_mag": "Median orthogonal CMD color residual Delta_c relative to best-fit MIST isochrone",
        "p_cmd_perm": "300x local-field CMD permutation p-value (min 1/301 = 0.0033)",
        "sigma_core_field_pm": "Conservative exact untruncated Gaia DR3 elliptical 5D local member-only surface-density contrast (G <= G_75; Gehrels 1-sigma lower limit if k_bg=0)",
        "contrast_is_lower_limit": "True when exact untruncated control annulus contains k_bg = 0 5D field stars (Gehrels lambda_UL=1.841 lower limit)",
        "z_lima_5d": "Signed Li & Ma (1983) on/off Poisson significance from total on-region counts N_on (sigma)",
        "delta_ag_dust": "Parallax-matched extinction offset Delta A_G = A_G(cluster) - A_G(annulus); negative flags dust windows",
        "p_mass_seg": "1-sided Mann-Whitney U p-value for 2D radial mass segregation (brighter vs fainter half)",
        "astrometry_clean": "True if median visibility_periods >= 11, excess_noise <= 0.5 mas, ipd_harmonic <= 0.10, RUWE <= 1.25",
        "n_spec_rv": "Total unique members with spectroscopic radial velocity (Gaia RVS + GALAH + DESI + APOGEE + LAMOST)",
        "spec_rv_med": "Median spectroscopic heliocentric radial velocity",
        "spec_rv_mad": "1.4826 * MAD spectroscopic RV dispersion",
        "r_peri_kpc": "Pericentric distance from +/-1 Gyr galax MilkyWayPotential2022 orbit integration (200x MC)",
        "r_apo_kpc": "Apocentric distance from galax MilkyWayPotential2022 orbit integration",
        "ecc": "Orbital eccentricity (r_apo - r_peri) / (r_apo + r_peri)",
        "z_max_kpc": "Maximum vertical excursion |Z|_max along +/-1 Gyr orbit",
        "E_1e5_km2s2": "Specific total orbital energy in 10^5 km^2 s^-2",
        "L_Z_pro_kpckms": "Prograde-positive vertical angular momentum L_Z",
        "dyn_population": "Dynamical population assignment (Thin Disk, Outer Thin Disk, Thick Disk / Transition, Halo / Inner-Halo)",
    }
    for k, desc in col_desc.items():
        schema_lines.append(f"| `{k}` | {UNITS.get(k, '---')} | {desc} |")
    (OUT / "SCHEMA.md").write_text("\n".join(schema_lines) + "\n")

    print(f"Built Zenodo release package in {OUT} ({len(manifest)} data files):")
    for m in manifest:
        print(f"  {m['filename']:55s} {m['rows']:7d} rows x {m['cols']:3d} cols  ({m['size_mb']:.2f} MB)")


if __name__ == "__main__":
    main()
