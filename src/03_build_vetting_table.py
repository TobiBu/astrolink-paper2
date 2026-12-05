#!/usr/bin/env python3
"""Build the enriched Phase 1 vetting tables combining DR3 AstroLink hierarchy and SHBoost."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("ASTROPY_CONFIG_DIR", "/tmp/astropy_cfg")
os.environ.setdefault("ASTROPY_CACHE_DIR", "/tmp/astropy_cache")
Path(os.environ["ASTROPY_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["ASTROPY_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


def mad_std(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    med = np.median(arr)
    return float(1.4826 * np.median(np.abs(arr - med)))


def decode_col(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return series.map(
            lambda x: x.decode("utf-8").strip()
            if isinstance(x, (bytes, bytearray))
            else (x.strip() if isinstance(x, str) else x)
        )
    return series


def build_ancestor_lookup(full_cl_df: pd.DataFrame) -> dict[str, str]:
    """Map each matched cluster_id to a concise summary string of its literature matches."""
    name_cols = [c for c in full_cl_df.columns if ": cluster_name" in c]
    lookup: dict[str, str] = {}
    for _, row in full_cl_df.iterrows():
        cid = str(row["cluster_id"]).strip()
        hits = []
        for nc in name_cols:
            prefix = nc.split(" : ")[0]
            rc = nc.replace(": cluster_name", ": relationship_classification")
            jc = nc.replace(": cluster_name", ": jaccard_s_c_eq_s_a")
            tc = nc.replace(": cluster_name", ": cluster_type")
            if int(row[rc]) != 8 and float(row[jc]) > 0.0:
                short_cat = {
                    "Hunt & Reffert 2024": "HR24",
                    "UCC": "UCC",
                    "Vasiliev & Baumgardt 2021": "VB21",
                    "Battaglia et al. 2021": "B21",
                    "galstreams": "GS",
                }.get(prefix, prefix)
                hits.append(f"{short_cat}:{row[nc]}({row[tc]})")
        if hits:
            lookup[cid] = "; ".join(hits)
    return lookup


def nearest_matched_ancestor(cid: str, match_lookup: dict[str, str]) -> tuple[str, str]:
    parts = cid.split("-")
    for k in range(len(parts) - 1, 0, -1):
        anc = "-".join(parts[:k])
        if anc in match_lookup:
            return anc, match_lookup[anc]
    return "", ""


def main() -> None:
    cl_v2 = RAW_DIR / "astrolink_gdr3_v2" / "astrolink_cluster_catalogue.fits"
    full_cl = Table.read(cl_v2 if cl_v2.exists() else (RAW_DIR / "astrolink_cluster_catalogue.fits")).to_pandas()
    for col in full_cl.columns:
        full_cl[col] = decode_col(full_cl[col])
    full_cl["cluster_id"] = full_cl["cluster_id"].astype(str).str.strip()
    match_lookup = build_ancestor_lookup(full_cl)

    unk_cl = pd.read_parquet(PROC_DIR / "dr3_unknown_clusters.parquet")
    sh_stars = pd.read_parquet(PROC_DIR / "dr3_unknown_shboost_stars.parquet")
    unk_cl["cluster_id"] = unk_cl["cluster_id"].astype(str).str.strip()
    sh_stars["cluster_id"] = sh_stars["cluster_id"].astype(str).str.strip()

    # Check output flag values for transparency
    flag_summary = {}
    for fc in ["xgb_met_outputflag", "xgb_av_outputflag", "xgb_logteff_outputflag", "xgb_logg_outputflag", "dist_flag"]:
        if fc in sh_stars.columns:
            flag_summary[fc] = sh_stars[fc].astype(str).value_counts().head(10).to_dict()
    print("SHBoost flag distributions:", json.dumps(flag_summary, indent=2))

    grouped = dict(tuple(sh_stars.groupby("cluster_id")))

    rows = []
    for _, cl in unk_cl.iterrows():
        cid = cl["cluster_id"]
        parts = cid.split("-")
        depth = len(parts)
        parent_id = "-".join(parts[:-1]) if depth > 1 else ""
        top_group = "-".join(parts[:2]) if depth >= 2 else cid
        anc_id, anc_matches = nearest_matched_ancestor(cid, match_lookup)

        n_stars = int(cl["n_stars"])
        n_direct = int(cl.get("n_stars_direct", n_stars))
        sig = float(cl["significance_value"])
        sub = grouped.get(cid)
        n_sh = len(sub) if sub is not None else 0
        frac = n_sh / n_stars if n_stars > 0 else 0.0

        def stats(col_name: str, need_mad: bool = True) -> tuple[float, float]:
            if sub is None or n_sh == 0 or col_name not in sub.columns:
                return (np.nan, np.nan)
            vals = pd.to_numeric(sub[col_name], errors="coerce").to_numpy(dtype=float)
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                return (np.nan, np.nan)
            med = float(np.median(fin))
            mad = mad_std(fin) if (need_mad and len(fin) >= 2) else np.nan
            return (med, mad)

        met_med, met_mad = stats("xgb_met")
        av_med, av_mad = stats("xgb_av")
        logt_med, _ = stats("xgb_logteff", need_mad=False)
        logg_med, _ = stats("xgb_logg", need_mad=False)
        mass_med, _ = stats("xgb_mass", need_mad=False)
        dist_med, dist_mad = stats("dist")
        xg_med, _ = stats("xg", need_mad=False)
        yg_med, _ = stats("yg", need_mad=False)
        zg_med, zg_mad = stats("zg")
        rg_med, _ = stats("rg", need_mad=False)
        vphig_med, vphig_mad = stats("vphig")
        vrg_med, _ = stats("vrg", need_mad=False)
        vzg_med, vzg_mad = stats("vzg")
        bprp0_med, bprp0_mad = stats("bprp0")
        mg0_med, mg0_mad = stats("mg0")

        # Approximate Galactic (l, b) from Galactocentric (xg, yg, zg) with Sun at (-8.2, 0, 0)
        if np.isfinite(xg_med) and np.isfinite(yg_med) and np.isfinite(zg_med):
            dx = xg_med + 8.2
            dy = yg_med
            dz = zg_med
            d_helio = np.sqrt(dx * dx + dy * dy + dz * dz)
            glon_approx = float(np.degrees(np.arctan2(dy, dx)) % 360.0) if d_helio > 0 else np.nan
            glat_approx = float(np.degrees(np.arcsin(np.clip(dz / d_helio, -1.0, 1.0)))) if d_helio > 0 else np.nan
        else:
            glon_approx, glat_approx = np.nan, np.nan

        # Count stars with 6D kinematics (finite vphig)
        n_6d = 0
        if sub is not None and "vphig" in sub.columns:
            n_6d = int(np.isfinite(pd.to_numeric(sub["vphig"], errors="coerce")).sum())

        # Automated triage hint (physically grounded: halo Z/R/kinematics or metal-poor)
        is_isolated = depth == 2 and anc_id == ""
        is_halo_pos = (np.isfinite(zg_med) and abs(zg_med) > 1.5) or (np.isfinite(rg_med) and rg_med > 14.0)
        is_halo_vel = n_6d >= 3 and np.isfinite(vphig_med) and (vphig_med > -120.0)
        is_metal_poor = np.isfinite(met_med) and met_med < -0.7
        is_halo_or_mp = is_halo_pos or is_halo_vel or is_metal_poor

        if n_sh < 5:
            triage = "low_shboost_isolated" if is_isolated else "low_shboost_nested"
        elif is_isolated and is_halo_or_mp:
            triage = "priority_halo_or_mp_isolated"
        elif (not is_isolated) and is_halo_or_mp:
            triage = "halo_or_mp_nested"
        elif is_isolated:
            triage = "disk_isolated"
        else:
            triage = "disk_nested"

        def r(val: float, digits: int = 3) -> float | str:
            return round(val, digits) if np.isfinite(val) else ""

        rows.append(
            {
                "cluster_id": cid,
                "triage_hint": triage,
                "significance_S": round(sig, 3),
                "n_stars": n_stars,
                "n_stars_direct": n_direct,
                "n_shboost": n_sh,
                "shboost_frac": round(frac, 3),
                "n_6d_vel": n_6d,
                "depth": depth,
                "top_group": top_group,
                "matched_ancestor_id": anc_id,
                "matched_ancestor_info": anc_matches,
                "glon_approx_deg": r(glon_approx, 2),
                "glat_approx_deg": r(glat_approx, 2),
                "dist_kpc_med": r(dist_med, 3),
                "dist_kpc_mad": r(dist_mad, 3),
                "xg_kpc_med": r(xg_med, 3),
                "yg_kpc_med": r(yg_med, 3),
                "rg_kpc_med": r(rg_med, 3),
                "zg_kpc_med": r(zg_med, 3),
                "met_med": r(met_med, 3),
                "met_mad": r(met_mad, 3),
                "av_med": r(av_med, 3),
                "av_mad": r(av_mad, 3),
                "logteff_med": r(logt_med, 3),
                "logg_med": r(logg_med, 3),
                "mass_med": r(mass_med, 3),
                "bprp0_med": r(bprp0_med, 3),
                "mg0_med": r(mg0_med, 3),
                "vphig_med": r(vphig_med, 1),
                "vphig_mad": r(vphig_mad, 1),
                "vzg_med": r(vzg_med, 1),
                "vzg_mad": r(vzg_mad, 1),
                "simbad_vizier_check": "",
                "arxiv_check": "",
                "classification": "",
                "notes": "",
            }
        )

    master = pd.DataFrame(rows)
    # Numeric version for Parquet
    num_cols = [
        "glon_approx_deg", "glat_approx_deg", "dist_kpc_med", "dist_kpc_mad",
        "xg_kpc_med", "yg_kpc_med", "rg_kpc_med", "zg_kpc_med", "met_med", "met_mad", "av_med", "av_mad",
        "logteff_med", "logg_med", "mass_med", "bprp0_med", "mg0_med",
        "vphig_med", "vphig_mad", "vzg_med", "vzg_mad",
    ]
    master_num = master.copy()
    for nc in num_cols:
        master_num[nc] = pd.to_numeric(master_num[nc], errors="coerce")

    master_num.to_parquet(PROC_DIR / "dr3_unknown_vetting_master.parquet", index=False)
    master.to_csv(PROC_DIR / "dr3_unknown_vetting_master.csv", index=False)

    # Priority subset 1: Isolated halo / metal-poor with >=5 SHBoost stars
    prio_halo = master.loc[master["triage_hint"] == "priority_halo_or_mp_isolated"].sort_values(
        ["significance_S", "n_shboost"], ascending=[False, False]
    )
    prio_halo.to_csv(PROC_DIR / "dr3_unknown_priority_halo_mp.csv", index=False)

    # Priority subset 1b: Broad Halo / Metal-Poor / Distant candidates (for Halo_MetalPoor_Distant tab)
    halo_broad_mask = (
        (master_num["zg_kpc_med"].abs() > 1.0)
        | (master_num["dist_kpc_med"] > 8.0)
        | (master_num["rg_kpc_med"] > 14.0)
        | (master_num["met_med"] < -0.6)
    )
    halo_broad = master.loc[halo_broad_mask].sort_values(
        ["n_shboost", "significance_S"], ascending=[False, False]
    )
    halo_broad.to_csv(PROC_DIR / "dr3_unknown_halo_mp_distant.csv", index=False)

    # Priority subset 2: High-S isolated clusters (including low-SHBoost / faint distant candidates!)
    prio_iso = master.loc[master["depth"] == 2].sort_values(
        ["significance_S", "n_stars"], ascending=[False, False]
    )
    prio_iso.to_csv(PROC_DIR / "dr3_unknown_isolated_all.csv", index=False)

    # Priority subset 3: Top nested substructures (e.g. LMC/SMC/complex substructures)
    prio_nested = master.loc[master["depth"] > 2].sort_values(
        ["significance_S", "n_stars"], ascending=[False, False]
    )
    prio_nested.to_csv(PROC_DIR / "dr3_unknown_nested_all.csv", index=False)

    report = {
        "n_unknown_clusters": int(len(master)),
        "n_with_shboost_ge1": int((master["n_shboost"] >= 1).sum()),
        "n_with_shboost_ge5": int((master["n_shboost"] >= 5).sum()),
        "n_with_shboost_ge20": int((master["n_shboost"] >= 20).sum()),
        "total_shboost_matched_rows": int(len(sh_stars)),
        "triage_counts": master["triage_hint"].value_counts().to_dict(),
        "top_groups": master["top_group"].value_counts().head(10).to_dict(),
        "flag_summary": flag_summary,
    }
    (REPORTS_DIR / "phase1_shboost_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== Phase 1 Enriched Vetting Summary ===")
    print(json.dumps(report, indent=2))
    print("\nTop 15 Priority Isolated Halo / Metal-Poor Unknown Clusters:")
    cols_show = ["cluster_id", "significance_S", "n_stars", "n_shboost", "dist_kpc_med", "zg_kpc_med", "met_med", "met_mad", "av_med", "vphig_med"]
    print(prio_halo[cols_show].head(15).to_string(index=False))
    print("\nTop 15 Isolated Unknown Clusters Overall (by Significance):")
    print(prio_iso[["cluster_id", "triage_hint", "significance_S", "n_stars", "n_shboost", "dist_kpc_med", "met_med", "av_med"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
