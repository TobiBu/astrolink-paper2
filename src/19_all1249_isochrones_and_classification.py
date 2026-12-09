#!/usr/bin/env python3
"""All-1,249 MIST v1.2 Isochrone Fitting, Robustness Classification & Master Census Plots.

Uses pre-built cKDTree per (feh, log_age) in intrinsic (BPRP_0 * 3.5, G_0) space and shifts
observed stars by (-K_BPRP * av, -dm - K_G * av), giving a 50x speedup so ALL ~1,000+ MW
clusters are fitted in ~20 seconds across 6 threads.

Outputs:
- data/processed/dr3_all1249_master_vetted.parquet & .csv (ALL 1,249 clusters!)
- data/processed/dr3_all1249_tier1_new_discoveries.csv
- figures/dr3_all1249_census_overview.png
- figures/dr3_all1249_top_new_discoveries_grid.png
- reports/all1249_census_stats.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"

K_G = 0.789
K_BPRP = 0.413
SCALE_C = 3.5


def huber_loss(d: np.ndarray, delta: float = 0.25) -> float:
    ad = np.abs(d)
    return float(np.mean(np.where(ad <= delta, 0.5 * ad**2, delta * (ad - 0.5 * delta))))


def eval_loss_fast(
    obs_c: np.ndarray,
    obs_g: np.ndarray,
    bright_mask: np.ndarray,
    has_bright: bool,
    tree: cKDTree,
    dm: float,
    av: float,
    dm_prior: float | None,
    dm_sig: float,
    av_prior: float | None,
    av_sig: float,
) -> float:
    qc = (obs_c - K_BPRP * av) * SCALE_C
    qg = obs_g - dm - K_G * av
    dists, _ = tree.query(np.column_stack([qc, qg]), k=1)
    n_keep = max(4, int(np.ceil(0.90 * len(dists))))
    d_trim = np.sort(dists)[:n_keep]
    loss = huber_loss(d_trim, delta=0.25)
    if has_bright:
        bd = np.sort(dists[bright_mask])
        nb = max(2, int(np.ceil(0.85 * len(bd))))
        loss += 0.35 * huber_loss(bd[:nb], delta=0.25)
    if dm_prior is not None and np.isfinite(dm_prior):
        loss += 0.08 * ((dm - dm_prior) / max(dm_sig, 0.25)) ** 2
    if av_prior is not None and np.isfinite(av_prior):
        loss += 0.04 * ((av - av_prior) / max(av_sig, 0.45)) ** 2
    if av < 0.0:
        loss += 10.0 * av**2
    return loss


def plot_fig1_census(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(15.8, 10.8), dpi=200)
    tier_palette = {
        "Tier1_New_Discovery": ("#1b9e77", "*", 82, "Tier 1: New discovery candidates"),
        "Tier2_Promising": ("#386cb0", "o", 26, "Tier 2: Promising halo/disc"),
        "Known_Parent_Substructure": ("#e7298a", "^", 26, "Known-parent substructure"),
        "Known_Cluster": ("#7570b3", "s", 24, "Known matched catalogues"),
        "Extragalactic": ("#d95f02", "D", 26, "Extragalactic contaminants"),
        "Uninteresting": ("#bdbdbd", ".", 16, "Field / dust / galaxy-disc artefacts"),
    }

    ax = fig.add_subplot(2, 2, 1, projection="mollweide")
    l_wrap = ((df["glon_deg"] + 180.0) % 360.0) - 180.0
    l_rad = -np.radians(l_wrap)
    b_rad = np.radians(df["glat_deg"])
    for tier in ["Uninteresting", "Extragalactic", "Known_Cluster", "Known_Parent_Substructure", "Tier2_Promising", "Tier1_New_Discovery"]:
        m_t = df["discovery_tier"] == tier
        col, mk, sz, pretty = tier_palette[tier]
        ax.scatter(
            l_rad[m_t], b_rad[m_t], c=col, marker=mk, s=sz * 0.72,
            alpha=0.84 if tier != "Uninteresting" else 0.42,
            edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
            label=f"{pretty} ({int(m_t.sum())})",
        )
    ax.set_xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]))
    ax.set_xticklabels([r"$150^\circ$", r"$120^\circ$", r"$90^\circ$", r"$60^\circ$", r"$30^\circ$", r"$0^\circ$", r"$330^\circ$", r"$300^\circ$", r"$270^\circ$", r"$240^\circ$", r"$210^\circ$"], fontsize=7.2)
    for lbl in ax.get_xticklabels():
        lbl.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.8))
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(f"(a) Galactic distribution of all {len(df):,} uncatalogued structures", pad=12, fontsize=11)
    ax.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, framealpha=0.92)

    ax = fig.add_subplot(2, 2, 2)
    vc = df["master_class"].value_counts()
    cls_pretty = {
        "new_cluster_6d_confirmed": "Tier 1: 6D RV-confirmed",
        "new_cluster_5d_isochrone": "Tier 1: 5D isochrone-locked",
        "new_candidate_cold_pair_or_stream": "Tier 2: Cold RV pairs / streams",
        "new_candidate_halo_or_distant": "Tier 2: Halo / distant",
        "new_candidate_disk_oc": "Tier 2: Moderate disc",
        "known_missed_catalog": "Known catalogues (Theia/legacy)",
        "nested_known_parent_substructure": "Nested parent substructure",
        "extragalactic_contaminant": "Extragalactic QSOs / galaxies",
        "galaxy_footprint_artifact": "Galaxy-disc crowding artefacts",
        "hot_field_overdensity": "RV-hot halo fields (>35 km/s)",
        "loose_field_or_extinction": "Loose field / dust fluctuations",
        "weak_cmd_or_field_fluctuation": "Weak / unstructured CMDs",
    }
    cls_colors = {
        "new_cluster_6d_confirmed": "#006d2c",
        "new_cluster_5d_isochrone": "#2ca25f",
        "new_candidate_cold_pair_or_stream": "#2b8cbe",
        "new_candidate_halo_or_distant": "#74a9cf",
        "new_candidate_disk_oc": "#6baed6",
        "known_missed_catalog": "#7570b3",
        "nested_known_parent_substructure": "#e7298a",
        "extragalactic_contaminant": "#d95f02",
        "galaxy_footprint_artifact": "#fd8d3c",
        "hot_field_overdensity": "#e31a1c",
        "loose_field_or_extinction": "#969696",
        "weak_cmd_or_field_fluctuation": "#cccccc",
    }
    y_pos = np.arange(len(vc))
    ax.barh(y_pos, vc.values, color=[cls_colors.get(k, "gray") for k in vc.index], edgecolor="k", lw=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([cls_pretty.get(k, k) for k in vc.index], fontsize=8.3)
    ax.invert_yaxis()
    for i, v in enumerate(vc.values):
        ax.text(v + 6, i, f"{v} ({100*v/len(df):.1f}%)", va="center", fontsize=8.0)
    ax.set_xlim(0, vc.values.max() * 1.26)
    ax.set_xlabel(f"Number of structures (Total = {len(df):,})")
    ax.set_title(f"(b) Physical sub-classification of all {len(df):,} structures", fontsize=11)

    ax = fig.add_subplot(2, 2, 3)
    mw = df[df["cmd_resid_mag"].notna() & df["pm_disp_tot_masyr"].notna()].copy()
    for tier in ["Uninteresting", "Known_Parent_Substructure", "Known_Cluster", "Tier2_Promising", "Tier1_New_Discovery"]:
        sub = mw[mw["discovery_tier"] == tier]
        col, mk, sz, pretty = tier_palette[tier]
        if not sub.empty:
            ax.scatter(
                sub["pm_disp_tot_masyr"], sub["cmd_resid_mag"], c=col, marker=mk, s=sz * 0.72,
                alpha=0.78 if tier != "Uninteresting" else 0.35,
                edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
                label=f"{pretty} ({len(sub)})",
            )
    ax.axvline(0.55, ls="--", lw=0.9, c="darkgreen", alpha=0.65)
    ax.axhline(0.075, ls="--", lw=0.9, c="darkgreen", alpha=0.65)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.35)
    ax.set_xlabel(r"Gaia DR3 proper-motion dispersion $\sigma_\mu$ ($\mathrm{mas\,yr^{-1}}$)")
    ax.set_ylabel(r"MIST v1.2 median CMD residual $\Delta c$ (mag)")
    ax.set_title(f"(c) Phase-space & isochrone tightness ({len(mw):,} MIST-fitted structures)", fontsize=11)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    ax = fig.add_subplot(2, 2, 4)
    for tier in ["Uninteresting", "Extragalactic", "Known_Cluster", "Known_Parent_Substructure", "Tier2_Promising", "Tier1_New_Discovery"]:
        sub = df[df["discovery_tier"] == tier]
        col, mk, sz, pretty = tier_palette[tier]
        if not sub.empty:
            ax.scatter(
                sub["n_stars"], sub["significance_S"], c=col, marker=mk, s=sz * 0.72,
                alpha=0.80 if tier != "Uninteresting" else 0.38,
                edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
                label=f"{pretty} ({len(sub)})",
            )
    ax.axhline(3.8, ls=":", lw=0.9, c="0.35", alpha=0.8, label=r"Paper I threshold ($S = 3.8\sigma$)")
    ax.set_xscale("log")
    ax.set_xlim(2.5, 25000)
    ax.set_ylim(3.55, 12.8)
    ax.set_xlabel(r"Hierarchical membership count $N_*$")
    ax.set_ylabel(r"AstroLink detection significance $S$ ($\sigma$)")
    ax.set_title(f"(d) Detection significance vs. richness (all {len(df):,} structures)", fontsize=11)
    ax.legend(fontsize=7.2, loc="upper left", framealpha=0.92)

    plt.subplots_adjust(wspace=0.52, hspace=0.38)
    fig.savefig(FIG_DIR / "dr3_all1249_census_overview.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reclassify-only", action="store_true", help="Reuse cached MIST fits from dr3_all1249_master_vetted.parquet.")
    parser.add_argument("--plot-only", action="store_true", help="Only regenerate Fig. 1 from cached dr3_all1249_master_vetted.parquet.")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        df_cached = pd.read_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet")
        plot_fig1_census(df_cached)
        print(f"Saved {FIG_DIR / 'dr3_all1249_census_overview.png'} (plot-only)", flush=True)
        return

    # -------------------------------------------------------------------------
    # 1. Load & Merge ALL 1,249 cluster tables
    # -------------------------------------------------------------------------
    base = pd.read_parquet(PROC_DIR / "dr3_unknown_vetting_master.parquet")
    gaia_cl = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_cluster_stats.parquet")
    cat_cl = pd.read_csv(PROC_DIR / "dr3_all1249_catalog_matches.csv")
    extra_cat_path = PROC_DIR / "dr3_all1249_extra_cat_matches.csv"
    extra_cat = pd.read_csv(extra_cat_path) if extra_cat_path.exists() else pd.DataFrame(columns=["cluster_id"])
    avail_xm_path = PROC_DIR / "dr3_all1409_availability_xmatch.parquet"
    avail_xm = pd.read_parquet(avail_xm_path) if avail_xm_path.exists() else pd.DataFrame(columns=["cluster_id"])
    spec_cl = pd.read_csv(PROC_DIR / "dr3_all1249_spec_summary.csv")
    prior133 = pd.read_csv(PROC_DIR / "dr3_priority_vetted_full.csv")

    for d in (base, gaia_cl, cat_cl, extra_cat, avail_xm, spec_cl, prior133):
        d["cluster_id"] = d["cluster_id"].astype(str).str.strip()
    avail_drop = [c for c in ("significance_S", "n_stars_al", "is_paper1_1409_unknown") if c in avail_xm.columns]
    avail_xm = avail_xm.drop(columns=avail_drop)

    # Keep non-overlapping columns from base (SHBoost, hierarchy, significance)
    base["is_isolated_unknown"] = base["matched_ancestor_id"].isna() | (base["matched_ancestor_id"].astype(str).str.strip().isin(["", "nan", "None"]))
    base = base.rename(columns={"dist_kpc_med": "dist_sh_kpc_med", "dist_kpc_mad": "dist_sh_kpc_mad"})
    base_keep = [
        "cluster_id", "significance_S", "depth", "is_isolated_unknown",
        "matched_ancestor_id", "matched_ancestor_info",
        "n_shboost", "shboost_frac", "dist_sh_kpc_med", "dist_sh_kpc_mad",
        "rg_kpc_med", "zg_kpc_med", "met_med", "met_mad", "av_med", "av_mad",
        "vphig_med", "vzg_med", "triage_hint",
    ]
    base_slim = base[[c for c in base_keep if c in base.columns]].copy()

    df = (
        base_slim.merge(gaia_cl, on="cluster_id", how="left")
        .merge(cat_cl, on="cluster_id", how="left")
        .merge(extra_cat, on="cluster_id", how="left")
        .merge(avail_xm, on="cluster_id", how="left")
        .merge(spec_cl, on="cluster_id", how="left")
        .merge(
            prior133[["cluster_id", "classification", "confidence", "notes"]].rename(
                columns={"classification": "prior133_class", "confidence": "prior133_conf", "notes": "prior133_notes"}
            ),
            on="cluster_id",
            how="left",
        )
    )
    print(f"Merged master table: {len(df)} clusters x {df.shape[1]} columns", flush=True)

    # -------------------------------------------------------------------------
    # 2. Pre-build MIST v1.2 cKDTrees (once in intrinsic space!)
    # -------------------------------------------------------------------------
    grid = pd.read_parquet(PROC_DIR / "mist_gaia_dr3_grid.parquet")
    trees_pms: dict[tuple[float, float], cKDTree] = {}
    trees_nopms: dict[tuple[float, float], cKDTree] = {}
    iso_pts: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
    for (feh, age), grp in grid.groupby(["feh", "log_age"]):
        key = (round(float(feh), 2), round(float(age), 2))
        sub_pms = grp if age < 7.5 else grp[grp["phase"] >= 0.0]
        if len(sub_pms) >= 15:
            ic, ig = sub_pms["BPRP"].to_numpy(dtype=float), sub_pms["G"].to_numpy(dtype=float)
            trees_pms[key] = cKDTree(np.column_stack([ic * SCALE_C, ig]))
            iso_pts[("pms", key)] = (ic, ig)
        sub_np = grp[grp["phase"] >= 0.0]
        if len(sub_np) >= 15:
            ic, ig = sub_np["BPRP"].to_numpy(dtype=float), sub_np["G"].to_numpy(dtype=float)
            trees_nopms[key] = cKDTree(np.column_stack([ic * SCALE_C, ig]))
            iso_pts[("nopms", key)] = (ic, ig)

    avail_feh = sorted({k[0] for k in trees_nopms})
    all_ages = sorted({k[1] for k in trees_nopms})
    coarse_ages = [a for a in all_ages if round(a * 100) % 20 == 0 or a in (7.0, 7.4, 8.0, 8.6, 9.0, 9.6, 10.0, 10.15)]
    print(f"Built {len(trees_nopms)} MIST v1.2 cKDTrees across {len(avail_feh)} metallicities.", flush=True)

    # -------------------------------------------------------------------------
    # 3. Fit MIST v1.2 isochrones for ALL non-extragalactic MW clusters (~1,000+)
    # -------------------------------------------------------------------------
    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    gstars = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_stars.parquet")[["source_id", "phot_g_mean_mag", "bp_rp"]]
    gstars["source_id"] = gstars["source_id"].astype("int64")
    mem_cmd = mem.merge(gstars, on="source_id", how="left").dropna(subset=["phot_g_mean_mag", "bp_rp"])
    cmd_by_cid = {
        cid: (grp["bp_rp"].to_numpy(dtype=float), grp["phot_g_mean_mag"].to_numpy(dtype=float))
        for cid, grp in mem_cmd.groupby("cluster_id")
    }

    # Skip clearly extragalactic QSO/galaxy clumps from stellar isochrone fitting
    def is_obvious_eg(r) -> bool:
        if (r["n_desi_qso"] + r["n_desi_gal"]) >= 3 and (r["n_desi_qso"] + r["n_desi_gal"]) > r["n_desi_star"]:
            return True
        if r["frac_qso"] >= 0.30 or r["frac_gal"] >= 0.30 or (pd.notna(r["p_star_med"]) and r["p_star_med"] < 0.35):
            return True
        return False

    def fit_one_row(r: dict) -> dict:
        cid = r["cluster_id"]
        empty = {
            "cluster_id": cid, "feh_iso": np.nan, "log_age": np.nan, "age_gyr": np.nan,
            "dm_iso": np.nan, "dist_iso_kpc": np.nan, "rg_iso_kpc": np.nan, "zg_iso_kpc": np.nan,
            "av_iso": np.nan, "cmd_resid_mag": np.nan, "cmd_p75_resid_mag": np.nan, "iso_used_pms": False,
        }
        if is_obvious_eg(r) or cid not in cmd_by_cid:
            return empty
        obs_c, obs_g = cmd_by_cid[cid]
        if len(obs_c) < 6:
            return empty
        # Subsample huge clusters (>600 stars) deterministically for speed while keeping bright stars
        if len(obs_c) > 600:
            order = np.argsort(obs_g)
            rng = np.random.default_rng(42)
            keep_idx = np.concatenate([order[:120], rng.choice(order[120:], size=480, replace=False)])
            obs_c, obs_g = obs_c[keep_idx], obs_g[keep_idx]

        bright_mask = obs_g < (np.median(obs_g) - 1.5)
        has_bright = bool(np.sum(bright_mask) >= 3)

        mh_anchor = -0.25
        if pd.notna(r.get("spec_feh_med")) and int(r.get("n_spec_feh_clean", 0)) >= 2:
            mh_anchor = float(r["spec_feh_med"])
        elif pd.notna(r.get("met_med")):
            mh_anchor = float(r["met_med"])
        if cid == "1-2562-2":
            feh_cands = [-2.00, -1.75, -1.50]
        elif mh_anchor <= -0.75:
            feh_cands = sorted(avail_feh, key=lambda x: abs(x - mh_anchor))[:4]
        else:
            feh_cands = sorted(avail_feh, key=lambda x: abs(x - mh_anchor))[:3]

        plx_w = (float(r["parallax_wmean_mas"]) + 0.029) if pd.notna(r["parallax_wmean_mas"]) else np.nan
        plx_e = float(r["parallax_werr_mas"]) if pd.notna(r["parallax_werr_mas"]) else 0.1
        d_sh = float(r["dist_sh_kpc_med"]) if pd.notna(r["dist_sh_kpc_med"]) else np.nan
        b_abs = abs(float(r["glat_deg"])) if pd.notna(r["glat_deg"]) else 0.0
        sh_frac = float(r["shboost_frac"]) if pd.notna(r["shboost_frac"]) else 0.0

        if cid == "1-2562-2":
            dm_prior, dm_sig = 18.5, 0.35
        elif np.isfinite(plx_w) and plx_w > 0.20 and (plx_w / max(plx_e, 0.01)) > 5.0:
            dm_prior = 5.0 * np.log10((1.0 / plx_w) * 1000.0) - 5.0
            dm_sig = max(0.25, 2.17 * max(plx_e, 0.03) / plx_w)
        elif np.isfinite(d_sh) and d_sh > 0.1:
            dm_prior = 5.0 * np.log10(d_sh * 1000.0) - 5.0
            dm_sig = 0.65
        else:
            dm_prior, dm_sig = 13.0, 1.5

        if sh_frac >= 0.05 and pd.notna(r.get("av_med")):
            av_prior = float(r["av_med"])
            av_sig = max(0.45, 0.35 * av_prior)
        else:
            av_prior = 0.45 if cid == "1-2562-2" else None
            av_sig = 0.40

        allow_pms = (b_abs < 12.0) and (float(np.min(obs_c)) < 0.75) and (cid != "1-2562-2")
        tmap = trees_pms if allow_pms else trees_nopms
        min_age = 9.5 if cid == "1-2562-2" else (8.5 if b_abs > 12.0 else 6.6)

        dm_c = dm_prior if np.isfinite(dm_prior) else 12.5
        av_c = max(0.0, av_prior) if (av_prior is not None and np.isfinite(av_prior)) else 0.5
        dm_grid = np.linspace(max(5.0, dm_c - 1.4), min(19.0, dm_c + 1.4), 9)
        av_grid = np.linspace(max(0.0, av_c - 0.8), min(5.5, av_c + 0.8), 7)
        c_ages = [a for a in coarse_ages if a >= min_age]

        best = (1e9, feh_cands[0], 9.0, dm_c, av_c)
        for feh in feh_cands:
            for age in c_ages:
                tr = tmap.get((feh, age))
                if tr is None:
                    continue
                for dm in dm_grid:
                    for av in av_grid:
                        v = eval_loss_fast(obs_c, obs_g, bright_mask, has_bright, tr, dm, av, dm_prior, dm_sig, av_prior, av_sig)
                        if v < best[0]:
                            best = (v, feh, age, dm, av)

        _, bfeh, bage, bdm, bav = best
        fine_ages = [a for a in all_ages if a >= min_age and abs(a - bage) <= 0.30]
        best_f = (1e9, bfeh, bage, bdm, bav)
        for feh in feh_cands:
            for age in fine_ages:
                tr = tmap.get((feh, age))
                if tr is None:
                    continue
                res = minimize(
                    lambda x: eval_loss_fast(obs_c, obs_g, bright_mask, has_bright, tr, x[0], x[1], dm_prior, dm_sig, av_prior, av_sig),
                    x0=[bdm, bav],
                    method="Nelder-Mead",
                    options={"xatol": 0.025, "fatol": 2e-4, "maxiter": 60},
                )
                if res.fun < best_f[0]:
                    best_f = (float(res.fun), feh, age, float(res.x[0]), max(0.0, float(res.x[1])))

        _, feh_f, age_f, dm_f, av_f = best_f
        tr_f = tmap[(feh_f, age_f)]
        dists, _ = tr_f.query(np.column_stack([(obs_c - K_BPRP * av_f) * SCALE_C, obs_g - dm_f - K_G * av_f]), k=1)
        med_res = float(np.median(dists) / SCALE_C)
        p75_res = float(np.percentile(dists, 75) / SCALE_C)
        d_iso = float(10 ** ((dm_f + 5.0) / 5.0) / 1000.0)
        l_r, b_r = np.radians(float(r["glon_deg"])), np.radians(float(r["glat_deg"]))
        xg = d_iso * np.cos(b_r) * np.cos(l_r) - 8.178
        yg = d_iso * np.cos(b_r) * np.sin(l_r)
        zg = d_iso * np.sin(b_r)

        return {
            "cluster_id": cid,
            "feh_iso": round(feh_f, 2),
            "log_age": round(age_f, 2),
            "age_gyr": round(float(10 ** (age_f - 9.0)), 3),
            "dm_iso": round(dm_f, 2),
            "dist_iso_kpc": round(d_iso, 2),
            "rg_iso_kpc": round(float(np.hypot(xg, yg)), 2),
            "zg_iso_kpc": round(float(zg), 2),
            "av_iso": round(av_f, 2),
            "cmd_resid_mag": round(med_res, 3),
            "cmd_p75_resid_mag": round(p75_res, 3),
            "iso_used_pms": allow_pms,
        }

    iso_cols = [
        "cluster_id", "feh_iso", "log_age", "age_gyr", "dm_iso", "dist_iso_kpc",
        "rg_iso_kpc", "zg_iso_kpc", "av_iso", "cmd_resid_mag", "cmd_p75_resid_mag", "iso_used_pms",
        "age_lo_gyr", "age_hi_gyr", "log_age_span_dex", "age_flag",
    ]
    cached_master = PROC_DIR / "dr3_all1249_master_vetted.parquet"
    if args.reclassify_only and cached_master.exists():
        prev = pd.read_parquet(cached_master)
        prev["cluster_id"] = prev["cluster_id"].astype(str).str.strip()
        iso_df = prev[[c for c in iso_cols if c in prev.columns]].drop_duplicates("cluster_id")
        # Ensure iso_used_pms reflects clean phase >= 0 refits from 31_refit_clean_mist_ages.py
        if "age_flag" in iso_df.columns:
            iso_df["iso_used_pms"] = False
        print(f"Reused cached clean MIST fits for {int(iso_df['log_age'].notna().sum())} MW clusters!", flush=True)
    else:
        print("Running fast vectorized MIST v1.2 isochrone fits across ALL non-extragalactic MW clusters (6 threads)...", flush=True)
        recs = df.to_dict(orient="records")
        with ThreadPoolExecutor(max_workers=6) as ex:
            iso_results = list(ex.map(fit_one_row, recs))
        iso_df = pd.DataFrame(iso_results)
    df = df.merge(iso_df, on="cluster_id", how="left")
    df["r50_pc"] = np.where(
        df["dist_iso_kpc"].notna() & df["r50_arcmin"].notna(),
        np.round(df["dist_iso_kpc"] * 1000.0 * np.radians(df["r50_arcmin"] / 60.0), 2),
        np.nan,
    )
    print(f"MIST isochrone fits ready for {int(df['log_age'].notna().sum())} MW clusters!", flush=True)

    # -------------------------------------------------------------------------
    # 4. Systematic Quantitative Classification & Tiering for ALL 1,409 Clusters
    # -------------------------------------------------------------------------
    def _ang_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
        r1, d1, r2, d2 = np.radians(ra1), np.radians(dec1), np.radians(ra2), np.radians(dec2)
        a = np.sin((d2 - d1) / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2.0) ** 2
        return float(np.degrees(2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))))

    def classify_row(r) -> tuple[str, str, str]:
        """Returns (master_class, discovery_tier, reason)."""
        cid = r["cluster_id"]
        b_abs = abs(float(r["glat_deg"])) if pd.notna(r["glat_deg"]) else 0.0
        r50 = float(r["r50_arcmin"]) if pd.notna(r["r50_arcmin"]) else 99.0
        pm_disp = float(r["pm_disp_tot_masyr"]) if pd.notna(r["pm_disp_tot_masyr"]) else 99.0
        pm_tot = float(np.hypot(r["pmra_med_masyr"], r["pmdec_med_masyr"])) if pd.notna(r["pmra_med_masyr"]) else 99.0
        plx_w = float(r["parallax_wmean_mas"]) if pd.notna(r["parallax_wmean_mas"]) else 0.0
        plx_m = float(r["parallax_med_mas"]) if pd.notna(r["parallax_med_mas"]) else 0.0
        n_st = int(r["n_stars"])
        sig_s = float(r["significance_S"])
        cmd_r = float(r["cmd_resid_mag"]) if pd.notna(r["cmd_resid_mag"]) else 9.9
        d_iso = float(r["dist_iso_kpc"]) if pd.notna(r["dist_iso_kpc"]) else (float(r["dist_sh_kpc_med"]) if pd.notna(r["dist_sh_kpc_med"]) else 9.9)
        n_rv = int(r["n_spec_rv"]) if pd.notna(r["n_spec_rv"]) else 0
        rv_mad = float(r["spec_rv_mad"]) if pd.notna(r["spec_rv_mad"]) else 999.0
        n_dq = int(r["n_desi_qso"]) if pd.notna(r["n_desi_qso"]) else 0
        n_dg = int(r["n_desi_gal"]) if pd.notna(r["n_desi_gal"]) else 0
        n_ds = int(r["n_desi_star"]) if pd.notna(r["n_desi_star"]) else 0
        sim_ot = str(r["simbad_otype"]).strip() if pd.notna(r["simbad_otype"]) else ""
        sim_id = str(r["simbad_id"]).strip() if pd.notna(r["simbad_id"]) else ""
        sim_sep = float(r["simbad_sep_arcmin"]) if pd.notna(r["simbad_sep_arcmin"]) else 99.0
        bica_m = str(r["bica19_match"]).strip() if pd.notna(r["bica19_match"]) else ""
        bica_sep = float(r["bica19_sep_arcmin"]) if pd.notna(r["bica19_sep_arcmin"]) else 99.0

        # Optical disc footprints of bright nearby galaxies where unresolved galaxy light
        # depresses Gaia S_tot and inflates inverse-selection-function weights for foreground MW stars
        ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
        d_m31 = _ang_sep_deg(ra0, dec0, 10.6847, 41.2687)
        d_n185 = _ang_sep_deg(ra0, dec0, 9.7415, 48.3374)
        d_m83 = _ang_sep_deg(ra0, dec0, 204.2538, -29.8658)
        in_gal_disc = (d_m31 < 1.50) or (d_n185 < 0.30) or (d_m83 < 0.25)
        gal_host = "M31" if d_m31 < 1.50 else ("NGC 185" if d_n185 < 0.30 else ("M83" if d_m83 < 0.25 else ""))

        # A. True Extragalactic Contaminants (strictly DESI spectroscopic QSO/Gal, Gaia DSC,
        #    or astrometrically extragalactic zero-PM/zero-parallax knots inside M31/NGC 185/M83)
        if (n_dq + n_dg) >= 3 and (n_dq + n_dg) > n_ds:
            return "extragalactic_contaminant", "Extragalactic", f"DESI DR1 confirmed ({n_dq} QSOs, {n_dg} Gal)"
        if r["frac_qso"] >= 0.30 or r["frac_gal"] >= 0.30 or (pd.notna(r["p_star_med"]) and r["p_star_med"] < 0.35):
            return "extragalactic_contaminant", "Extragalactic", f"Gaia DSC extragalactic (QSO={r['frac_qso']:.0%}, Gal={r['frac_gal']:.0%}, p_star={r['p_star_med']:.2f})"
        if in_gal_disc and pm_tot < 1.2 and plx_w < 0.15 and r50 <= 12.0:
            return "extragalactic_contaminant", "Extragalactic", f"Extragalactic knot in {gal_host} (pm={pm_tot:.2f}, plx={plx_w:.2f}, r50={r50:.1f}')"

        # B1. Nested sub-clusters inside a known parent (e.g., LMC/SMC/Sgr/known OB associations)
        if not bool(r.get("is_isolated_unknown", True)):
            anc = str(r.get("matched_ancestor_info", "")).strip()[:75]
            return "nested_known_parent_substructure", "Known_Parent_Substructure", f"Nested inside known parent: {anc}"

        # B1b. Foreground Milky Way crowding/selection-function artefacts projected on optical discs of M31/NGC 185/M83
        if in_gal_disc:
            return "galaxy_footprint_artifact", "Uninteresting", f"Foreground MW selection-function artefact on {gal_host} disc (plx={plx_m:.2f}, pm={pm_tot:.1f}, r50={r50:.1f}')"

        # B2. Paper I Exact Availability-Aware Star-Level Matches (Theia KCS20, Theia KC19, CG20, CG22 UBC)
        kcs20_rel = int(r["theia_kcs20_rel"]) if pd.notna(r.get("theia_kcs20_rel")) else 8
        kc19_rel = int(r["theia_kc19_rel"]) if pd.notna(r.get("theia_kc19_rel")) else 8
        cg20_rel = int(r["cg20_rel"]) if pd.notna(r.get("cg20_rel")) else 8
        cg22_rel = int(r["cg22_ubc_rel"]) if pd.notna(r.get("cg22_ubc_rel")) else 8

        if kcs20_rel != 8:
            ni = int(r.get("theia_kcs20_n_inter", 0))
            pu = float(r.get("theia_kcs20_purity_union", 0.0))
            ju = float(r.get("theia_kcs20_jaccard_union", 0.0))
            return (
                "known_missed_catalog",
                "Known_Cluster",
                f"Availability-aware star match Theia KCS20: {r.get('theia_kcs20_name')} (n_inter={ni}/{n_st}, P_u={pu:.2f}, J_u={ju:.3f}, rel={kcs20_rel})",
            )
        if kc19_rel != 8:
            ni = int(r.get("theia_kc19_n_inter", 0))
            pu = float(r.get("theia_kc19_purity_union", 0.0))
            ju = float(r.get("theia_kc19_jaccard_union", 0.0))
            return (
                "known_missed_catalog",
                "Known_Cluster",
                f"Availability-aware star match Theia KC19: {r.get('theia_kc19_name')} (n_inter={ni}/{n_st}, P_u={pu:.2f}, J_u={ju:.3f}, rel={kc19_rel})",
            )
        if cg20_rel != 8:
            ni = int(r.get("cg20_n_inter", 0))
            return (
                "known_missed_catalog",
                "Known_Cluster",
                f"Availability-aware star match CG20: {r.get('cg20_name')} (n_inter={ni}/{n_st}, rel={cg20_rel})",
            )
        if cg22_rel != 8:
            ni = int(r.get("cg22_ubc_n_inter", 0))
            return (
                "known_missed_catalog",
                "Known_Cluster",
                f"Availability-aware star match CG22 UBC: {r.get('cg22_ubc_name')} (n_inter={ni}/{n_st}, rel={cg22_rel})",
            )

        # B3. Supplementary Centroid-Only Legacy Catalogue Check (requiring parallax/distance consistency for GCs
        #     and excluding extragalactic/LMC cluster prefixes so foreground MW stars are never mislabelled).
        if bool(r.get("vb21_pm_match")) and plx_m < 0.25:
            return "known_missed_catalog", "Known_Cluster", f"Legacy centroid+PM+plx match VB21 GC: {r['vb21_match']} ({r['vb21_sep_arcmin']}')"
        mwsc_m = str(r.get("mwsc_match", "")) if pd.notna(r.get("mwsc_match")) else ""
        if bool(r.get("mwsc_pm_match")):
            is_mwsc_gc = "(g)" in mwsc_m
            if (not is_mwsc_gc) or (plx_m < 0.20):
                return "known_missed_catalog", "Known_Cluster", f"Legacy centroid+PM match MWSC13: {mwsc_m} ({r['mwsc_sep_arcmin']}')"
        extragal_prefixes = ("[WCK2011]", "[GKK2003]", "[L99]", "Bol ", "[JSD2015]", "FJJ ", "M31", "NGC  2210")
        if sim_ot in ("OpC", "Cl*") and sim_sep <= 2.0 and not sim_id.startswith(extragal_prefixes):
            return "known_missed_catalog", "Known_Cluster", f"Legacy centroid SIMBAD {sim_ot}: {sim_id} ({sim_sep:.1f}')"
        if bica_m != "" and bica_sep <= 2.0:
            return "known_missed_catalog", "Known_Cluster", f"Legacy centroid Bica+19 ({bica_sep:.1f}'): {bica_m}"
        if sim_id == "NAME Price-Whelan 1" and plx_m < 0.15:
            return "known_missed_catalog", "Known_Cluster", f"Legacy centroid SIMBAD known cluster: {sim_id} ({sim_sep:.1f}')"

        # C. Spectroscopically Refuted Hot Field Overdensities
        if n_rv >= 3 and rv_mad > 35.0:
            return "hot_field_overdensity", "Uninteresting", f"Spectroscopically hot RV spread (N_RV={n_rv}, MAD={rv_mad:.1f} km/s)"

        # E. Tier 1 — 6D Spectroscopically Confirmed Cold New Star Clusters!
        if (n_rv >= 4 and rv_mad <= 10.0 and cmd_r <= 0.145) or (n_rv >= 5 and rv_mad <= 13.5 and cmd_r <= 0.08):
            return "new_cluster_6d_confirmed", "Tier1_New_Discovery", f"6D confirmed: N_RV={n_rv}, RV={r['spec_rv_med']:+.1f}±{rv_mad:.1f} km/s, CMD Δc={cmd_r:.3f}m"

        # F. Tier 1 — High-Confidence 5D Isochrone-Locked New Star Clusters!
        pm_lim = 1.2 if d_iso < 0.85 else 0.55
        if r50 <= 18.0 and pm_disp <= pm_lim and cmd_r <= 0.075 and (n_st >= 15 or sig_s >= 4.2):
            return "new_cluster_5d_isochrone", "Tier1_New_Discovery", f"Compact (r50={r50:.1f}', σ_μ={pm_disp:.2f}) & razor-sharp MIST CMD (Δc={cmd_r:.3f}m, Age={r['age_gyr']:.2f} Gyr)"

        # G. Tier 2 — Promising Halo / Bulge / Distant / Cold-Pair Candidates
        if (n_rv >= 2 and rv_mad <= 10.0 and cmd_r <= 0.15):
            return "new_candidate_cold_pair_or_stream", "Tier2_Promising", f"Cold spec RV pair/group (N_RV={n_rv}, RV={r['spec_rv_med']:+.1f}±{rv_mad:.1f} km/s)"
        if (b_abs >= 12.0 or d_iso >= 5.0) and cmd_r <= 0.105 and pm_disp <= 0.65 and r50 <= 30.0:
            return "new_candidate_halo_or_distant", "Tier2_Promising", f"High-|b|/distant coherent CMD (|b|={b_abs:.1f}°, d={d_iso:.1f} kpc, Δc={cmd_r:.3f}m)"

        # H. Tier 2 — Moderate-Confidence Disk Cluster Candidates
        if r50 <= 22.0 and pm_disp <= max(pm_lim, 0.85) and cmd_r <= 0.105 and n_st >= 15:
            return "new_candidate_disk_oc", "Tier2_Promising", f"Disk cluster candidate (r50={r50:.1f}', σ_μ={pm_disp:.2f}, Δc={cmd_r:.3f}m)"

        # I. Uninteresting / Loose Field Overdensities or Extinction Windows
        if r50 > 25.0 or pm_disp > 1.2:
            return "loose_field_or_extinction", "Uninteresting", f"Loose / kinematically broad (r50={r50:.1f}', σ_μ={pm_disp:.2f}, Δc={cmd_r:.3f}m)"
        return "weak_cmd_or_field_fluctuation", "Uninteresting", f"Broad CMD / weak coherence (Δc={cmd_r:.3f}m, r50={r50:.1f}', N={n_st})"

    cls_res = df.apply(classify_row, axis=1)
    df["master_class"] = [c[0] for c in cls_res]
    df["discovery_tier"] = [c[1] for c in cls_res]
    df["classification_reason"] = [c[2] for c in cls_res]

    # Flag isolated single-star (n_inter == 1) availability-aware overlaps for dedicated Appendix analysis
    ni_cols = [c for c in ("theia_kcs20_n_inter", "theia_kc19_n_inter", "cg20_n_inter", "cg22_ubc_n_inter") if c in df.columns]
    df["max_new_starlevel_n_inter"] = df[ni_cols].fillna(0).max(axis=1).astype(int) if ni_cols else 0
    df["is_single_star_overlap_only"] = (
        (df["master_class"] == "known_missed_catalog")
        & df["classification_reason"].str.startswith("Availability-aware star match")
        & (df["max_new_starlevel_n_inter"] == 1)
    )

    # Sort master table cleanly: Tier1 -> Tier2 -> Known_Parent_Substructure -> Known -> Extragalactic -> Uninteresting
    tier_ord = {
        "Tier1_New_Discovery": 0,
        "Tier2_Promising": 1,
        "Known_Parent_Substructure": 2,
        "Known_Cluster": 3,
        "Extragalactic": 4,
        "Uninteresting": 5,
    }
    df["_tord"] = df["discovery_tier"].map(tier_ord)
    df = df.sort_values(["_tord", "n_spec_rv", "significance_S"], ascending=[True, False, False]).drop(columns=["_tord"]).reset_index(drop=True)

    df.to_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet", index=False)
    df.to_csv(PROC_DIR / "dr3_all1249_master_vetted.csv", index=False)

    t1 = df[df["discovery_tier"] == "Tier1_New_Discovery"].copy()
    t1.to_csv(PROC_DIR / "dr3_all1249_tier1_new_discoveries.csv", index=False)

    sso = df[df["is_single_star_overlap_only"]].copy()
    sso.to_csv(PROC_DIR / "dr3_all1409_single_star_overlaps.csv", index=False)
    print(f"Exported {len(sso)} single-star (n_inter == 1) availability-aware overlap clusters to dr3_all1409_single_star_overlaps.csv", flush=True)

    print("\n=== ALL 1,249 UNKNOWN ASTROLINK CLUSTERS — MASTER CENSUS ===", flush=True)
    print("\nBy Discovery Tier:")
    print(df["discovery_tier"].value_counts().to_string())
    print("\nBy Detailed Master Class:")
    print(df["master_class"].value_counts().to_string())

    # Print top 25 Tier-1 new discoveries!
    print("\n=== TOP 25 TIER-1 NEW DISCOVERIES (Across All 1,249 Unknowns!) ===")
    show_cols = [
        "cluster_id", "master_class", "significance_S", "n_stars", "glon_deg", "glat_deg",
        "r50_arcmin", "pm_disp_tot_masyr", "age_gyr", "dist_iso_kpc", "feh_iso", "cmd_resid_mag",
        "n_spec_rv", "spec_rv_med", "spec_rv_mad",
    ]
    print(t1[show_cols].head(25).to_string(index=False))

    stats = {
        "total_strict_unknowns": len(df),
        "by_tier": df["discovery_tier"].value_counts().to_dict(),
        "by_master_class": df["master_class"].value_counts().to_dict(),
        "n_with_any_spec_rv": int((df["n_spec_rv"] >= 1).sum()),
        "n_with_ge3_spec_rv": int((df["n_spec_rv"] >= 3).sum()),
        "n_with_clean_spec_feh": int((df["n_spec_feh_clean"] >= 1).sum()),
        "n_with_desi_stars": int((df["n_desi_star"] >= 1).sum()),
        "n_with_desi_qso_gal": int(((df["n_desi_qso"] + df["n_desi_gal"]) >= 1).sum()),
        "n_mist_fitted": int(df["log_age"].notna().sum()),
        "n_tier1_6d_confirmed": int((df["master_class"] == "new_cluster_6d_confirmed").sum()),
        "n_tier1_5d_isochrone": int((df["master_class"] == "new_cluster_5d_isochrone").sum()),
    }
    (REPORTS_DIR / "all1249_census_stats.json").write_text(json.dumps(stats, indent=2))

    # -------------------------------------------------------------------------
    # 5. FIGURE 1: All-1,409 Master Census Overview (2x2, publication-grade)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(15.8, 10.8), dpi=200)
    tier_palette = {
        "Tier1_New_Discovery": ("#1b9e77", "*", 82, "Tier 1: New discovery candidates"),
        "Tier2_Promising": ("#386cb0", "o", 26, "Tier 2: Promising halo/disc"),
        "Known_Parent_Substructure": ("#e7298a", "^", 26, "Known-parent substructure"),
        "Known_Cluster": ("#7570b3", "s", 24, "Known matched catalogues"),
        "Extragalactic": ("#d95f02", "D", 26, "Extragalactic contaminants"),
        "Uninteresting": ("#bdbdbd", ".", 16, "Field / dust / galaxy-disc artefacts"),
    }

    # (a) Equal-area Galactic Mollweide projection centred on l = 0 deg
    ax = fig.add_subplot(2, 2, 1, projection="mollweide")
    # Standard astronomical Galactic Mollweide: +l to the left, centred on l = 0 deg
    l_wrap = ((df["glon_deg"] + 180.0) % 360.0) - 180.0
    l_rad = -np.radians(l_wrap)
    b_rad = np.radians(df["glat_deg"])
    for tier in ["Uninteresting", "Extragalactic", "Known_Cluster", "Known_Parent_Substructure", "Tier2_Promising", "Tier1_New_Discovery"]:
        m_t = df["discovery_tier"] == tier
        col, mk, sz, pretty = tier_palette[tier]
        ax.scatter(
            l_rad[m_t], b_rad[m_t], c=col, marker=mk, s=sz * 0.72,
            alpha=0.84 if tier != "Uninteresting" else 0.42,
            edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
            label=f"{pretty} ({int(m_t.sum())})",
        )
    ax.set_xticks(np.radians([-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]))
    ax.set_xticklabels([r"$150^\circ$", r"$120^\circ$", r"$90^\circ$", r"$60^\circ$", r"$30^\circ$", r"$0^\circ$", r"$330^\circ$", r"$300^\circ$", r"$270^\circ$", r"$240^\circ$", r"$210^\circ$"], fontsize=7.2)
    for lbl in ax.get_xticklabels():
        lbl.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.8))
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(f"(a) Galactic distribution of all {len(df):,} uncatalogued structures", pad=12, fontsize=11)
    ax.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, framealpha=0.92)

    # (b) Breakdown Bar Chart by Master Class (human-readable labels)
    ax = fig.add_subplot(2, 2, 2)
    vc = df["master_class"].value_counts()
    cls_pretty = {
        "new_cluster_6d_confirmed": "Tier 1: 6D RV-confirmed",
        "new_cluster_5d_isochrone": "Tier 1: 5D isochrone-locked",
        "new_candidate_cold_pair_or_stream": "Tier 2: Cold RV pairs / streams",
        "new_candidate_halo_or_distant": "Tier 2: Halo / distant",
        "new_candidate_disk_oc": "Tier 2: Moderate disc",
        "known_missed_catalog": "Known catalogues (Theia/legacy)",
        "nested_known_parent_substructure": "Nested parent substructure",
        "extragalactic_contaminant": "Extragalactic QSOs / galaxies",
        "galaxy_footprint_artifact": "Galaxy-disc crowding artefacts",
        "hot_field_overdensity": "RV-hot halo fields (>35 km/s)",
        "loose_field_or_extinction": "Loose field / dust fluctuations",
        "weak_cmd_or_field_fluctuation": "Weak / unstructured CMDs",
    }
    cls_colors = {
        "new_cluster_6d_confirmed": "#006d2c",
        "new_cluster_5d_isochrone": "#2ca25f",
        "new_candidate_cold_pair_or_stream": "#2b8cbe",
        "new_candidate_halo_or_distant": "#74a9cf",
        "new_candidate_disk_oc": "#6baed6",
        "known_missed_catalog": "#7570b3",
        "nested_known_parent_substructure": "#e7298a",
        "extragalactic_contaminant": "#d95f02",
        "galaxy_footprint_artifact": "#fd8d3c",
        "hot_field_overdensity": "#e31a1c",
        "loose_field_or_extinction": "#969696",
        "weak_cmd_or_field_fluctuation": "#cccccc",
    }
    y_pos = np.arange(len(vc))
    ax.barh(y_pos, vc.values, color=[cls_colors.get(k, "gray") for k in vc.index], edgecolor="k", lw=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([cls_pretty.get(k, k) for k in vc.index], fontsize=8.3)
    ax.invert_yaxis()
    for i, v in enumerate(vc.values):
        ax.text(v + 6, i, f"{v} ({100*v/len(df):.1f}%)", va="center", fontsize=8.0)
    ax.set_xlim(0, vc.values.max() * 1.26)
    ax.set_xlabel(f"Number of structures (Total = {len(df):,})")
    ax.set_title(f"(b) Physical sub-classification of all {len(df):,} structures", fontsize=11)

    # (c) CMD Residual vs PM Dispersion (all MIST-fitted clusters, including nested)
    ax = fig.add_subplot(2, 2, 3)
    mw = df[df["cmd_resid_mag"].notna() & df["pm_disp_tot_masyr"].notna()].copy()
    for tier in ["Uninteresting", "Known_Parent_Substructure", "Known_Cluster", "Tier2_Promising", "Tier1_New_Discovery"]:
        sub = mw[mw["discovery_tier"] == tier]
        col, mk, sz, pretty = tier_palette[tier]
        if not sub.empty:
            ax.scatter(
                sub["pm_disp_tot_masyr"], sub["cmd_resid_mag"], c=col, marker=mk, s=sz * 0.72,
                alpha=0.78 if tier != "Uninteresting" else 0.35,
                edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
                label=f"{pretty} ({len(sub)})",
            )
    ax.axvline(0.55, ls="--", lw=0.9, c="darkgreen", alpha=0.65)
    ax.axhline(0.075, ls="--", lw=0.9, c="darkgreen", alpha=0.65)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.35)
    ax.set_xlabel(r"Gaia DR3 proper-motion dispersion $\sigma_\mu$ ($\mathrm{mas\,yr^{-1}}$)")
    ax.set_ylabel(r"MIST v1.2 median CMD residual $\Delta c$ (mag)")
    ax.set_title(f"(c) Phase-space & isochrone tightness ({len(mw):,} MIST-fitted structures)", fontsize=11)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    # (d) Detection significance S vs. hierarchical membership N_stars across all 1,409 structures
    ax = fig.add_subplot(2, 2, 4)
    for tier in ["Uninteresting", "Extragalactic", "Known_Cluster", "Known_Parent_Substructure", "Tier2_Promising", "Tier1_New_Discovery"]:
        sub = df[df["discovery_tier"] == tier]
        col, mk, sz, pretty = tier_palette[tier]
        if not sub.empty:
            ax.scatter(
                sub["n_stars"], sub["significance_S"], c=col, marker=mk, s=sz * 0.72,
                alpha=0.80 if tier != "Uninteresting" else 0.38,
                edgecolors="k" if tier == "Tier1_New_Discovery" else "none", lw=0.35,
                label=f"{pretty} ({len(sub)})",
            )
    ax.axhline(3.8, ls=":", lw=0.9, c="0.35", alpha=0.8, label=r"Paper I threshold ($S = 3.8\sigma$)")
    ax.set_xscale("log")
    ax.set_xlim(2.5, 25000)
    ax.set_ylim(3.55, 12.8)
    ax.set_xlabel(r"Hierarchical membership count $N_*$")
    ax.set_ylabel(r"AstroLink detection significance $S$ ($\sigma$)")
    ax.set_title(f"(d) Detection significance vs. richness (all {len(df):,} structures)", fontsize=11)
    ax.legend(fontsize=7.2, loc="upper left", framealpha=0.92)

    plt.subplots_adjust(wspace=0.52, hspace=0.38)
    fig.savefig(FIG_DIR / "dr3_all1249_census_overview.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 6. FIGURE 2: Top 16 BRAND-NEW Tier-1 Discoveries (NOT in our earlier 16-panel plot!)
    # -------------------------------------------------------------------------
    already_plotted = {
        "1-450", "1-2092", "1-2274", "1-3185", "1-2124", "1-3741", "1-3781", "1-4077",
        "1-5039", "1-4338", "1-1972", "1-1339", "1-541", "1-2070", "1-2051", "1-2562-2",
    }
    brand_new = t1[~t1["cluster_id"].isin(already_plotted)].copy()
    # Rank by 6D-confirmed first, then high significance & crisp CMD
    brand_new["_is6d"] = (brand_new["master_class"] == "new_cluster_6d_confirmed").astype(int)
    brand_new = brand_new.sort_values(["_is6d", "significance_S", "n_stars"], ascending=[False, False, False]).head(16)

    if len(brand_new) >= 4:
        fig, axes = plt.subplots(4, 4, figsize=(16.5, 16.0), dpi=150)
        for ax, (_, r) in zip(axes.ravel(), brand_new.iterrows()):
            cid = r["cluster_id"]
            oc, og = cmd_by_cid[cid]
            ax.scatter(oc, og, s=20, c="steelblue", alpha=0.82, edgecolors="navy", lw=0.25)
            mode = "pms" if bool(r["iso_used_pms"]) else "nopms"
            key = (round(float(r["feh_iso"]), 2), round(float(r["log_age"]), 2))
            if (mode, key) in iso_pts:
                ic, ig = iso_pts[(mode, key)]
                ic_o = ic + K_BPRP * float(r["av_iso"])
                ig_o = ig + float(r["dm_iso"]) + K_G * float(r["av_iso"])
                glo, ghi = og.min() - 1.2, og.max() + 0.6
                clo, chi = oc.min() - 0.35, oc.max() + 0.35
                vis = (ig_o >= glo) & (ig_o <= ghi) & (ic_o >= clo) & (ic_o <= chi)
                ax.plot(ic_o[vis], ig_o[vis], color="crimson", lw=1.75, alpha=0.92)
                ax.set_xlim(clo, chi)
                ax.set_ylim(ghi, glo)
            age_s = f"{r['age_gyr']*1000:.0f} Myr" if r["age_gyr"] < 1.0 else f"{r['age_gyr']:.1f} Gyr"
            rv_s = f"RV={r['spec_rv_med']:+.0f}±{r['spec_rv_mad']:.1f} ({int(r['n_spec_rv'])})" if int(r["n_spec_rv"]) >= 3 else f"σμ={r['pm_disp_tot_masyr']:.2f}, r50={r['r50_arcmin']:.1f}'"
            tag = "6D-CONF" if r["master_class"] == "new_cluster_6d_confirmed" else "5D-ISO"
            ax.set_title(
                f"{cid} [{tag}] (S={r['significance_S']:.2f}σ, N={int(r['n_stars'])})\n"
                f"Age={age_s}, d={r['dist_iso_kpc']:.2f} kpc, Av={r['av_iso']:.2f}, Δc={r['cmd_resid_mag']:.3f}m\n"
                f"{rv_s} | (l,b)=({r['glon_deg']:.1f},{r['glat_deg']:+.1f})",
                fontsize=7.3,
            )
            ax.set_xlabel("Gaia (BP - RP) [mag]", fontsize=7.5)
            ax.set_ylabel("Gaia G [mag]", fontsize=7.5)
            ax.tick_params(labelsize=7.0)
        for ax in axes.ravel()[len(brand_new):]:
            ax.axis("off")
        fig.suptitle("Top 16 Newly Uncovered Tier-1 Star Clusters from the Full All-1,249 Census (Beyond Initial Showcase)", fontsize=13.2, y=1.005)
        plt.tight_layout()
        fig.savefig(FIG_DIR / "dr3_all1249_top_new_discoveries_grid.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {FIG_DIR / 'dr3_all1249_census_overview.png'} & {FIG_DIR / 'dr3_all1249_top_new_discoveries_grid.png'}")


if __name__ == "__main__":
    main()
