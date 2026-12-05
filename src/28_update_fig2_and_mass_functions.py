#!/usr/bin/env python3
"""Regenerate Fig. 2 on the COMPLETE 1,249-cluster vetted sample and compute clean
stellar & cluster mass functions on the final UCC-clean Tier 1 (407) & Gold (49) samples.

Outputs:
- figures/dr3_spectroscopic_validation.png   (Paper II Fig. 2 — full 1,249 sample!)
- figures/dr3_vetted_mass_functions.png      (Paper II Appendix mass-function figure)
- data/processed/dr3_fig2_and_mf_stats.json  (Exact verified stats for Sec. 3.3 & Appendix)
"""

from __future__ import annotations

import json
from pathlib import Path

from astropy.table import Table
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 220,
    }
)


def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def fit_power_law_log_hist(
    log_vals: np.ndarray,
    log_min: float,
    log_max: float,
    n_bins: int = 10,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit dN/dlog10(x) = A * 10^(Gamma * log10(x)) on non-empty bins via Poisson WLS.
    Note: dN/dx proportional to x^(Gamma - 1) = x^(-alpha), where alpha = 1 - Gamma.
    """
    edges = np.linspace(log_min, log_max, n_bins + 1)
    counts, _ = np.histogram(log_vals, bins=edges)
    dlog = edges[1] - edges[0]
    centers = 0.5 * (edges[:-1] + edges[1:])
    dens = counts / dlog
    err = np.sqrt(np.maximum(counts, 1.0)) / dlog

    ok = counts >= 3
    if np.sum(ok) < 3:
        return np.nan, np.nan, centers, dens, err
    x = centers[ok]
    y = np.log10(dens[ok])
    # Propagate Poisson error to log10(y): sigma_log10y = 1 / (ln(10) * sqrt(N))
    sig_y = 1.0 / (np.log(10.0) * np.sqrt(counts[ok]))
    w = 1.0 / sig_y
    coeffs, cov = np.polyfit(x, y, 1, w=w, cov=True)
    gamma = float(coeffs[0])
    gamma_err = float(np.sqrt(cov[0, 0]))
    return gamma, gamma_err, centers, dens, err


def make_fig2(df: pd.DataFrame, gold_set: set[str], frontier_set: set[str]) -> dict:
    """Build full-sample 3-panel Fig. 2 (dr3_spectroscopic_validation.png)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=220)
    plt.subplots_adjust(wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Quality-filtered Spectroscopic [Fe/H] vs SHBoost [M/H]
    # ------------------------------------------------------------------
    ax = axes[0]
    m_fe = (
        df["spec_feh_med"].notna()
        & df["met_med"].notna()
        & (df["n_spec_feh_clean"] >= 1)
        & (df["discovery_tier"] != "Extragalactic")
    )
    sub_fe = df[m_fe].copy()
    diff_fe = sub_fe["spec_feh_med"].to_numpy() - sub_fe["met_med"].to_numpy()
    fe_bias = float(np.median(diff_fe))
    fe_mad = mad_sigma(diff_fe)
    fe_rms = float(np.sqrt(np.mean(diff_fe**2)))

    ax.plot([-2.1, 0.55], [-2.1, 0.55], "k--", lw=1.1, alpha=0.7, label="1:1 relation")
    ax.fill_between([-2.1, 0.55], [-2.1 - 0.25, 0.55 - 0.25], [-2.1 + 0.25, 0.55 + 0.25], color="gray", alpha=0.12, label=r"$\pm 0.25\,\mathrm{dex}$")

    is_gold_fe = sub_fe["cluster_id"].isin(gold_set)
    is_t12_fe = sub_fe["discovery_tier"].isin(["Tier1_New_Discovery", "Tier2_Promising"]) & (~is_gold_fe)
    is_oth_fe = ~(is_gold_fe | is_t12_fe)

    ax.scatter(
        sub_fe.loc[is_oth_fe, "met_med"],
        sub_fe.loc[is_oth_fe, "spec_feh_med"],
        c="#7570b3", marker="s", s=26, alpha=0.65, edgecolors="none",
        label=f"Known / nested ({int(is_oth_fe.sum())})",
    )
    ax.scatter(
        sub_fe.loc[is_t12_fe, "met_med"],
        sub_fe.loc[is_t12_fe, "spec_feh_med"],
        c="#1b9e77", marker="o", s=34, alpha=0.78, edgecolors="k", lw=0.35,
        label=f"Tier 1/2 isolated ({int(is_t12_fe.sum())})",
    )
    ax.scatter(
        sub_fe.loc[is_gold_fe, "met_med"],
        sub_fe.loc[is_gold_fe, "spec_feh_med"],
        c="#e6ab02", marker="*", s=110, alpha=0.95, edgecolors="k", lw=0.5, zorder=5,
        label=f"DR3 Gold ({int(is_gold_fe.sum())})",
    )
    ax.text(
        0.04, 0.95,
        f"$N = {len(sub_fe)}$ clusters\n$\\Delta = {fe_bias:+.2f}$ dex\n$\\sigma_{{\\rm MAD}} = {fe_mad:.2f}$ dex",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.9),
    )
    ax.set_xlim(-2.1, 0.55)
    ax.set_ylim(-2.3, 0.65)
    ax.set_xlabel("Median SHBoost [M/H] (dex)")
    ax.set_ylabel("Quality-filtered spectroscopic [Fe/H] (dex)")
    ax.set_title(f"(a) Spectroscopic vs. SHBoost metallicity ($N={len(sub_fe)}$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel (b): 6D Kinematic Coherence (ALL 266 clusters with >= 3 RVs)
    # ------------------------------------------------------------------
    ax = axes[1]
    m_rv = (df["n_spec_rv"] >= 3) & df["spec_rv_mad"].notna() & df["pm_disp_tot_masyr"].notna()
    sub_rv = df[m_rv].copy()
    sub_rv["rv_plot"] = np.clip(sub_rv["spec_rv_mad"].to_numpy(dtype=float), 0.35, 220.0)
    sub_rv["pm_plot"] = np.clip(sub_rv["pm_disp_tot_masyr"].to_numpy(dtype=float), 0.04, 15.0)

    is_gold_rv = sub_rv["cluster_id"].isin(gold_set)
    is_hot_rv = sub_rv["master_class"] == "hot_field_overdensity"
    is_t12_rv = sub_rv["discovery_tier"].isin(["Tier1_New_Discovery", "Tier2_Promising"]) & (~is_gold_rv)
    is_kn_rv = ~(is_gold_rv | is_hot_rv | is_t12_rv)

    ax.axhspan(0.25, 10.0, color="#1b9e77", alpha=0.07)
    ax.axhline(10.0, color="#1b9e77", ls="--", lw=1.0, alpha=0.75)
    ax.axhline(35.0, color="#d95f02", ls=":", lw=1.1, alpha=0.8)

    ax.scatter(
        sub_rv.loc[is_kn_rv, "pm_plot"], sub_rv.loc[is_kn_rv, "rv_plot"],
        c="#7570b3", marker="s", s=24, alpha=0.55, edgecolors="none",
        label=f"Known / nested / other ({int(is_kn_rv.sum())})",
    )
    ax.scatter(
        sub_rv.loc[is_t12_rv, "pm_plot"], sub_rv.loc[is_t12_rv, "rv_plot"],
        c="#1b9e77", marker="o", s=30, alpha=0.78, edgecolors="k", lw=0.3,
        label=f"Tier 1/2 isolated ({int(is_t12_rv.sum())})",
    )
    ax.scatter(
        sub_rv.loc[is_gold_rv, "pm_plot"], sub_rv.loc[is_gold_rv, "rv_plot"],
        c="#e6ab02", marker="*", s=105, alpha=0.95, edgecolors="k", lw=0.45, zorder=5,
        label=f"DR3 Gold ({int(is_gold_rv.sum())})",
    )
    ax.scatter(
        sub_rv.loc[is_hot_rv, "pm_plot"], sub_rv.loc[is_hot_rv, "rv_plot"],
        c="#d95f02", marker="x", s=45, lw=1.4, zorder=4,
        label=f"Hot halo / field ({int(is_hot_rv.sum())})",
    )

    # Annotate key examples cleanly without touching legend or dense clusters
    ann_b = {
        "1-3943": (6, -9, False),
        "1-2603": (38, 12, True),
        "1-5293": (-38, -22, True),
        "1-4182": (-46, -2, True),
    }
    sub_rv_idx = sub_rv.set_index("cluster_id")
    for cid, (dx, dy, use_arr) in ann_b.items():
        if cid in sub_rv_idx.index:
            r = sub_rv_idx.loc[cid]
            kw = dict(arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7)) if use_arr else {}
            ax.annotate(cid, (r["pm_plot"], r["rv_plot"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold", **kw)

    ax.text(0.045, 42.0, r"Hot field ($\sigma_{\rm RV} > 35\,\mathrm{km\,s^{-1}}$)", fontsize=7.6, color="#b34700")
    ax.text(0.045, 0.42, r"Bound ($\leq 10\,\mathrm{km\,s^{-1}}$)", fontsize=7.6, color="#126b50")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 10.0)
    ax.set_ylim(0.3, 250.0)
    ax.set_xlabel(r"Gaia proper-motion dispersion $\sigma_\mu$ ($\mathrm{mas\,yr^{-1}}$)")
    ax.set_ylabel(r"Spectroscopic RV dispersion $\sigma_{\rm RV}$ ($\mathrm{km\,s^{-1}}$)")
    ax.set_title(f"(b) 6D kinematic coherence ($N={len(sub_rv)}$ w/ $\\geq 3$ RVs)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=7.8)
    ax.grid(alpha=0.22, which="both")

    # ------------------------------------------------------------------
    # Panel (c): MIST Age vs. Galactocentric Radius across ALL 597 isolated Tier 1+2 MW candidates
    # ------------------------------------------------------------------
    ax = axes[2]
    m_iso = (
        df["discovery_tier"].isin(["Tier1_New_Discovery", "Tier2_Promising"])
        & df["age_gyr"].notna()
        & df["rg_iso_kpc"].notna()
    )
    sub_iso = df[m_iso].copy()
    is_gold_i = sub_iso["cluster_id"].isin(gold_set)
    is_fr_i = sub_iso["cluster_id"].isin(frontier_set)
    is_rest_i = ~(is_gold_i | is_fr_i)

    # Background cloud of all remaining isolated Tier 1+2 candidates
    sc = ax.scatter(
        sub_iso.loc[is_rest_i, "rg_iso_kpc"],
        sub_iso.loc[is_rest_i, "age_gyr"],
        c=sub_iso.loc[is_rest_i, "feh_iso"],
        cmap="viridis", vmin=-1.5, vmax=0.3, s=22, alpha=0.50, edgecolors="none",
        label=f"Other Tier 1/2 ({int(is_rest_i.sum())})",
    )
    ax.scatter(
        sub_iso.loc[is_gold_i, "rg_iso_kpc"],
        sub_iso.loc[is_gold_i, "age_gyr"],
        c=sub_iso.loc[is_gold_i, "feh_iso"],
        cmap="viridis", vmin=-1.5, vmax=0.3, marker="*", s=120, alpha=0.96, edgecolors="k", lw=0.65, zorder=4,
        label=f"DR3 Gold ({int(is_gold_i.sum())})",
    )
    ax.scatter(
        sub_iso.loc[is_fr_i, "rg_iso_kpc"],
        sub_iso.loc[is_fr_i, "age_gyr"],
        c=sub_iso.loc[is_fr_i, "feh_iso"],
        cmap="viridis", vmin=-1.5, vmax=0.3, marker="^", s=78, alpha=0.98, edgecolors="#c51b1b", lw=1.0, zorder=5,
        label=f"Frontier ({int(is_fr_i.sum())})",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Fitted MIST [Fe/H] (dex)")

    ann_c = {
        "1-2051": (-42, -16, True),
        "1-2578": (12, -24, True),
        "1-2603": (-18, -26, True),
        "1-4069": (18, 16, True),
        "1-1339": (8, -4, False),
        "1-2052": (10, -24, True),
    }
    sub_iso_idx = sub_iso.set_index("cluster_id")
    for cid, (dx, dy, use_arr) in ann_c.items():
        if cid in sub_iso_idx.index:
            r = sub_iso_idx.loc[cid]
            if r["rg_iso_kpc"] <= 18.5:
                kw = dict(arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7)) if use_arr else {}
                ax.annotate(cid, (r["rg_iso_kpc"], r["age_gyr"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold", **kw)

    ax.axvline(8.178, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 18.5)
    ax.set_ylim(0.008, 22.0)
    ax.set_xlabel(r"Galactocentric radius $R_{G,\mathrm{iso}}$ (kpc)")
    ax.set_ylabel("MIST isochrone age (Gyr)")
    ax.set_title(f"(c) Age vs. $R_G$ across all {len(sub_iso)} isolated candidates")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=7.8)
    ax.grid(alpha=0.22, which="both")

    out_png = FIGS / "dr3_spectroscopic_validation.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated full-sample Fig. 2 to {out_png}")

    return {
        "n_spec_shboost_feh": int(len(sub_fe)),
        "feh_median_bias_dex": round(fe_bias, 3),
        "feh_mad_sigma_dex": round(fe_mad, 3),
        "feh_rms_dex": round(fe_rms, 3),
        "n_multi_rv_ge3": int(len(sub_rv)),
        "n_gold_in_rv_panel": int(is_gold_rv.sum()),
        "n_hot_halo_in_rv_panel": int(is_hot_rv.sum()),
        "n_isolated_mist_age_rg": int(len(sub_iso)),
    }


def load_full_astrolink_open_clusters(t1_set: set[str], m_star_med: float) -> tuple[np.ndarray, np.ndarray]:
    """Load exact hierarchical N_stars for ALL 7,410 Paper I AstroLink clusters and return
    visible mass M_est = N_stars * m_star_med for (known UCC/HR24 open clusters, all AstroLink open clusters)."""
    cl_v2 = ROOT / "data" / "raw" / "astrolink_gdr3_v2" / "astrolink_cluster_catalogue.fits"
    cat = Table.read(cl_v2 if cl_v2.exists() else (ROOT / "data" / "raw" / "astrolink_cluster_catalogue.fits")).to_pandas()
    for c in cat.columns:
        if cat[c].dtype == object:
            cat[c] = cat[c].apply(lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else str(x).strip())

    z = np.load(ROOT / "data" / "raw" / "astrolink_stars_fixed_compact.npz", allow_pickle=True)
    cids_ascii = [x.decode("ascii").strip() if isinstance(x, bytes) else str(x).strip() for x in z["cids_ascii"]]
    direct_cnt = np.bincount(z["cid_idx"], minlength=len(cids_ascii))
    hier: dict[str, int] = {}
    for cid, cnt in zip(cids_ascii, direct_cnt):
        if cnt == 0:
            continue
        parts = cid.split("-")
        for k in range(2, len(parts) + 1):
            anc = "-".join(parts[:k])
            hier[anc] = hier.get(anc, 0) + int(cnt)
    cat["n_stars_hier"] = cat["cluster_id"].map(hier).fillna(0).astype(int)

    is_hr_oc = (cat["Hunt & Reffert 2024 : cluster_type"] == "o") & (cat["Hunt & Reffert 2024 : jaccard_s_c_eq_s_a"] > 0)
    is_ucc_m = (cat["UCC : relationship_classification"] != 8) & (cat["UCC : jaccard_s_c_eq_s_a"] > 0)
    is_gc_dw = (
        (cat["Vasiliev & Baumgardt 2021 : relationship_classification"] != 8)
        & (cat["Vasiliev & Baumgardt 2021 : jaccard_s_c_eq_s_a"] > 0)
    ) | (
        (cat["Battaglia et al. 2021 : relationship_classification"] != 8)
        & (cat["Battaglia et al. 2021 : jaccard_s_c_eq_s_a"] > 0)
    )
    # Exclude giant composite parent nodes (>10,000 stars, e.g. LMC/disc) and GCs/dwarfs
    is_known_oc = (is_hr_oc | is_ucc_m) & (~is_gc_dw) & (cat["n_stars_hier"] >= 10) & (cat["n_stars_hier"] <= 10000)
    is_all_oc = is_known_oc | cat["cluster_id"].isin(t1_set)

    m_known = cat.loc[is_known_oc, "n_stars_hier"].to_numpy(dtype=float) * m_star_med
    m_all = cat.loc[is_all_oc, "n_stars_hier"].to_numpy(dtype=float) * m_star_med
    return m_known, m_all


def make_mass_functions_appendix_fig(
    df: pd.DataFrame,
    shb: pd.DataFrame,
    gold_set: set[str],
    frontier_set: set[str],
) -> dict:
    """Recompute stellar PDMF & full-AstroLink vs uncatalogued cluster mass function."""
    shb = shb.copy()
    shb["cluster_id"] = shb["cluster_id"].astype(str).str.strip()
    shb["source_id"] = shb["source_id"].astype(np.int64)
    # Strict clean SHBoost mass cut (outputflag == '0' and physical mass range 0.25-15 Msun)
    shb_clean = shb[
        (shb["xgb_mass_outputflag"].astype(str).str.strip() == "0")
        & shb["xgb_mass"].notna()
        & (shb["xgb_mass"] >= 0.25)
        & (shb["xgb_mass"] <= 15.0)
    ].drop_duplicates(subset=["cluster_id", "source_id"])

    # Per-cluster mass summary
    cl_mass = (
        shb_clean.groupby("cluster_id")["xgb_mass"]
        .agg(n_shb_mass="count", m_star_mean="mean", m_obs_sum="sum")
        .reset_index()
    )
    dm = df.merge(cl_mass, on="cluster_id", how="left").copy()
    # Empirical median <m_star> across Tier 1 clusters with >=5 clean SHBoost stars
    t1_ids = set(df.loc[df["discovery_tier"] == "Tier1_New_Discovery", "cluster_id"])
    t1_sh5 = dm[(dm["cluster_id"].isin(t1_ids)) & (dm["n_shb_mass"] >= 5)]
    m_star_med = float(t1_sh5["m_star_mean"].median())
    # Use individual cluster SHBoost mean mass where n_shb_mass >= 5, else population median
    dm["m_star_used"] = np.where(dm["n_shb_mass"].fillna(0) >= 5, dm["m_star_mean"], m_star_med)
    dm["m_est_msun"] = dm["n_stars"] * dm["m_star_used"]

    # Full Paper I AstroLink open-cluster population (all UCC/HR24-matched + 407 Tier 1!)
    m_known_oc, m_all_oc = load_full_astrolink_open_clusters(t1_ids, m_star_med)

    t1_cl = dm[dm["discovery_tier"] == "Tier1_New_Discovery"].copy()
    t12_cl = dm[dm["discovery_tier"].isin(["Tier1_New_Discovery", "Tier2_Promising"])].copy()
    gold_cl = dm[dm["cluster_id"].isin(gold_set)].copy()

    # Fit FULL AstroLink open-cluster CMF above M > 150 Msun (well past completeness peak!)
    gamma_all, err_all, _, _, _ = fit_power_law_log_hist(np.log10(m_all_oc), np.log10(150.0), np.log10(5000.0), n_bins=10)
    beta_all = 1.0 - gamma_all

    # Fit uncatalogued Tier 1 residual above M > 35 Msun (to show selection steepening)
    t1_sh5_df = dm[(dm["discovery_tier"] == "Tier1_New_Discovery") & (dm["n_shb_mass"] >= 5)].copy()
    gamma_t1, err_t1, _, _, _ = fit_power_law_log_hist(np.log10(t1_sh5_df["m_est_msun"].to_numpy()), 1.55, 2.85, n_bins=7)
    beta_t1 = 1.0 - gamma_t1

    # Stacked stellar PDMF by clean vetted class (deduplicating stars within each class by source_id!)
    t2_ids = set(df.loc[df["discovery_tier"] == "Tier2_Promising", "cluster_id"])
    mag_ids = set(df.loc[df["discovery_tier"] == "Known_Parent_Substructure", "cluster_id"])

    m_t1_stars = shb_clean[shb_clean["cluster_id"].isin(t1_ids)].drop_duplicates(subset=["source_id"])["xgb_mass"].to_numpy()
    m_gold_stars = shb_clean[shb_clean["cluster_id"].isin(gold_set)].drop_duplicates(subset=["source_id"])["xgb_mass"].to_numpy()
    m_t2_stars = shb_clean[shb_clean["cluster_id"].isin(t2_ids)].drop_duplicates(subset=["source_id"])["xgb_mass"].to_numpy()
    m_mag_stars = shb_clean[shb_clean["cluster_id"].isin(mag_ids)].drop_duplicates(subset=["source_id"])["xgb_mass"].to_numpy()

    g_pdmf_t1, eg_pdmf_t1, _, _, _ = fit_power_law_log_hist(np.log10(m_t1_stars), 0.02, 0.72, n_bins=8)
    g_pdmf_gold, eg_pdmf_gold, _, _, _ = fit_power_law_log_hist(np.log10(m_gold_stars), 0.02, 0.65, n_bins=7)

    # ------------------------------------------------------------------
    # Build clean 3-panel Appendix figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=220)
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): FULL AstroLink Open-Cluster CMF vs Uncatalogued Residual!
    ax = axes[0]
    bins_c = np.linspace(1.0, 3.85, 16)
    dlog_c = bins_c[1] - bins_c[0]
    cent_c = 0.5 * (bins_c[:-1] + bins_c[1:])

    for arr, lbl, col, mk, ls in [
        (m_all_oc, f"All AstroLink OCs (UCC/HR24 + Tier 1; $N={len(m_all_oc):,}$)", "#1f3c88", "o", "-"),
        (t1_cl["m_est_msun"].to_numpy(), f"Uncatalogued Tier 1 residual ($N={len(t1_cl)}$)", "#1b9e77", "s", "-"),
        (gold_cl["m_est_msun"].to_numpy(), f"DR3 Gold ({len(gold_cl)})", "#e6ab02", "*", "-"),
    ]:
        cnt, _ = np.histogram(np.log10(arr), bins=bins_c)
        ok = cnt > 0
        y = cnt[ok] / dlog_c
        ye = np.sqrt(cnt[ok]) / dlog_c
        ax.errorbar(cent_c[ok], y, yerr=ye, fmt=f"{mk}{ls}", color=col, ms=5.5 if mk != "*" else 8.5, capsize=2.2, lw=1.4, label=lbl)

    # Power-law fit to FULL AstroLink OCs above M > 150 Msun + canonical M^(-2.0)
    x_ref = np.linspace(np.log10(150.0), 3.70, 50)
    cnt_all_c, _ = np.histogram(np.log10(m_all_oc), bins=bins_c)
    idx_anc = int(np.argmin(np.abs(cent_c - 2.35)))
    y_anc = max(cnt_all_c[idx_anc] / dlog_c, 50.0)
    ax.plot(
        x_ref, y_anc * 10.0 ** (gamma_all * (x_ref - cent_c[idx_anc])),
        "k--", lw=1.6, label=rf"All AstroLink ($>150\,M_\odot$): $\propto M^{{-{beta_all:.2f}\pm{err_all:.2f}}}$",
    )
    ax.plot(
        x_ref, y_anc * 1.35 * 10.0 ** (-1.0 * (x_ref - cent_c[idx_anc])),
        color="#d95f02", ls="-.", lw=1.35, label=r"Canonical disc CMF ($\propto M^{-2.0}$)",
    )
    ax.axvline(np.log10(150.0), color="gray", ls=":", lw=0.9, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlim(0.95, 3.95)
    ax.set_ylim(0.6, 7.5e3)
    ax.set_xlabel(r"Estimated visible cluster mass $\log_{10}(M_{\rm est}/M_\odot)$")
    ax.set_ylabel(r"$\mathrm{d}N / \mathrm{d}\log_{10} M_{\rm est}$")
    ax.set_title("(a) Full AstroLink vs. uncatalogued cluster MF")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax.grid(alpha=0.22, which="both")

    # Panel (b): Stacked Stellar PDMF
    ax = axes[1]
    bins_s = np.linspace(-0.35, 0.95, 21)
    dlog_s = bins_s[1] - bins_s[0]
    cent_s = 0.5 * (bins_s[:-1] + bins_s[1:])

    for arr, lbl, col, mk, ls in [
        (m_t1_stars, f"Tier 1 candidates ({len(m_t1_stars):,} stars)", "#1b9e77", "o", "-"),
        (m_gold_stars, f"DR3 Gold ({len(m_gold_stars):,} stars)", "#e6ab02", "*", "-"),
        (m_t2_stars, f"Tier 2 halo/outer-disc ({len(m_t2_stars):,} stars)", "#386cb0", "^", "--"),
        (m_mag_stars, f"Nested Magellanic ({len(m_mag_stars):,} stars)", "#e7298a", "s", "-."),
    ]:
        cnt, _ = np.histogram(np.log10(arr), bins=bins_s)
        ok = cnt >= 2
        pdf = cnt[ok] / (len(arr) * dlog_s)
        ax.plot(cent_s[ok], pdf, f"{mk}{ls}", color=col, ms=4.5 if mk != "*" else 7.0, lw=1.4, alpha=0.9, label=lbl)

    # Canonical IMF curves across full plotted mass range (anchored cleanly at log10 m = 0.08, ~1.2 Msun)
    x_full = np.linspace(-0.34, 0.78, 120)
    m_full = 10.0 ** x_full
    cnt_t1_s, _ = np.histogram(np.log10(m_t1_stars), bins=bins_s)
    idx_s0 = int(np.argmin(np.abs(cent_s - 0.10)))
    x0 = cent_s[idx_s0]
    y_s0 = cnt_t1_s[idx_s0] / (len(m_t1_stars) * dlog_s)

    # Kroupa (2001) broken power-law in dN/dlog10(m): Gamma = -0.30 (m <= 0.5) and -1.30 (m > 0.5)
    kroupa_raw = np.where(m_full <= 0.5, (m_full / 0.5) ** (-0.30), (m_full / 0.5) ** (-1.30))
    kroupa_anc = float((10.0**x0 / 0.5) ** (-1.30))
    y_kroupa = y_s0 * 1.15 * (kroupa_raw / kroupa_anc)

    # Chabrier (2003) single-star IMF in dN/dlog10(m): log-normal (mc=0.079, sigma=0.69) for m<=1, Gamma=-1.30 for m>1
    log_mc, sig_c = np.log10(0.079), 0.69
    chab_at_1 = np.exp(-((0.0 - log_mc) ** 2) / (2.0 * sig_c**2))
    chab_raw = np.where(
        x_full <= 0.0,
        np.exp(-((x_full - log_mc) ** 2) / (2.0 * sig_c**2)) / chab_at_1,
        10.0 ** (-1.30 * x_full),
    )
    chab_anc = float(10.0 ** (-1.30 * x0))
    y_chab = y_s0 * 0.92 * (chab_raw / chab_anc)

    # Salpeter (1955) high-mass reference (m >= 1 Msun) & Tier 1 PDMF fit (>1 Msun)
    x_hi = np.linspace(0.02, 0.78, 40)
    ax.plot(x_full, y_kroupa, color="0.15", ls="--", lw=1.3, label=r"Kroupa (2001) IMF")
    ax.plot(x_full, y_chab, color="#7570b3", ls="-.", lw=1.35, label=r"Chabrier (2003) IMF")
    ax.plot(x_hi, y_s0 * 1.38 * 10.0 ** (-1.35 * (x_hi - x0)), color="0.45", ls=(0, (3, 1, 1, 1)), lw=1.15, label=r"Salpeter (1955) ($\Gamma=-1.35$)")
    ax.plot(
        x_hi, y_s0 * 10.0 ** (g_pdmf_t1 * (x_hi - x0)),
        color="#005a32", ls=":", lw=1.7,
        label=rf"Tier 1 PDMF ($>1\,M_\odot$): $\Gamma = {g_pdmf_t1:.2f}\pm{eg_pdmf_t1:.2f}$",
    )
    ax.axvline(0.0, color="gray", ls=":", lw=0.9, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlim(-0.35, 0.95)
    ax.set_ylim(5e-3, 18.0)
    ax.set_xlabel(r"SHBoost stellar mass $\log_{10}(m / M_\odot)$")
    ax.set_ylabel(r"Normalised PDMF $(1/N)\,\mathrm{d}N / \mathrm{d}\log_{10} m$")
    ax.set_title("(b) Stacked stellar present-day mass function")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8, ncol=1)
    ax.grid(alpha=0.22, which="both")

    # Panel (c): Cluster Mass vs Isochrone Distance (Malmquist completeness envelope)
    ax = axes[2]
    t12_d = t12_cl[t12_cl["dist_iso_kpc"].notna() & (t12_cl["dist_iso_kpc"] > 0.05)].copy()
    is_g_d = t12_d["cluster_id"].isin(gold_set)
    is_f_d = t12_d["cluster_id"].isin(frontier_set)
    is_r_d = ~(is_g_d | is_f_d)

    sc = ax.scatter(
        t12_d.loc[is_r_d, "dist_iso_kpc"], t12_d.loc[is_r_d, "m_est_msun"],
        c=t12_d.loc[is_r_d, "feh_iso"], cmap="viridis", vmin=-1.5, vmax=0.3,
        s=24, alpha=0.55, edgecolors="none", label=f"Other Tier 1/2 ({int(is_r_d.sum())})",
    )
    ax.scatter(
        t12_d.loc[is_g_d, "dist_iso_kpc"], t12_d.loc[is_g_d, "m_est_msun"],
        c=t12_d.loc[is_g_d, "feh_iso"], cmap="viridis", vmin=-1.5, vmax=0.3,
        marker="*", s=120, alpha=0.96, edgecolors="k", lw=0.65, zorder=4, label=f"DR3 Gold ({int(is_g_d.sum())})",
    )
    ax.scatter(
        t12_d.loc[is_f_d, "dist_iso_kpc"], t12_d.loc[is_f_d, "m_est_msun"],
        c=t12_d.loc[is_f_d, "feh_iso"], cmap="viridis", vmin=-1.5, vmax=0.3,
        marker="^", s=78, alpha=0.98, edgecolors="#c51b1b", lw=1.0, zorder=5, label=f"Frontier ({int(is_f_d.sum())})",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Fitted MIST [Fe/H] (dex)")

    ann_m = {
        "1-450": (8, -3, False),
        "1-1339": (-18, 16, True),
        "1-2052": (6, -24, True),
        "1-2578": (16, -22, True),
        "1-2051": (-20, 22, True),
    }
    t12_idx = t12_d.set_index("cluster_id")
    for cid, (dx, dy, use_arr) in ann_m.items():
        if cid in t12_idx.index:
            r = t12_idx.loc[cid]
            kw = dict(arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7)) if use_arr else {}
            ax.annotate(cid, (r["dist_iso_kpc"], r["m_est_msun"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold", **kw)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.25, 18.0)
    ax.set_ylim(10.0, 2.0e3)
    ax.set_xlabel(r"Isochrone distance $d_{\rm iso}$ (kpc)")
    ax.set_ylabel(r"Estimated visible cluster mass $M_{\rm est}$ ($M_\odot$)")
    ax.set_title("(c) Visible cluster mass vs. distance")
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=7.8)
    ax.grid(alpha=0.22, which="both")

    out_png = FIGS / "dr3_vetted_mass_functions.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean vetted Appendix mass-function figure to {out_png}")

    return {
        "m_star_median_tier1_msun": round(m_star_med, 3),
        "n_all_astrolink_oc": int(len(m_all_oc)),
        "n_known_astrolink_oc": int(len(m_known_oc)),
        "all_astrolink_oc_median_mass_msun": round(float(np.median(m_all_oc)), 1),
        "all_astrolink_cmf_beta_gt150msun": round(beta_all, 2),
        "all_astrolink_cmf_beta_err": round(err_all, 2),
        "n_tier1_all": int(len(t1_cl)),
        "n_tier1_sh5": int(len(t1_sh5_df)),
        "n_gold_all": int(len(gold_cl)),
        "tier1_cmf_beta_gt35msun": round(beta_t1, 2),
        "tier1_cmf_beta_err": round(err_t1, 2),
        "tier1_median_mass_msun": round(float(t1_cl["m_est_msun"].median()), 1),
        "gold_median_mass_msun": round(float(gold_cl["m_est_msun"].median()), 1),
        "n_tier1_pdmf_stars": int(len(m_t1_stars)),
        "n_gold_pdmf_stars": int(len(m_gold_stars)),
        "n_tier2_pdmf_stars": int(len(m_t2_stars)),
        "n_mag_pdmf_stars": int(len(m_mag_stars)),
        "tier1_pdmf_gamma_gt1msun": round(g_pdmf_t1, 2),
        "tier1_pdmf_gamma_err": round(eg_pdmf_t1, 2),
        "gold_pdmf_gamma_gt1msun": round(g_pdmf_gold, 2),
        "gold_pdmf_gamma_err": round(eg_pdmf_gold, 2),
    }


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROC / "dr3_all1249_master_vetted.csv", low_memory=False)
    df["cluster_id"] = df["cluster_id"].astype(str).str.strip()
    st = pd.read_csv(PROC / "dr3_gold_and_frontier_stress_tests.csv")
    shb = pd.read_parquet(PROC / "dr3_unknown_shboost_stars.parquet")

    gold_set = set(st[st["stress_verdict"].isin(["GOLD_6D_VERIFIED", "GOLD_5D_VERIFIED"])]["cluster_id"].astype(str))
    frontier_set = set(st[st["stress_verdict"] == "FRONTIER_HIGH_VALUE"]["cluster_id"].astype(str)) | {"1-2603"}

    stats = {
        "fig2": make_fig2(df, gold_set, frontier_set),
        "mass_functions": make_mass_functions_appendix_fig(df, shb, gold_set, frontier_set),
    }
    out_json = PROC / "dr3_fig2_and_mf_stats.json"
    out_json.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
