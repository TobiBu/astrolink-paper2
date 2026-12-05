#!/usr/bin/env python3
"""Auto-generate all verified LaTeX tables for Paper II directly from processed CSVs & Zenodo manifest.

Outputs:
- paper/tables/table1_census.tex               (All 1,249 strict unknown clusters census)
- paper/tables/table2_gold_discoveries.tex     (Top 15 flagship Gold showcases in main text)
- paper/tables/table3_frontier_discoveries.tex (All 13 Track B Frontier discoveries + 2 benchmarks)
- paper/tables/tableC1_gold6d_44.tex           (Appendix C: Complete catalogue of all 44 Gold-6D clusters)
- paper/tables/tableC2_gold5d_55.tex           (Appendix C: Complete catalogue of all 55 Gold-5D clusters)
- paper/tables/tableB1_zenodo_manifest.tex     (Appendix D: Zenodo digital catalogue manifest)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ZEN = ROOT / "data" / "zenodo_release"
TAB_DIR = ROOT / "paper" / "tables"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def fmt_num(v, nd: int = 2, sign: bool = False) -> str:
    if pd.isna(v):
        return r"$\cdots$"
    fmt = f"{{:+0.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return fmt.format(float(v))


def fmt_age_flagged(age_val, flag_val, nd: int = 2) -> str:
    if pd.isna(age_val):
        return r"$\cdots$"
    v = float(age_val)
    if nd == 1:
        s = f"{v:.1f}"
    else:
        s = f"{v:.2f}" if v >= 0.1 else f"{v:.3f}"
    fl = str(flag_val) if pd.notna(flag_val) else ""
    if fl == "old_grid_bound":
        return f"${s}^*$"
    if fl == "ms_unconstrained":
        return f"${s}^\\dagger$"
    return s


def fmt_contrast(val, is_ll) -> str:
    if pd.isna(val):
        return r"$\cdots$"
    ll = bool(is_ll) if pd.notna(is_ll) else False
    return f"$>{float(val):.1f}$" if ll else f"{float(val):.1f}"


def fmt_dr4_badge(r: pd.Series) -> str:
    v = str(r.get("dr4_verdict", ""))
    dr3_v = str(r.get("stress_verdict", ""))
    n_q10 = r.get("n_rvs_dr4_q10", 0)
    rv_mad = r.get("rv4_q10_mad_kms", np.nan)
    if v == "DR4_6D_CONFIRMED":
        return "6D"
    if v == "DR4_5D_CONFIRMED_COLD":
        is_broad_rv = pd.notna(n_q10) and int(n_q10) >= 3 and pd.notna(rv_mad) and float(rv_mad) > 12.0
        return r"5D$^{\ddagger}$" if (dr3_v == "GOLD_6D_VERIFIED" or is_broad_rv) else "5D"
    if v == "DR4_6D_HALO_STRUCTURE":
        return "Sgr 6D"
    if v == "DR4_RV_HOT_FIELD":
        return "Hot"
    if v == "DR4_FAINT_PM_DISPERSED":
        return "Disp."
    return r"$\cdots$"


def format_gold_row(r: pd.Series, include_orbit_full: bool = False) -> str:
    cls_s = "Gold-6D" if r["stress_verdict"] == "GOLD_6D_VERIFIED" else "Gold-5D"
    lb_s = f"({r['glon_deg']:.1f}, {r['glat_deg']:+.1f})"
    n_rv = int(r["n_spec_rv"]) if pd.notna(r["n_spec_rv"]) else 0
    if n_rv >= 2 and pd.notna(r["spec_rv_med"]) and pd.notna(r["spec_rv_mad"]):
        rv_s = f"${r['spec_rv_med']:+.1f}\\pm{r['spec_rv_mad']:.1f}$"
    elif n_rv == 1 and pd.notna(r["spec_rv_med"]):
        rv_s = f"${r['spec_rv_med']:+.1f}$"
    else:
        rv_s = r"$\cdots$"
    age_s = fmt_age_flagged(r["age_gyr"], r.get("age_flag", ""), nd=2)
    c_s = fmt_contrast(r.get("sigma_core_field_pm"), r.get("contrast_is_lower_limit", False))
    z_s = fmt_num(r.get("z_lima_5d"), 1)
    g_s = fmt_num(r.get("g_med"), 2)
    dr4_s = fmt_dr4_badge(r)
    mseg_s = (
        f"\\textbf{{{r['p_mass_seg']:.3f}}}"
        if pd.notna(r["p_mass_seg"]) and float(r["p_mass_seg"]) < 0.05
        else fmt_num(r["p_mass_seg"], 2)
    )
    if include_orbit_full:
        rpa_s = (
            f"{r['r_peri_kpc']:.1f}--{r['r_apo_kpc']:.1f}"
            if pd.notna(r["r_peri_kpc"]) and pd.notna(r["r_apo_kpc"])
            else r"$\cdots$"
        )
        cid_disp = f"{esc(r['cluster_id'])}$^{{\\rm c}}$" if str(r["cluster_id"]) == "1-4075" else esc(r["cluster_id"])
        return (
            f"{cid_disp} & {cls_s} & {r['significance_S']:.2f} & {int(r['n_stars'])} & {g_s} & {lb_s} & "
            f"{fmt_num(r['r50_pc'],1)} & {fmt_num(r['r_core_pc'],1)} & {fmt_num(r['dist_iso_kpc'],2)} & "
            f"{age_s} & {fmt_num(r['cmd_resid_mag'],3)} & {c_s} & {z_s} & "
            f"{fmt_num(r['delta_ag_dust'],2,sign=True)} & {mseg_s} & {n_rv} & {rv_s} & "
            f"{rpa_s} & {fmt_num(r['ecc'],2)} & {fmt_num(r['z_max_kpc'],2)} & {dr4_s} \\\\"
        )
    return (
        f"{esc(r['cluster_id'])} & {cls_s} & {r['significance_S']:.2f} & {int(r['n_stars'])} & {g_s} & {lb_s} & "
        f"{fmt_num(r['r50_pc'],1)} & {fmt_num(r['dist_iso_kpc'],2)} & {age_s} & {fmt_num(r['cmd_resid_mag'],3)} & "
        f"{c_s} & {z_s} & {fmt_num(r['p_cmd_perm'],4)} & {fmt_num(r['delta_ag_dust'],2,sign=True)} & "
        f"{n_rv} & {rv_s} & {fmt_num(r['ecc'],2)} & {fmt_num(r['z_max_kpc'],2)} & {dr4_s} \\\\"
    )


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    all_df = pd.read_csv(PROC / "dr3_all1249_master_vetted.csv", low_memory=False)
    st = pd.read_csv(PROC / "dr3_gold_and_frontier_stress_tests.csv")
    ex = pd.read_csv(PROC / "dr3_extra_tests_king_astrometry.csv")
    orb = pd.read_csv(PROC / "dr3_galax_orbits.csv")
    dr4_sum_path = PROC / "dr4_targeted_confirmation_summary.csv"
    dr4_sum = pd.read_csv(dr4_sum_path) if dr4_sum_path.exists() else pd.DataFrame(columns=["cluster_id"])

    merged = st.merge(
        ex[["cluster_id", "r_core_pc", "plummer_ks_p", "astrometry_clean"]],
        on="cluster_id",
        how="left",
    ).merge(
        orb[["cluster_id", "r_peri_kpc", "r_apo_kpc", "ecc", "z_max_kpc", "L_Z_pro_kpckms", "dyn_population"]],
        on="cluster_id",
        how="left",
    )
    if not dr4_sum.empty:
        merged = merged.merge(
            dr4_sum[["cluster_id", "g_med", "dr4_verdict", "vtan4_int_kms", "pm_tight_ratio", "n_rvs_dr4_q10", "rv4_q10_mad_kms", "dr4_nss_frac"]],
            on="cluster_id",
            how="left",
        )

    # -------------------------------------------------------------------------
    # Table 1: Complete 1,409-cluster census breakdown (computed dynamically)
    # -------------------------------------------------------------------------
    mem_df = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    n_mem_tot = len(mem_df)
    n_uniq_tot = int(mem_df["source_id"].nunique())
    n_rv_any = int((all_df["n_spec_rv"] > 0).sum())
    n_mist_fit = int(all_df["dist_iso_kpc"].notna().sum())

    n_t1_6d = int((all_df["master_class"] == "new_cluster_6d_confirmed").sum())
    n_t1_5d = int((all_df["master_class"] == "new_cluster_5d_isochrone").sum())
    n_t2_halo = int((all_df["master_class"] == "new_candidate_halo_or_distant").sum())
    n_t2_disc = int((all_df["master_class"] == "new_candidate_disk_oc").sum())
    n_t2_pair = int((all_df["master_class"] == "new_candidate_cold_pair_or_stream").sum())
    n_hot = int((all_df["master_class"] == "hot_field_overdensity").sum())
    n_gal_art = int((all_df["master_class"] == "galaxy_footprint_artifact").sum())
    n_loose = int((all_df["master_class"] == "loose_field_or_extinction").sum())
    n_weak = int((all_df["master_class"] == "weak_cmd_or_field_fluctuation").sum())
    n_eg_desi = int(((all_df["discovery_tier"] == "Extragalactic") & all_df["classification_reason"].str.startswith("DESI DR1")).sum())
    n_eg_dsc = int(((all_df["discovery_tier"] == "Extragalactic") & all_df["classification_reason"].str.startswith("Gaia DSC")).sum())
    n_eg_nested = int(((all_df["discovery_tier"] == "Extragalactic") & (~all_df["is_isolated_unknown"].astype(bool))).sum())
    n_eg_qso = int(all_df.loc[all_df["discovery_tier"] == "Extragalactic", "n_desi_qso"].fillna(0).sum())
    known_sub = all_df[all_df["discovery_tier"] == "Known_Cluster"]
    n_k_kcs20 = int(known_sub["classification_reason"].str.startswith("Availability-aware star match Theia").sum())
    n_k_cg20 = int(known_sub["classification_reason"].str.startswith("Availability-aware star match CG20").sum())
    n_k_leg = len(known_sub) - n_k_kcs20 - n_k_cg20
    n_sso = int(all_df.get("is_single_star_overlap_only", pd.Series(False)).fillna(False).sum())

    tier_meta = [
        ("Tier1_New_Discovery", "Tier 1: New Discovery Candidates", f"Isolated; {n_t1_6d} 6D-confirmed + {n_t1_5d} 5D isochrone-locked; 0 matches across all 9 star-level catalogues"),
        ("Tier2_Promising", "Tier 2: Promising Frontier / Disc", f"Isolated; {n_t2_halo} halo/distant + {n_t2_disc} disc + {n_t2_pair} cold RV pairs/streams"),
        ("Known_Parent_Substructure", "Known-Parent Substructure", f"Nested MW/Magellanic sub-clusters inside LMC/SMC, Sgr, or OB associations (248 total nested minus {n_eg_nested} extragalactic)"),
        ("Known_Cluster", "Known Matched Catalogues", f"Availability-aware star matches: {n_k_kcs20} Theia KCS20/KC19 + {n_k_cg20} CG20 ({n_sso} w/ $n_{{\\rm inter}}=1$); plus {n_k_leg} legacy centroid (SIMBAD/MWSC)"),
        ("Extragalactic", "Extragalactic Contaminants", f"{n_eg_desi} DESI~DR1 QSO/galaxy clumps ({n_eg_qso} QSOs, $z=0.15$--$3.52$) + {n_eg_dsc} \\gaia{{}} DSC QSOs / resolved nearby galaxies (NGC~55, M83, M101)"),
        ("Uninteresting", "Uninteresting Overdensities", f"{n_hot} hot-RV halo fields ($\\sigma_{{\\rm RV}}>35\\,\\kms$) + {n_gal_art} M31/NGC~185/M83 disc crowding artefacts + {n_loose} loose/dust + {n_weak} weak CMD"),
    ]
    mem_str = f"{n_mem_tot:,}".replace(",", r"\,")
    uniq_str = f"{n_uniq_tot:,}".replace(",", r"\,")
    lines1 = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Uniform astrophysical categorisation of all {len(all_df)} uncatalogued \\gaia{{}} DR3 \\astrolink{{}} structures from Paper~I after multi-survey spectroscopic, photometric, catalogue-deduplication, and MIST~v1.2 isochrone vetting.}}",
        r"\label{tab:census}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrl}",
        r"\toprule",
        r"Discovery tier & $N_{\rm cl}$ & Fraction & Composition \& key evidence \\",
        r"\midrule",
    ]
    for key, label, desc in tier_meta:
        cnt = int((all_df["discovery_tier"] == key).sum())
        pct = 100.0 * cnt / len(all_df)
        lines1.append(f"{label} & {cnt} & {pct:.1f}\\% & {desc} \\\\")
    lines1 += [
        r"\midrule",
        f"\\textbf{{Total uncatalogued sample}} & \\textbf{{{len(all_df)}}} & \\textbf{{100.0\\%}} & {mem_str} memberships ({uniq_str} unique \\gaia{{}} DR3 stars); {n_rv_any} w/ RV; {n_mist_fit} MIST-fitted \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table1_census.tex").write_text("\n".join(lines1) + "\n")

    # -------------------------------------------------------------------------
    # Table 2: Representative 15-Cluster DR4-Confirmed Gold Showcase in Main Text
    # -------------------------------------------------------------------------
    g6_all = merged[merged["stress_verdict"] == "GOLD_6D_VERIFIED"].sort_values(["significance_S", "n_spec_rv"], ascending=False)
    g5_all = merged[merged["stress_verdict"] == "GOLD_5D_VERIFIED"].sort_values("significance_S", ascending=False)
    n_g6, n_g5 = len(g6_all), len(g5_all)
    n_gold = n_g6 + n_g5
    n_t1_tot = int((all_df["discovery_tier"] == "Tier1_New_Discovery").sum())
    n_g6_mseg = int((g6_all["p_mass_seg"] < 0.05).sum())
    n_g5_mseg = int((g5_all["p_mass_seg"] < 0.05).sum())
    n_g6_dr4_6d = int((g6_all["dr4_verdict"] == "DR4_6D_CONFIRMED").sum())
    n_g5_dr4_cold = int(g5_all["dr4_verdict"].isin(["DR4_6D_CONFIRMED", "DR4_5D_CONFIRMED_COLD"]).sum())
    n_g5_dr4_6d = int((g5_all["dr4_verdict"] == "DR4_6D_CONFIRMED").sum())
    n_g5_dr4_disp = int((g5_all["dr4_verdict"] == "DR4_FAINT_PM_DISPERSED").sum())
    n_g5_dr4_hot = int((g5_all["dr4_verdict"] == "DR4_RV_HOT_FIELD").sum())

    n_g5_dr4_broad = int((
        (g5_all["dr4_verdict"] == "DR4_5D_CONFIRMED_COLD")
        & (g5_all["n_rvs_dr4_q10"].fillna(0) >= 3)
        & (g5_all["rv4_q10_mad_kms"].fillna(0) > 12.0)
    ).sum())
    n_g5_dr4_5d_pure = (n_g5_dr4_cold - n_g5_dr4_6d) - n_g5_dr4_broad

    g5_cold_top = g5_all[g5_all["dr4_verdict"].isin(["DR4_6D_CONFIRMED", "DR4_5D_CONFIRMED_COLD"])].head(5)
    gold_show = pd.concat([g6_all.head(10), g5_cold_top], ignore_index=True)

    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Representative sample of 15 \\gaia{{}} DR4-confirmed Gold star clusters (top 10 of {n_g6} Gold-6D and top 5 of {n_g5_dr4_cold} DR4-confirmed Gold-5D discoveries) passing all six uniform Track~A validation tests (conservative member-only contrast $\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}} \\ge 3.0\\times$ at $G \\le G_{{75}}$). The DR4 column reports independent \\gaia{{}} DR4 confirmation status (\\texttt{{6D}}: cold 5D + $\\ge 3$ DR4 RVS stars with $\\sigma_{{\\rm RV,q10}} \\le 12\\,\\kms$; \\texttt{{5D}}: confirmed cold $v_{{\\rm tan,4}} \\le 4\\,\\kms$; \\texttt{{5D}}$^\\ddagger$: cold DR4 PM with hot-star-, binary-, or fringe-interloper-broadened DR4 RVS, Sec.~\\ref{{sec:disc_dr4}}). The complete catalogue of all {n_gold} DR3 Gold candidates ({n_g6 + n_g5_dr4_cold} DR4-confirmed) is given in Appendix~\\ref{{app:gold99}} (Tables~\\ref{{tab:gold6d_44}} and~\\ref{{tab:gold5d_55}}) and released digitally on Zenodo.}}",
        r"\label{tab:gold}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrrrcrrrrc}",
        r"\toprule",
        r"Cluster ID & Class & $S$ & $N_\star$ & $G_{\rm med}$ & $(l, b)$ & $r_{50}$ & $d_{\rm iso}$ & Age & $\Delta c$ & $\Sigma_{\rm ell}/\Sigma_{\rm 5D}$ & $Z_{\rm LiMa}$ & $p_{\rm CMD}$ & $\Delta A_G$ & $N_{\rm RV}$ & $\mathrm{RV}\pm\sigma_{\rm RV}$ & $e$ & $z_{\max}$ & DR4 \\",
        r" & & ($\sigma$) & & (mag) & (deg) & (pc) & (kpc) & (Gyr) & (mag) & ($\times$) & ($\sigma$) & & (mag) & & ($\mathrm{km\,s^{-1}}$) & & (kpc) & \\",
        r"\midrule",
    ]
    for _, r in gold_show.iterrows():
        lines2.append(format_gold_row(r, include_orbit_full=False))
    lines2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table2_gold_discoveries.tex").write_text("\n".join(lines2) + "\n")

    # -------------------------------------------------------------------------
    # Table 3: All 13 Track B Promising Frontier Discoveries + 2 Benchmarks
    # -------------------------------------------------------------------------
    fr_ids = [
        "1-2603", "1-2578", "1-4069", "1-4375", "1-2070", "1-2051", "1-3722",
        "1-3662", "1-2399", "1-2344", "1-2308", "1-1932", "1-1481", "1-450", "1-705",
    ]
    all_idx = all_df.set_index("cluster_id")
    st_idx = merged.set_index("cluster_id")
    orb_idx = orb.set_index("cluster_id")

    notes_map = {
        "1-2603": "DESI+DR4 6D: circular $e=0.01$ Monoceros/outer-disc feather",
        "1-2578": "8.9 Gyr inner-halo cand.; tight DR4 bright core, faint tail dispersed",
        "1-4069": "Old ($10.0$ Gyr, $Z_G=-7.1$ kpc) halo cand.; faint DR4 PM broadened",
        "1-4375": "Old ($12.6^*$ Gyr, $Z_G=+2.1$ kpc, $6.8\\times$); faint DR4 PM broadened",
        "1-2070": "DR4 6D Sgr-outskirts overdensity (6 RVS, $+128\\,\\kms$; Sgr $d\\approx 25$--$27\\,\\mathrm{kpc}$, $\\Delta c=0.027$)",
        "1-2051": "8.9 Gyr bulge cand.; 5 DR4 RVs ($-26$ to $+55\\,\\kms$) expose bulge field",
        "1-3722": "Old high-$|b|$ ($-29^\\circ$) thick-disc/halo cand.; faint DR4 PM broadened",
        "1-3662": "6.3 Gyr metal-poor ($-1.14$) halo cand.; faint DR4 PM broadened",
        "1-2399": "DR4 RVS (6 stars, $\\sigma_{\\rm RV}=28.8\\,\\kms$) exposes hot thick-disc field",
        "1-2344": "MS-only inner-halo/thick-disc cand. ($\\Delta c=0.026$, $p_{\\rm mseg}=0.044$)",
        "1-2308": "Outer-halo ($R_G=14.7, Z_G=+5.1$ kpc, $[\\mathrm{M/H}]=-0.95$); DR4 PM tightens",
        "1-1932": "5.0 Gyr outer-disc cand.; 2 DR4 RVs ($\\Delta\\mathrm{RV}=41\\,\\kms$) disfavour",
        "1-1481": "5.0 Gyr outer-disc cand. ($R_G=12.1$ kpc); faint DR4 PM broadened",
        "1-450":  "Benchmark: massive ($N=400$) 1.3 Gyr Perseus/outer-arm overdensity",
        "1-705":  "Benchmark: rejected dust window ($\\Delta A_G=-0.60$, $0.31\\times$)",
    }

    lines3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{All 13 Track~B high-reward Frontier candidates (outer-disc, high-$|Z_G|$, inner-halo/bulge, and Sagittarius-outskirts candidates) plus two methodological benchmarks (\texttt{1-450} Perseus-arm overdensity and \texttt{1-705} dust-window rejection). Ages are fitted on continuous \texttt{phase} $\ge 0$ MIST~v1.2 tracks capped at $12.6\,\mathrm{Gyr}$ ($\log_{10}(\mathrm{age/yr}) \le 10.10$): superscript $^*$ marks old turnoff/RGB systems reaching the $12.6\,\mathrm{Gyr}$ cosmological grid bound, and $^\dagger$ marks main-sequence-only systems whose age likelihood spans $\ge 1.0\,\mathrm{dex}$. Orbits are integrated in \texttt{galax} \texttt{MilkyWayPotential2022} where DR3 spectroscopic RVs exist; independent \gaia{} DR4 verdicts are summarised in the final columns and Sec.~\ref{sec:disc_dr4}.}",
        r"\label{tab:frontier}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrcl}",
        r"\toprule",
        r"Cluster ID & $S$ & $N_\star$ & $(l, b)$ & $d_{\rm iso}$ & $(R_G, Z_G)$ & Age & $\Delta c$ & $\Sigma_{\rm ell}/\Sigma_{\rm 5D}$ & $Z_{\rm LiMa}$ & $N_{\rm RV}$ & $(e, z_{\max})$ & DR4 & Nature \& follow-up status \\",
        r" & ($\sigma$) & & (deg) & (kpc) & (kpc) & (Gyr) & (mag) & ($\times$) & ($\sigma$) & & (---, kpc) & & \\",
        r"\midrule",
    ]
    for cid in fr_ids:
        ra = all_idx.loc[cid]
        sr = st_idx.loc[cid] if cid in st_idx.index else None
        orow = orb_idx.loc[cid] if cid in orb_idx.index else None
        lb_s = f"({ra['glon_deg']:.1f}, {ra['glat_deg']:+.1f})"
        rz_s = f"({ra['rg_iso_kpc']:.1f}, {ra['zg_iso_kpc']:+.1f})"
        sig3d = fmt_contrast(sr["sigma_core_field_pm"], sr.get("contrast_is_lower_limit", False)) if sr is not None else r"$\cdots$"
        z3d = fmt_num(sr.get("z_lima_5d"), 1) if sr is not None else r"$\cdots$"
        dr4_s = fmt_dr4_badge(sr) if sr is not None else r"$\cdots$"
        ez_s = f"({orow['ecc']:.2f}, {orow['z_max_kpc']:.2f})" if orow is not None else r"$\cdots$"
        age3_s = fmt_age_flagged(ra["age_gyr"], ra.get("age_flag", ""), nd=1)
        lines3.append(
            f"{esc(cid)} & {ra['significance_S']:.2f} & {int(ra['n_stars'])} & {lb_s} & "
            f"{fmt_num(ra['dist_iso_kpc'],2)} & {rz_s} & {age3_s} & "
            f"{fmt_num(ra['cmd_resid_mag'],3)} & {sig3d} & {z3d} & {int(ra['n_spec_rv'])} & {ez_s} & {dr4_s} & {notes_map[cid]} \\\\"
        )
    lines3 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table3_frontier_discoveries.tex").write_text("\n".join(lines3) + "\n")

    # -------------------------------------------------------------------------
    # Table C.1 & C.2 (Appendix C): COMPLETE Catalogue of All 84 DR3 Gold Candidates
    # -------------------------------------------------------------------------
    def write_gold_appendix_table(df_sub: pd.DataFrame, out_path: Path, label: str, caption: str, stretch: float) -> None:
        lines = [
            r"\begin{table*}[p]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.0pt}",
            f"\\renewcommand{{\\arraystretch}}{{{stretch:.2f}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llrrrrrrrrrrrrrrcrrrc}",
            r"\toprule",
            r"Cluster ID & Class & $S$ & $N_\star$ & $G_{\rm med}$ & $(l, b)$ & $r_{50}$ & $r_{\rm core}$ & $d_{\rm iso}$ & Age & $\Delta c$ & $\Sigma_{\rm ell}/\Sigma_{\rm 5D}$ & $Z_{\rm LiMa}$ & $\Delta A_G$ & $p_{\rm mseg}$ & $N_{\rm RV}$ & $\mathrm{RV}\pm\sigma_{\rm RV}$ & $r_{\rm peri}$--$r_{\rm apo}$ & $e$ & $z_{\max}$ & DR4 \\",
            r" & & ($\sigma$) & & (mag) & (deg) & (pc) & (pc) & (kpc) & (Gyr) & (mag) & ($\times$) & ($\sigma$) & (mag) & & & ($\mathrm{km\,s^{-1}}$) & (kpc) & & (kpc) & \\",
            r"\midrule",
        ]
        for _, r in df_sub.iterrows():
            lines.append(format_gold_row(r, include_orbit_full=True))
        lines += [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
        out_path.write_text("\n".join(lines) + "\n")

    write_gold_appendix_table(
        g6_all,
        TAB_DIR / "tableC1_gold6d_44.tex",
        "tab:gold6d_44",
        (
            f"Complete catalogue of all {n_g6} Track~A DR3 Gold-6D star clusters ($\\geq 4$ coherent archival spectroscopic RVs, all on cold thin-disc \\galax{{}} orbits and all {n_g6}/{n_g6} confirmed cold in \\gaia{{}} DR4). "
            r"Every system has zero star-level availability-aware overlap across all nine Gaia-era reference catalogues (HR24, 2026 UCC, VB21, Battaglia+22, galstreams, Theia KC19, Theia KCS20, CG20, CG22) and no centroid match in MWSC, Bica+19, or SIMBAD, achieves $p_{\rm CMD} \leq 0.02$ (300 local-field CMD permutations), "
            r"exact untruncated $\Sigma_{\rm ell}/\Sigma_{\rm 5D} \geq 3.0\times$ at $G \le G_{75}$ ($>$ marks Gehrels $1\sigma$ lower limits where $k_{\rm bg} = 0$, alongside signed \citealt{LiMa1983} significance $Z_{\rm LiMa}$), clean crowding/blending diagnostics, and 2D Plummer consistency ($\mathrm{KS}\ p > 0.08$). "
            f"Bold $p_{{\\rm mseg}}$ values highlight the {n_g6_mseg} Gold-6D systems exhibiting statistically significant 2D mass segregation ($p_{{\\rm mseg}} < 0.05$). "
            f"In the DR4 column, \\texttt{{6D}} ({n_g6_dr4_6d} clusters) denotes cold DR4 PM plus $\\ge 3$ DR4 RVS stars with $\\sigma_{{\\rm RV,q10}} \\le 12\\,\\kms$, while \\texttt{{5D}}$^\\ddagger$ ({n_g6 - n_g6_dr4_6d} clusters: \\texttt{{1-4131}}, \\texttt{{1-3390}}, \\texttt{{1-4309}}, \\texttt{{1-4390}}, and \\texttt{{1-3509}}) denotes cold DR4 PM ($v_{{\\rm tan,4}} \\le 0.79\\,\\kms$) with binary- or hot-star-broadened DR4 RVS (Sec.~\\ref{{sec:disc_dr4}}). "
            r"Ages marked with $^\dagger$ indicate main-sequence-only CMDs with broad ($\ge 1.0\,\mathrm{dex}$) profiled age intervals."
        ),
        stretch=1.02,
    )
    write_gold_appendix_table(
        g5_all,
        TAB_DIR / "tableC2_gold5d_55.tex",
        "tab:gold5d_55",
        (
            f"Complete catalogue of all {n_g5} Track~A DR3 Gold-5D candidates passing all uniform astrometric, exact untruncated elliptical 5D local-contrast ($\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}} \\geq 3.0\\times$ at $G \\le G_{{75}}$, with $>$ denoting Gehrels $1\\sigma$ lower limits where $k_{{\\rm bg}}=0$ and $Z_{{\\rm LiMa}}$ the signed \\citealt{{LiMa1983}} significance), "
            f"local-field CMD permutation ($p_{{\\rm CMD}} \\leq 0.02$), joint dust-window, and 2D Plummer validation tests across all {n_t1_tot} isolated Tier~1 candidates. "
            f"Independent \\gaia{{}} DR4 verification (final column) confirms {n_g5_dr4_cold}/{n_g5} as cold star clusters ({n_g5_dr4_6d} newly upgraded to \\texttt{{6D}} via DR4 RVS, {n_g5_dr4_5d_pure} cold \\texttt{{5D}} clusters, and {n_g5_dr4_broad} young cold-PM clusters marked \\texttt{{5D}}$^\\ddagger$ with hot-star-, binary-, or fringe-interloper-broadened DR4 RVS: \\texttt{{1-1703}}, \\texttt{{1-2570}}, \\texttt{{1-3074}}, \\texttt{{1-1547}}, \\texttt{{1-2598}}, \\texttt{{1-4330}}, and \\texttt{{1-3220}}; Sec.~\\ref{{sec:disc_dr4}}), while {n_g5_dr4_disp} disperse in DR4 proper motion (\\texttt{{Disp.}}; 14 faint noise-truncated systems at $G_{{\\rm med}} \\ge 18.65$ plus borderline \\texttt{{1-3853}}) and {n_g5_dr4_hot} (\\texttt{{1-4774}}) is exposed as an RV-hot field (\\texttt{{Hot}}). "
            f"Bold $p_{{\\rm mseg}}$ values highlight the {n_g5_mseg} Gold-5D systems exhibiting statistically significant 2D mass segregation ($p_{{\\rm mseg}} < 0.05$); "
            r"ages marked with $^*$ reach the $12.6\,\mathrm{Gyr}$ cosmological grid bound and $^\dagger$ denote weakly constrained ($\ge 1.0\,\mathrm{dex}$) MS-only ages; "
            r"$^{\rm c}$flags \texttt{1-4075}, projected $5.3'$ from the crowded core of $\omega$~Centauri ($Z_{\rm LiMa} = 1.8\sigma$, $1.33\times$ DR4 PM broadening to $v_{\rm tan,4} = 3.52\,\kms$; Sec.~\ref{sec:gold}). "
            r"Full machine-readable FITS/CSV tables including profiled age intervals, uncertainties, and exact 64-bit \gaia{} DR3 member \texttt{source\_id}s are released on Zenodo."
        ),
        stretch=0.84,
    )
    (TAB_DIR / "tableA1_all49_gold.tex").unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # Table B.1 (Appendix B): Zenodo Digital Data Release Manifest
    # -------------------------------------------------------------------------
    manifest_path = ZEN / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        linesB1 = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Machine-readable files included in the Paper~II Zenodo digital data release (\url{https://doi.org/10.5281/zenodo.24863117}). All \gaia{} DR3 \texttt{source\_id} values are preserved as exact 64-bit signed integers (\texttt{int64} / FITS \texttt{K} format).}",
            r"\label{tab:zenodo_manifest}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4.0pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcrrrl}",
            r"\toprule",
            r"File Name & Format & Rows & Cols & Size (MB) & Contents \\",
            r"\midrule",
        ]
        for m in manifest:
            linesB1.append(
                f"\\texttt{{{esc(m['filename'])}}} & {m['format']} & {m['rows']:,} & {m['cols']} & {m['size_mb']:.2f} & {esc(m['description'])} \\\\"
            )
        linesB1 += [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
        (TAB_DIR / "tableB1_zenodo_manifest.tex").write_text("\n".join(linesB1) + "\n")
        print(f"Generated 6 LaTeX tables (incl. Tables C.1/C.2 all-99 Gold & Table B.1 Zenodo manifest) in {TAB_DIR}!")
    else:
        print(f"Generated 4 LaTeX tables in {TAB_DIR} (run src/25_build_zenodo_release.py first for Table B.1).")


if __name__ == "__main__":
    main()
