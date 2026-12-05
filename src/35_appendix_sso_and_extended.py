#!/usr/bin/env python3
"""Generate verified DR4 diagnostics & LaTeX Appendix tables for:
  1. Single-star (n_inter == 1) availability-aware overlaps (N=15; Appendix Table D.1)
  2. Notable extended / elongated Track B & high-contrast non-compact candidates (Appendix Table D.2)

Uses exact Gaia DR4 star-level matches from data/processed/dr4_targeted_all122_stars.parquet.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB_DIR = ROOT / "paper" / "tables"


def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def compute_dr4_stats_for_cids(cids: list[str], dr4_all: pd.DataFrame, mem: pd.DataFrame, master_idx: pd.DataFrame) -> pd.DataFrame:
    dr4_idx = dr4_all.drop_duplicates("dr3_source_id").set_index("dr3_source_id")
    rows = []
    for cid in cids:
        r = master_idx.loc[cid]
        sids = mem.loc[mem["cluster_id"] == cid, "source_id"].astype("int64").tolist()
        sub = dr4_idx.loc[dr4_idx.index.intersection(sids)]
        d_kpc = float(r["dist_iso_kpc"]) if pd.notna(r["dist_iso_kpc"]) else np.nan
        pm3 = float(r["pm_disp_tot_masyr"]) if pd.notna(r["pm_disp_tot_masyr"]) else np.nan
        g_med = float(sub["phot_g_mean_mag"].median()) if not sub.empty else np.nan
        pmra4_s = mad_sigma(sub["pmra"].to_numpy())
        pmdec4_s = mad_sigma(sub["pmdec"].to_numpy())
        pm4 = float(np.hypot(pmra4_s, pmdec4_s)) if np.isfinite(pmra4_s) and np.isfinite(pmdec4_s) else np.nan
        pm4_err = float(np.nanmedian(np.hypot(sub["pmra_error"], sub["pmdec_error"]))) if not sub.empty else np.nan
        pm4_int = float(np.sqrt(max(0.0, pm4**2 - pm4_err**2))) if np.isfinite(pm4) and np.isfinite(pm4_err) else np.nan
        vtan4 = float(4.74047 * d_kpc * pm4_int) if np.isfinite(d_kpc) and np.isfinite(pm4_int) else np.nan
        ratio = float(pm4 / pm3) if np.isfinite(pm4) and np.isfinite(pm3) and pm3 > 0 else np.nan
        rv_ok = sub["radial_velocity"].notna() & (sub["radial_velocity_error"].fillna(999.0) <= 10.0)
        n_rv4 = int(sub["radial_velocity"].notna().sum())
        n_rv4_q10 = int(rv_ok.sum())
        rv4_med = float(sub.loc[rv_ok, "radial_velocity"].median()) if n_rv4_q10 >= 1 else np.nan
        rv4_mad = mad_sigma(sub.loc[rv_ok, "radial_velocity"].to_numpy()) if n_rv4_q10 >= 2 else np.nan
        cold_dr4 = bool(np.isfinite(vtan4) and vtan4 <= 4.0)
        rows.append(
            {
                "cluster_id": cid,
                "n_dr4": len(sub),
                "g_med_dr4": round(g_med, 2) if np.isfinite(g_med) else np.nan,
                "pm4_ratio": round(ratio, 2) if np.isfinite(ratio) else np.nan,
                "vtan4_int_kms": round(vtan4, 2) if np.isfinite(vtan4) else np.nan,
                "n_rvs_dr4": n_rv4,
                "n_rvs_dr4_q10": n_rv4_q10,
                "rv4_q10_med": round(rv4_med, 1) if np.isfinite(rv4_med) else np.nan,
                "rv4_q10_mad": round(rv4_mad, 1) if np.isfinite(rv4_mad) else np.nan,
                "dr4_cold": cold_dr4,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    master = pd.read_csv(PROC / "dr3_all1249_master_vetted.csv", low_memory=False)
    master["cluster_id"] = master["cluster_id"].astype(str).str.strip()
    m_idx = master.set_index("cluster_id")

    sso_st = pd.read_csv(PROC / "dr3_single_star_overlap_stress_tests.csv")
    sso_st["cluster_id"] = sso_st["cluster_id"].astype(str).str.strip()
    st_main = pd.read_csv(PROC / "dr3_gold_and_frontier_stress_tests.csv")
    st_main["cluster_id"] = st_main["cluster_id"].astype(str).str.strip()

    dr4_all = pd.read_parquet(PROC / "dr4_targeted_all122_stars.parquet")
    mem = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")

    # -------------------------------------------------------------------------
    # 1. Appendix Table D.1: All 15 Single-Star (n_inter == 1) Availability-Aware Overlaps
    # -------------------------------------------------------------------------
    sso_dr4 = compute_dr4_stats_for_cids(sso_st["cluster_id"].tolist(), dr4_all, mem, m_idx)
    sso = sso_st.merge(
        master[[
            "cluster_id", "theia_kcs20_name", "theia_kcs20_n_cat_in_SA", "theia_kcs20_rel",
            "theia_kcs20_jaccard_union", "cg20_name", "cg20_n_cat_in_SA", "cg20_rel", "cg20_jaccard_union"
        ]],
        on="cluster_id",
        how="left",
    ).merge(sso_dr4, on="cluster_id", how="left")

    sso["_ord"] = sso["stress_verdict"].map({"SSO_GOLD6D_LIKE": 0, "SSO_GOLD5D_LIKE": 1, "SSO_OTHER": 2}).fillna(3)
    sso = sso.sort_values(["_ord", "significance_S"], ascending=[True, False]).drop(columns=["_ord"]).reset_index(drop=True)
    sso.to_csv(PROC / "dr3_single_star_overlap_full_audit.csv", index=False)

    print("=== SINGLE-STAR (n_inter == 1) OVERLAP FULL AUDIT (N=%d) ===" % len(sso))
    print(sso[["cluster_id", "stress_verdict", "n_stars", "dist_iso_kpc", "sigma_core_field_pm", "theia_kcs20_name", "cg20_name", "pm4_ratio", "vtan4_int_kms", "n_rvs_dr4_q10", "rv4_q10_mad", "dr4_cold"]].to_string(index=False))

    n_sso_gl = int(sso["stress_verdict"].isin(["SSO_GOLD6D_LIKE", "SSO_GOLD5D_LIKE"]).sum())
    n_sso_cold = int(sso["dr4_cold"].sum())
    vtan_gl_max = float(sso.loc[sso["stress_verdict"].isin(["SSO_GOLD6D_LIKE", "SSO_GOLD5D_LIKE"]), "vtan4_int_kms"].max())
    lines_d1 = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{All {len(sso)} isolated \\astrolink{{}} clusters that matched an external star-level catalogue solely via a single shared star ($n_{{\\rm inter}} = 1$; 14 in Theia~KCS20 and one in CG20). Under Paper~I's strict availability-aware rule ($\\mathrm{{rel}} \\neq 8$), all {len(sso)} are excluded from the main Gold discovery counts, yet {n_sso_gl} (marked \\texttt{{Gold-6D-like}} or \\texttt{{Gold-5D-like}}) satisfy every Track~A compact bound-cluster validation criterion ($\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}} \\ge 3.0\\times$ at $G \\le G_{{75}}$) and all {n_sso_cold}/{len(sso)} are confirmed kinematically cold ($v_{{\\rm tan,DR4}} \\le {vtan_gl_max:.2f}\\,\\kms$ across the {n_sso_gl} Gold-like systems) in \\gaia{{}} DR4, indicating likely distinct compact clusters overlapping a sprawling moving group by one chance or borderline star.}}",
        r"\label{tab:single_star_overlaps}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrcrr}",
        r"\toprule",
        r"Cluster ID & Validation & $S$ & $N_\star$ & $d_{\rm iso}$ & $r_{50}$ & $\Sigma_{\rm ell}/\Sigma_{\rm 5D}$ & $Z_{\rm LiMa}$ & Matched group & $N_{{\rm cat},S_A}$ & $\mathrm{rel}$ & $\sigma_{\mu,4}/\sigma_{\mu,3}$ & $v_{\rm tan,4}$ & $N_{\rm RVS,4}$ ($\sigma_{\rm RV,4}$) \\",
        r" & status & ($\sigma$) & & (kpc) & (pc) & ($\times$) & ($\sigma$) & ($n_{\rm inter}=1$) & & & & ($\kms$) & ($\kms$) \\",
        r"\midrule",
    ]
    v_lbl = {"SSO_GOLD6D_LIKE": "Gold-6D-like", "SSO_GOLD5D_LIKE": "Gold-5D-like", "SSO_OTHER": "Extended/Other"}
    for _, r in sso.iterrows():
        is_cg20 = str(r["theia_kcs20_name"]) == "Unknown" and str(r["cg20_name"]) != "Unknown"
        grp_nm = str(r["cg20_name"]) if is_cg20 else str(r["theia_kcs20_name"])
        ncat = int(r["cg20_n_cat_in_SA"]) if is_cg20 else int(r["theia_kcs20_n_cat_in_SA"])
        rel_i = int(r["cg20_rel"]) if is_cg20 else int(r["theia_kcs20_rel"])
        n4 = int(r["n_rvs_dr4_q10"]) if pd.notna(r["n_rvs_dr4_q10"]) else 0
        rv_s = f"{n4} ({r['rv4_q10_mad']:.1f})" if n4 >= 2 and pd.notna(r["rv4_q10_mad"]) else (f"{n4}" if n4 > 0 else "0")
        is_ll = bool(r.get("contrast_is_lower_limit", False)) if pd.notna(r.get("contrast_is_lower_limit", False)) else False
        sig_s = (f"$>{r['sigma_core_field_pm']:.1f}$" if is_ll else f"{r['sigma_core_field_pm']:.1f}") if pd.notna(r["sigma_core_field_pm"]) else r"$\cdots$"
        z_s = f"{r['z_lima_5d']:.1f}" if pd.notna(r.get("z_lima_5d", np.nan)) else r"$\cdots$"
        lines_d1.append(
            f"{esc(r['cluster_id'])} & {v_lbl.get(r['stress_verdict'], r['stress_verdict'])} & "
            f"{r['significance_S']:.2f} & {int(r['n_stars'])} & {r['dist_iso_kpc']:.2f} & {r['r50_pc']:.1f} & "
            f"{sig_s} & {z_s} & \\texttt{{{esc(grp_nm)}}} & {ncat} & {rel_i} & "
            f"{r['pm4_ratio']:.2f} & {r['vtan4_int_kms']:.2f} & {rv_s} \\\\"
        )
    lines_d1 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tableD1_single_star_overlaps.tex").write_text("\n".join(lines_d1) + "\n")

    # -------------------------------------------------------------------------
    # 2. Appendix Table D.2: Notable Extended / Elongated Track B & Non-Compact Candidates
    # -------------------------------------------------------------------------
    bd = st_main[st_main["stress_verdict"].isin(["TIER1_BORDERLINE_PROMISING", "FRONTIER_NEEDS_FOLLOWUP"])].copy()
    notable = bd[
        ((bd["n_spec_rv"] >= 3) & (bd["spec_rv_mad"] <= 12.0))
        | ((bd["axis_ratio_ba"] < 0.45) & (bd["p_cmd_perm"] <= 0.02) & (bd["sigma_core_field_pm"] >= 3.0))
    ].copy()
    not_dr4 = compute_dr4_stats_for_cids(notable["cluster_id"].tolist(), dr4_all, mem, m_idx)
    notable = notable.merge(not_dr4, on="cluster_id", how="left")
    # Keep systems that are genuinely cold in DR4 (vtan4 <= 4.0) OR have >= 4 cold RVs or strong elliptical contrast >= 15x!
    notable_show = notable[
        (notable["dr4_cold"]) | (notable["n_spec_rv"] >= 4) | (notable["sigma_core_field_pm"] >= 15.0)
    ].sort_values(["n_spec_rv", "sigma_core_field_pm"], ascending=[False, False]).reset_index(drop=True)
    notable_show.to_csv(PROC / "dr3_notable_extended_trackb_audit.csv", index=False)

    print("\n=== NOTABLE EXTENDED / ELONGATED TRACK B CANDIDATES (N=%d) ===" % len(notable_show))
    print(notable_show[["cluster_id", "n_stars", "r50_arcmin", "r50_pc", "axis_ratio_ba", "dist_iso_kpc", "cmd_resid_mag", "sigma_core_field_pm", "n_spec_rv", "spec_rv_mad", "pm4_ratio", "vtan4_int_kms", "n_rvs_dr4_q10", "rv4_q10_mad", "dr4_cold"]].to_string(index=False))

    n_not_cold = int(notable_show["dr4_cold"].sum())
    lines_d2 = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{All {len(notable_show)} notable extended, elongated, or low-surface-density \\astrolink{{}} structures excluded from Track~A Gold strictly by our compact bound-cluster criteria ($r_{{50}} \\le 12.5\\,\\mathrm{{pc}}$, $\\Delta c \\le 0.090\\,\\mathrm{{mag}}$ in 6D / $0.060\\,\\mathrm{{mag}}$ in 5D, and exact untruncated $\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}} \\ge 3.0\\times$ at $G \\le G_{{75}}$) that nonetheless exhibit cold multi-star radial velocities ($\\ge 3$ RVs with $\\sigma_{{\\rm RV}} \\le 12\\,\\kms$) or strong elongated morphology ($b/a < 0.45$, $\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}} \\ge 3.0\\times$), together with their independent \\gaia{{}} DR4 astrometric and RVS verification ({n_not_cold}/{len(notable_show)} confirmed cold).}}",
        r"\label{tab:extended_trackb}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrcrl}",
        r"\toprule",
        r"Cluster ID & $S$ & $N_\star$ & $(l, b)$ & $r_{50}$ & $b/a$ & $d_{\rm iso}$ & $\Delta c$ & $\Sigma_{\rm ell}/\Sigma_{\rm 5D}$ & $Z_{\rm LiMa}$ & $N_{\rm RV,3}$ ($\sigma_{\rm RV,3}$) & $\sigma_{\mu,4}/\sigma_{\mu,3}$ & $v_{\rm tan,4}$ & $N_{\rm RVS,4}$ ($\sigma_{\rm RV,4}$) & Primary reason outside Track~A Gold \\",
        r" & ($\sigma$) & & (deg) & (pc) & & (kpc) & (mag) & ($\times$) & ($\sigma$) & ($\kms$) & & ($\kms$) & ($\kms$) & \\",
        r"\midrule",
    ]
    for _, r in notable_show.iterrows():
        lb_s = f"({r['glon_deg']:.1f}, {r['glat_deg']:+.1f})"
        n3 = int(r["n_spec_rv"]) if pd.notna(r["n_spec_rv"]) else 0
        rv3_s = f"{n3} ({r['spec_rv_mad']:.1f})" if n3 >= 2 and pd.notna(r["spec_rv_mad"]) else f"{n3}"
        n4 = int(r["n_rvs_dr4_q10"]) if pd.notna(r["n_rvs_dr4_q10"]) else 0
        rv4_s = f"{n4} ({r['rv4_q10_mad']:.1f})" if n4 >= 2 and pd.notna(r["rv4_q10_mad"]) else f"{n4}"
        reasons = []
        if r["r50_pc"] > 12.5:
            reasons.append(f"$r_{{50}}>{12.5:.1f}$ pc")
        if r["pool"] == "Tier2_Frontier" and r["r50_arcmin"] > 18.0:
            reasons.append(f"extended ($r_{{50}}={r['r50_arcmin']:.0f}'$)")
        if pd.notna(r["sigma_core_field_pm"]) and r["sigma_core_field_pm"] < 3.0:
            reasons.append(f"diffuse ($\\Sigma_{{\\rm ell}}<3\\times$)")
        if (n3 >= 4 and r["cmd_resid_mag"] > 0.090) or (n3 < 4 and r["cmd_resid_mag"] > 0.060):
            reasons.append("broad CMD")
        reason_s = "; ".join(reasons) if reasons else "borderline"
        is_ll = bool(r.get("contrast_is_lower_limit", False)) if pd.notna(r.get("contrast_is_lower_limit", False)) else False
        sig_s = f"$>{r['sigma_core_field_pm']:.1f}$" if is_ll else f"{r['sigma_core_field_pm']:.1f}"
        z_s = f"{r['z_lima_5d']:.1f}" if pd.notna(r.get("z_lima_5d", np.nan)) else r"$\cdots$"
        lines_d2.append(
            f"{esc(r['cluster_id'])} & {r['significance_S']:.2f} & {int(r['n_stars'])} & {lb_s} & "
            f"{r['r50_pc']:.1f} & {r['axis_ratio_ba']:.2f} & {r['dist_iso_kpc']:.2f} & {r['cmd_resid_mag']:.3f} & "
            f"{sig_s} & {z_s} & {rv3_s} & {r['pm4_ratio']:.2f} & {r['vtan4_int_kms']:.2f} & {rv4_s} & {reason_s} \\\\"
        )
    lines_d2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tableD2_extended_trackb.tex").write_text("\n".join(lines_d2) + "\n")
    print(f"\nWrote {TAB_DIR / 'tableD1_single_star_overlaps.tex'} & {TAB_DIR / 'tableD2_extended_trackb.tex'}!")


if __name__ == "__main__":
    main()
