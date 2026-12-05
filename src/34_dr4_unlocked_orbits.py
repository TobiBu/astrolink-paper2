#!/usr/bin/env python3
"""Integrate 6D Milky Way orbits in galax.potential.MilkyWayPotential2022 for clusters
newly unlocked in 6D by Gaia DR4 RVS radial velocities (12 Gold-5D clusters + Frontier 1-2070),
and generate publication LaTeX Table 4 (paper/tables/table4_dr4_confirmation.tex).

Outputs:
  - data/processed/dr4_unlocked_galax_orbits.csv
  - paper/tables/table4_dr4_confirmation.tex
"""

from __future__ import annotations

from pathlib import Path

import galax.coordinates as gc
import galax.potential as gp
import jax.numpy as jnp
import numpy as np
import pandas as pd
import unxt as u

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB_DIR = ROOT / "paper" / "tables"

A_G = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)
R_SUN = 8.178
Z_SUN = 0.0208
V_SUN = np.array([11.1, 248.0, 7.25])


def obs_to_galcen(ra_deg, dec_deg, l_deg, b_deg, d_kpc, pmra, pmdec, rv_kms):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    l_r, b_r = np.radians(l_deg), np.radians(b_deg)
    x = d_kpc * np.cos(b_r) * np.cos(l_r) - R_SUN
    y = d_kpc * np.cos(b_r) * np.sin(l_r)
    z = d_kpc * np.sin(b_r) + Z_SUN
    q = np.stack([x, y, z], axis=-1)

    k = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    p_hat = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    q_hat = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    v_eq = rv_kms[..., None] * k + (4.74047 * d_kpc)[..., None] * (pmra[..., None] * p_hat + pmdec[..., None] * q_hat)
    uvw = np.einsum("ij,...j->...i", A_G, v_eq)
    p = uvw + V_SUN
    return q, p


def integrate_batch(pot, q_arr: np.ndarray, p_arr: np.ndarray, ts_fwd, ts_bwd):
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Quantity(jnp.asarray(q_arr), "kpc"),
        p=u.Quantity(jnp.asarray(p_arr), "km/s"),
        t=u.Quantity(jnp.zeros(len(q_arr)), "Myr"),
    )
    orb_f = pot.evaluate_orbit(w0, ts_fwd)
    orb_b = pot.evaluate_orbit(w0, ts_bwd)
    xf = np.asarray(orb_f.q.x.uconvert("kpc").value)
    yf = np.asarray(orb_f.q.y.uconvert("kpc").value)
    zf = np.asarray(orb_f.q.z.uconvert("kpc").value)
    xb = np.asarray(orb_b.q.x.uconvert("kpc").value)
    yb = np.asarray(orb_b.q.y.uconvert("kpc").value)
    zb = np.asarray(orb_b.q.z.uconvert("kpc").value)
    if xf.shape[0] == len(ts_fwd) and xf.shape[1] == len(q_arr):
        xf, yf, zf = xf.T, yf.T, zf.T
        xb, yb, zb = xb.T, yb.T, zb.T
    x_all = np.concatenate([xb[:, ::-1], xf[:, 1:]], axis=1)
    y_all = np.concatenate([yb[:, ::-1], yf[:, 1:]], axis=1)
    z_all = np.concatenate([zb[:, ::-1], zf[:, 1:]], axis=1)
    r3d = np.sqrt(x_all**2 + y_all**2 + z_all**2)
    r_peri = np.min(r3d, axis=1)
    r_apo = np.max(r3d, axis=1)
    ecc = (r_apo - r_peri) / np.maximum(r_apo + r_peri, 1e-6)
    z_max = np.max(np.abs(z_all), axis=1)
    e_arr = np.asarray(orb_f.total_energy(pot).uconvert("km2 / s2").value)
    e0 = e_arr[0, :] if (e_arr.ndim == 2 and e_arr.shape[0] == len(ts_fwd)) else (e_arr[:, 0] if e_arr.ndim == 2 else e_arr)
    e_1e5 = e0 / 1e5
    lz_pro = -(q_arr[:, 0] * p_arr[:, 1] - q_arr[:, 1] * p_arr[:, 0])
    return r_peri, r_apo, ecc, z_max, e_1e5, lz_pro


def esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def main() -> None:
    pot = gp.MilkyWayPotential2022()
    dr4 = pd.read_csv(PROC / "dr4_targeted_confirmation_summary.csv")
    all_df = pd.read_parquet(PROC / "dr3_all1249_master_vetted.parquet").set_index("cluster_id")

    # Select all 12 newly 6D-confirmed Gold-5D clusters + Frontier 1-2070 (at d_iso=10.7 kpc & Sgr-consistent d=25 kpc)
    g5_new = dr4[(dr4["dr3_verdict"] == "GOLD_5D_VERIFIED") & (dr4["dr4_verdict"] == "DR4_6D_CONFIRMED")].copy()
    g5_new = g5_new.sort_values("significance_S", ascending=False)

    targets = []
    for _, r in g5_new.iterrows():
        cid = r["cluster_id"]
        a = all_df.loc[cid]
        d_val = float(r["dist_iso_kpc"])
        d_err = d_val * (0.07 if d_val < 2.0 else 0.12)
        n_rv = int(r["n_rvs_dr4_q10"])
        rv_med = float(r["rv4_q10_med_kms"])
        rv_mad = float(r["rv4_q10_mad_kms"])
        rv_err = max(rv_mad / np.sqrt(max(n_rv, 1)), 1.5)
        pm_err = max(float(r["pm4_disp_masyr"]) / np.sqrt(max(int(r["n_dr4_matched"]), 1)), 0.02)
        targets.append(
            {
                "cluster_id": cid,
                "label": cid,
                "dr3_verdict": r["dr3_verdict"],
                "ra_deg": float(a["ra_deg"]),
                "dec_deg": float(a["dec_deg"]),
                "glon_deg": float(a["glon_deg"]),
                "glat_deg": float(a["glat_deg"]),
                "d_kpc": d_val,
                "d_err": d_err,
                "pmra": float(r["pmra4_med_masyr"]),
                "pmdec": float(r["pmdec4_med_masyr"]),
                "pm_err": pm_err,
                "rv_kms": rv_med,
                "rv_err": rv_err,
                "n_rv_dr4": n_rv,
                "rv_mad": rv_mad,
            }
        )

    # Add 1-2070 at both d_iso (10.74 kpc) and Sgr-outskirts distance (25.0 kpc)
    r2070 = dr4[dr4["cluster_id"] == "1-2070"].iloc[0]
    a2070 = all_df.loc["1-2070"]
    for lbl, d_val, d_err in [("1-2070 (d_iso)", float(r2070["dist_iso_kpc"]), 1.3), ("1-2070 (d=25kpc Sgr)", 25.0, 2.5)]:
        targets.append(
            {
                "cluster_id": "1-2070",
                "label": lbl,
                "dr3_verdict": "FRONTIER_HIGH_VALUE",
                "ra_deg": float(a2070["ra_deg"]),
                "dec_deg": float(a2070["dec_deg"]),
                "glon_deg": float(a2070["glon_deg"]),
                "glat_deg": float(a2070["glat_deg"]),
                "d_kpc": d_val,
                "d_err": d_err,
                "pmra": float(r2070["pmra4_med_masyr"]),
                "pmdec": float(r2070["pmdec4_med_masyr"]),
                "pm_err": 0.03,
                "rv_kms": float(r2070["rv4_med_kms"]),
                "rv_err": float(r2070["rv4_mad_kms"]) / np.sqrt(6.0),
                "n_rv_dr4": int(r2070["n_rvs_dr4"]),
                "rv_mad": float(r2070["rv4_mad_kms"]),
            }
        )

    mdf = pd.DataFrame(targets)
    n_cl = len(mdf)
    ts_fwd = u.Quantity(jnp.linspace(0.0, 1000.0, 201), "Myr")
    ts_bwd = u.Quantity(jnp.linspace(0.0, -1000.0, 201), "Myr")

    q0, p0 = obs_to_galcen(
        mdf["ra_deg"].to_numpy(), mdf["dec_deg"].to_numpy(), mdf["glon_deg"].to_numpy(), mdf["glat_deg"].to_numpy(),
        mdf["d_kpc"].to_numpy(), mdf["pmra"].to_numpy(), mdf["pmdec"].to_numpy(), mdf["rv_kms"].to_numpy(),
    )
    rp0, ra0, ecc0, zm0, e0, lz0 = integrate_batch(pot, q0, p0, ts_fwd, ts_bwd)

    # 200x MC error propagation
    n_mc = 200
    rng = np.random.default_rng(20261202)
    d_mc = np.clip(mdf["d_kpc"].to_numpy()[:, None] + rng.normal(0, 1, (n_cl, n_mc)) * mdf["d_err"].to_numpy()[:, None], 0.05, 60.0)
    pmra_mc = mdf["pmra"].to_numpy()[:, None] + rng.normal(0, 1, (n_cl, n_mc)) * mdf["pm_err"].to_numpy()[:, None]
    pmdec_mc = mdf["pmdec"].to_numpy()[:, None] + rng.normal(0, 1, (n_cl, n_mc)) * mdf["pm_err"].to_numpy()[:, None]
    rv_mc = mdf["rv_kms"].to_numpy()[:, None] + rng.normal(0, 1, (n_cl, n_mc)) * mdf["rv_err"].to_numpy()[:, None]
    q_mc, p_mc = obs_to_galcen(
        np.repeat(mdf["ra_deg"].to_numpy()[:, None], n_mc, axis=1),
        np.repeat(mdf["dec_deg"].to_numpy()[:, None], n_mc, axis=1),
        np.repeat(mdf["glon_deg"].to_numpy()[:, None], n_mc, axis=1),
        np.repeat(mdf["glat_deg"].to_numpy()[:, None], n_mc, axis=1),
        d_mc, pmra_mc, pmdec_mc, rv_mc,
    )
    rp_m, ra_m, ecc_m, zm_m, e_m, lz_m = integrate_batch(pot, q_mc.reshape(-1, 3), p_mc.reshape(-1, 3), ts_fwd, ts_bwd)

    out = mdf[["cluster_id", "label", "dr3_verdict", "d_kpc", "n_rv_dr4", "rv_kms", "rv_mad"]].copy()
    out["r_peri_kpc"] = np.round(rp0, 2)
    out["r_peri_err"] = np.round(np.std(rp_m.reshape(n_cl, n_mc), axis=1), 2)
    out["r_apo_kpc"] = np.round(ra0, 2)
    out["r_apo_err"] = np.round(np.std(ra_m.reshape(n_cl, n_mc), axis=1), 2)
    out["ecc"] = np.round(ecc0, 3)
    out["ecc_err"] = np.round(np.std(ecc_m.reshape(n_cl, n_mc), axis=1), 3)
    out["z_max_kpc"] = np.round(zm0, 2)
    out["z_max_err"] = np.round(np.std(zm_m.reshape(n_cl, n_mc), axis=1), 2)
    out["E_1e5_km2s2"] = np.round(e0, 3)
    out["L_Z_pro_kpckms"] = np.round(lz0, 1)
    out.to_csv(PROC / "dr4_unlocked_galax_orbits.csv", index=False)

    print("=== GAIA DR4 NEWLY 6D-UNLOCKED GALAX ORBITS ===")
    print(out[["label", "d_kpc", "n_rv_dr4", "rv_kms", "rv_mad", "r_peri_kpc", "r_apo_kpc", "ecc", "z_max_kpc", "L_Z_pro_kpckms"]].to_string(index=False))

    # Build publication LaTeX Table 4: DR4-unlocked 6D Gold-5D clusters + key Frontier DR4 verdicts
    orb_idx = out[out["label"] == out["cluster_id"]].set_index("cluster_id")
    dr4_idx = dr4.set_index("cluster_id")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Targeted \\gaia{{}} DR4 astrometric and 6D radial-velocity verification for the {len(g5_new)} newly 6D-confirmed Gold-5D star clusters (top) and key Frontier and distant benchmarks (bottom).}}",
        r"\label{tab:dr4_confirm}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{llcccccccccl}",
        r"\toprule",
        r"Cluster & DR3 class & $G_{\rm med}$ & $d_{\rm iso}$ & $\sigma_{\mu,\mathrm{DR3}}$ & $\sigma_{\mu,\mathrm{DR4}}$ & $v_{\rm tan,int}^{\rm DR4}$ & $N_{\rm RVS}$ & $\mathrm{RV}_{\rm DR4}$ & $(r_{\rm peri}, r_{\rm apo})$ & $(e,\, z_{\max})$ & DR4 verdict \\",
        r"ID & & (mag) & (kpc) & ($\masyr$) & ($\masyr$) & ($\kms$) & (DR3$\to$DR4) & ($\kms$) & (kpc) & (---, kpc) & \\",
        r"\midrule",
    ]

    for _, r in g5_new.iterrows():
        cid = r["cluster_id"]
        o = orb_idx.loc[cid]
        rv_s = f"${r['rv4_q10_med_kms']:+.1f}\\pm{r['rv4_q10_mad_kms']:.1f}$"
        n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])} ({int(r['n_rvs_dr4_q10'])})"
        rpa_s = f"{o['r_peri_kpc']:.1f}--{o['r_apo_kpc']:.1f}"
        ez_s = f"{o['ecc']:.2f}, {o['z_max_kpc']:.2f}"
        v_orb = "DR4 6D thin-disc cluster" if float(o["z_max_kpc"]) <= 0.70 else "DR4 6D disc/transition"
        lines.append(
            f"\\texttt{{{esc(cid)}}} & Gold-5D & {r['g_med']:.2f} & {r['dist_iso_kpc']:.2f} & "
            f"{r['pm3_disp_masyr']:.3f} & {r['pm4_disp_masyr']:.3f} & {r['vtan4_int_kms']:.2f} & "
            f"{n_rv_s} & {rv_s} & {rpa_s} & {ez_s} & {v_orb} \\\\"
        )

    lines.append(r"\midrule")

    # Add distant flagship Gold-5D + key Frontier systems
    highlights = [
        ("1-1339", "Gold-5D", "Confirmed cold 5D (OB warp$^b$)"),
        ("1-1905", "Gold-5D", "Confirmed cold 5D (4.4\\,kpc)"),
        ("1-2052", "Gold-5D", "Confirmed cold 5D (4.0\\,Gyr)"),
        ("1-2070", "Frontier", "6D Sgr-outskirts overdensity$^a$"),
        ("1-2603", "Frontier", "DESI+DR4 RVs; heated feather"),
        ("1-2578", "Frontier", "Tight core; faint tail dispersed"),
        ("1-2051", "Frontier", "Wide RVs ($-26$ to $+55$); bulge field"),
        ("1-2399", "Frontier", "RV-hot thick disc (disfavoured)"),
    ]
    o2070_iso = out[out["label"] == "1-2070 (d_iso)"].iloc[0]
    o2070_sgr = out[out["label"] == "1-2070 (d=25kpc Sgr)"].iloc[0]
    for cid, cls_lbl, note in highlights:
        r = dr4_idx.loc[cid]
        d_s = f"{r['dist_iso_kpc']:.2f}"
        vtan_s = f"{r['vtan4_int_kms']:.2f}"
        if cid == "1-1339":
            d_s = f"{r['dist_iso_kpc']:.2f}$^b$"
            vtan_s = f"{r['vtan4_int_kms']:.2f}$^b$"
        if cid == "1-2070":
            d_s = "25.0$^a$"
            pm_br_int = np.sqrt(max(0.0, float(r["pm4_bright_masyr"]) ** 2 - 0.0264**2))
            vtan_s = f"{4.74047 * 25.0 * pm_br_int:.2f}$^a$"
            rv_s = f"${r['rv4_med_kms']:+.1f}\\pm{r['rv4_mad_kms']:.1f}^a$"
            n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])} ({int(r['n_rvs_dr4_q10'])})"
            rpa_s = f"{o2070_sgr['r_peri_kpc']:.1f}--{o2070_sgr['r_apo_kpc']:.1f}$^a$"
            ez_s = f"{o2070_sgr['ecc']:.2f}, {o2070_sgr['z_max_kpc']:.1f}$^a$"
        elif int(r["n_rvs_dr4_q10"]) >= 3 and pd.notna(r["rv4_q10_mad_kms"]):
            rv_s = f"${r['rv4_q10_med_kms']:+.1f}\\pm{r['rv4_q10_mad_kms']:.1f}$"
            n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])} ({int(r['n_rvs_dr4_q10'])})"
            rpa_s = r"$\cdots$"
            ez_s = r"$\cdots$"
        elif int(r["n_rvs_dr4"]) >= 2 and pd.notna(r["rv4_mad_kms"]):
            rv_s = f"${r['rv4_med_kms']:+.1f}\\pm{r['rv4_mad_kms']:.1f}$"
            n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])}"
            rpa_s = r"$\cdots$"
            ez_s = r"$\cdots$"
        elif int(r["n_rvs_dr4"]) == 1 and pd.notna(r["rv4_med_kms"]):
            rv_s = f"${r['rv4_med_kms']:+.1f}$"
            n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])}"
            rpa_s = r"$\cdots$"
            ez_s = r"$\cdots$"
        else:
            rv_s = r"$\cdots$"
            n_rv_s = f"{int(r['n_rvs_dr3'])}$\\to${int(r['n_rvs_dr4'])}"
            rpa_s = r"$\cdots$"
            ez_s = r"$\cdots$"
        lines.append(
            f"\\texttt{{{esc(cid)}}} & {cls_lbl} & {r['g_med']:.2f} & {d_s} & "
            f"{r['pm3_disp_masyr']:.3f} & {r['pm4_disp_masyr']:.3f} & {vtan_s} & "
            f"{n_rv_s} & {rv_s} & {rpa_s} & {ez_s} & {note} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"\\tablefoot{{The $N_{{\\rm RVS}}$ column lists total \\gaia{{}} DR3$\\to$DR4 RVS member counts, with the quality-filtered ($\\sigma_{{\\rm RV,err}} \\le 10\\,\\kms$) DR4 subset in parentheses where $\\ge 3$ stars are available. Orbits are integrated for $\\pm 1\\,\\mathrm{{Gyr}}$ in \\galax{{}} (\\texttt{{MilkyWayPotential2022}}) using \\gaia{{}} DR4 proper motions and radial velocities. $^a$\\texttt{{1-2070}} evaluated consistently at the Sagittarius-stream distance ($d = 25\\,\\mathrm{{kpc}}$, consistent with its DR4 ZP-corrected weighted parallax $+0.020 \\pm 0.010\\,\\mathrm{{mas}}$, three BHB stars at $G \\approx 18.1$--$18.5$, and an extended MIST fit at $d = 25$--$27\\,\\mathrm{{kpc}}$ yielding $\\Delta c = 0.027\\,\\mathrm{{mag}}$): bright-half $v_{{\\rm tan,int}} = 9.2\\,\\kms$ (all-32-star $16.5\\,\\kms$); all 6 DR4 RVS giants yield $+128.3 \\pm 11.6\\,\\kms$ (5 \\texttt{{q10}} stars: $+126.8 \\pm 21.2\\,\\kms$); at the automated DR3 grid distance $d_{{\\rm iso}} = {o2070_iso['d_kpc']:.2f}\\,\\mathrm{{kpc}}$, its orbit has $(r_{{\\rm peri}}, r_{{\\rm apo}}) = ({o2070_iso['r_peri_kpc']:.1f}, {o2070_iso['r_apo_kpc']:.1f})\\,\\mathrm{{kpc}}$, $e = {o2070_iso['ecc']:.2f}$, and $z_{{\\max}} = {o2070_iso['z_max_kpc']:.1f}\\,\\mathrm{{kpc}}$. $^b$Uniform DR3 pipeline values for \\texttt{{1-1339}} ($9.55\\,\\mathrm{{kpc}}$, $2.22\\,\\kms$); refitting its 24 DR4-coherent hot O/B/A members after removing 10 faint DR4 proper-motion outliers places it at $d = 15.5$--$19.5\\,\\mathrm{{kpc}}$ (age $63$--$89\\,\\mathrm{{Myr}}$, $\\Delta c = 0.023\\,\\mathrm{{mag}}$), matching its DR4 ZP-corrected parallax ($+0.0471 \\pm 0.0045\\,\\mathrm{{mas}} \\Rightarrow 21.2 \\pm 2.0\\,\\mathrm{{kpc}}$) and northern-warp circular kinematics ($v_{{\\rm tan,br}} = 2.9$--$3.6\\,\\kms$; Sec.~\\ref{{sec:disc_dr4}}).}}",
            r"\end{table*}",
        ]
    )

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    out_tex = TAB_DIR / "table4_dr4_confirmation.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_tex}")


if __name__ == "__main__":
    main()
