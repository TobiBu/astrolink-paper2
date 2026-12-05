#!/usr/bin/env python3
"""Integrate 6D Milky Way orbits in galax.potential.MilkyWayPotential2022 (JAX)
with 30x Monte-Carlo uncertainty propagation for all Gold & Frontier clusters with spectroscopic RVs!

Sign convention:
  Right-handed Galactocentric Cartesian: Sun at (X, Y, Z) = (-8.178, 0, +0.0208) kpc,
  V_sun = (11.1, 248.0, 7.25) km/s (U toward GC, V toward l=90 deg, W toward NGP).
  We report prograde-positive azimuthal angular momentum L_Z_pro = R_G * V_phi = -(X*V_Y - Y*V_X),
  so the solar circle has L_Z_pro ~ +2,028 kpc km/s (and E ~ -1.50 x 10^5 km^2/s^2).

Outputs:
- data/processed/dr3_galax_orbits.csv
- figures/dr3_galactic_orbits_galax.png
"""

from __future__ import annotations

from pathlib import Path

import galax.coordinates as gc
import galax.potential as gp
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import unxt as u

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"

# Standard Hipparcos/Gaia ICRS -> Galactic rotation matrix
A_G = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)
R_SUN = 8.178
Z_SUN = 0.0208
V_SUN = np.array([11.1, 248.0, 7.25])  # km/s


def obs_to_galcen(ra_deg, dec_deg, l_deg, b_deg, d_kpc, pmra, pmdec, rv_kms):
    """Vectorized conversion from observed (ra, dec, l, b, d, pmra, pmdec, rv) to Galactocentric (q [kpc], p [km/s])."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    l_r, b_r = np.radians(l_deg), np.radians(b_deg)

    # Positions (kpc)
    x = d_kpc * np.cos(b_r) * np.cos(l_r) - R_SUN
    y = d_kpc * np.cos(b_r) * np.sin(l_r)
    z = d_kpc * np.sin(b_r) + Z_SUN
    q = np.stack([x, y, z], axis=-1)

    # Velocities (km/s)
    k = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    p_hat = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    q_hat = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    v_eq = rv_kms[..., None] * k + (4.74047 * d_kpc)[..., None] * (pmra[..., None] * p_hat + pmdec[..., None] * q_hat)
    uvw = np.einsum("ij,...j->...i", A_G, v_eq)
    p = uvw + V_SUN
    return q, p


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pot = gp.MilkyWayPotential2022()

    st = pd.read_csv(PROC_DIR / "dr3_gold_and_frontier_stress_tests.csv")
    all_df = pd.read_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet").set_index("cluster_id")

    # Build orbit target table: ALL verified Gold + Track B Frontier (+ 1-450 benchmark) with >= 1 spec RV
    keep_verdicts = {"GOLD_6D_VERIFIED", "GOLD_5D_VERIFIED", "FRONTIER_HIGH_VALUE", "FRONTIER_DESI_6D"}
    rv_cids = st[(st["n_spec_rv"] >= 1) & (st["stress_verdict"].isin(keep_verdicts) | (st["cluster_id"] == "1-450"))]["cluster_id"].tolist()

    st_idx = st.set_index("cluster_id")
    meta_rows = []
    for cid in rv_cids:
        ra = all_df.loc[cid]
        if pd.isna(ra["spec_rv_med"]) or pd.isna(ra["dist_iso_kpc"]):
            continue
        verdict = st_idx.loc[cid, "stress_verdict"] if cid in st_idx.index else "FRONTIER_DESI_6D"
        # Distance uncertainty: ~8% for parallax-anchored nearby clusters, ~12% for distant isochrone clusters
        d_val = float(ra["dist_iso_kpc"])
        d_err = d_val * (0.07 if d_val < 2.0 else 0.12)
        n_rv = int(ra["n_spec_rv"])
        rv_mad = float(ra["spec_rv_mad"]) if pd.notna(ra["spec_rv_mad"]) else 10.0
        rv_err = max(rv_mad / np.sqrt(max(n_rv, 1)), 1.5) if n_rv >= 2 else 8.0
        pm_err = max(float(ra["pm_disp_tot_masyr"]) / np.sqrt(max(int(ra["n_stars"]), 1)), 0.05)

        meta_rows.append(
            {
                "cluster_id": cid,
                "stress_verdict": verdict,
                "ra_deg": float(ra["ra_deg"]),
                "dec_deg": float(ra["dec_deg"]),
                "glon_deg": float(ra["glon_deg"]),
                "glat_deg": float(ra["glat_deg"]),
                "d_kpc": d_val,
                "d_err": d_err,
                "pmra": float(ra["pmra_med_masyr"]),
                "pmdec": float(ra["pmdec_med_masyr"]),
                "pm_err": pm_err,
                "rv_kms": float(ra["spec_rv_med"]),
                "rv_err": rv_err,
                "n_spec_rv": n_rv,
                "age_gyr": float(ra["age_gyr"]) if pd.notna(ra["age_gyr"]) else np.nan,
            }
        )

    mdf = pd.DataFrame(meta_rows)
    n_cl = len(mdf)
    print(f"Integrating galax MilkyWayPotential2022 orbits for {n_cl} clusters (+ 200x MC realizations = {n_cl * 201} orbits)...", flush=True)

    # Time grid: 0 -> +1000 Myr (201 steps, 5 Myr) for forward & 0 -> -1000 Myr for backward (full 2 Gyr span!)
    ts_fwd = u.Quantity(jnp.linspace(0.0, 1000.0, 201), "Myr")
    ts_bwd = u.Quantity(jnp.linspace(0.0, -1000.0, 201), "Myr")

    # Vectorize fiducial orbits (batch of n_cl)
    q0_fid, p0_fid = obs_to_galcen(
        mdf["ra_deg"].to_numpy(), mdf["dec_deg"].to_numpy(), mdf["glon_deg"].to_numpy(), mdf["glat_deg"].to_numpy(),
        mdf["d_kpc"].to_numpy(), mdf["pmra"].to_numpy(), mdf["pmdec"].to_numpy(), mdf["rv_kms"].to_numpy(),
    )

    def integrate_batch(q_arr: np.ndarray, p_arr: np.ndarray):
        w0 = gc.PhaseSpaceCoordinate(
            q=u.Quantity(jnp.asarray(q_arr), "kpc"),
            p=u.Quantity(jnp.asarray(p_arr), "km/s"),
            t=u.Quantity(jnp.zeros(len(q_arr)), "Myr"),
        )
        orb_f = pot.evaluate_orbit(w0, ts_fwd)
        orb_b = pot.evaluate_orbit(w0, ts_bwd)
        # Concatenate positions along time axis (shape: (n_batch, n_t))
        xf = np.asarray(orb_f.q.x.uconvert("kpc").value)
        yf = np.asarray(orb_f.q.y.uconvert("kpc").value)
        zf = np.asarray(orb_f.q.z.uconvert("kpc").value)
        xb = np.asarray(orb_b.q.x.uconvert("kpc").value)
        yb = np.asarray(orb_b.q.y.uconvert("kpc").value)
        zb = np.asarray(orb_b.q.z.uconvert("kpc").value)
        # Note galax output shape is (n_t, n_batch) or (n_batch, n_t) -> align so axis 0 = batch, axis 1 = time
        if xf.shape[0] == len(ts_fwd) and xf.shape[1] == len(q_arr):
            xf, yf, zf = xf.T, yf.T, zf.T
            xb, yb, zb = xb.T, yb.T, zb.T
        x_all = np.concatenate([xb[:, ::-1], xf[:, 1:]], axis=1)
        y_all = np.concatenate([yb[:, ::-1], yf[:, 1:]], axis=1)
        z_all = np.concatenate([zb[:, ::-1], zf[:, 1:]], axis=1)
        r3d = np.sqrt(x_all**2 + y_all**2 + z_all**2)
        rcyl = np.hypot(x_all, y_all)
        r_peri = np.min(r3d, axis=1)
        r_apo = np.max(r3d, axis=1)
        ecc = (r_apo - r_peri) / np.maximum(r_apo + r_peri, 1e-6)
        z_max = np.max(np.abs(z_all), axis=1)

        # Total energy E (in 10^5 km^2/s^2) and prograde-positive L_Z (kpc km/s) at t=0
        e_arr = np.asarray(orb_f.total_energy(pot).uconvert("km2 / s2").value)
        if e_arr.ndim == 2:
            e0 = e_arr[0, :] if e_arr.shape[0] == len(ts_fwd) else e_arr[:, 0]
        else:
            e0 = e_arr
        e_1e5 = e0 / 1e5
        # L_Z_pro = -(x * vy - y * vx) -> +2,028 kpc km/s at solar circle!
        lz_pro = -(q_arr[:, 0] * p_arr[:, 1] - q_arr[:, 1] * p_arr[:, 0])
        return r_peri, r_apo, ecc, z_max, e_1e5, lz_pro, x_all, y_all, z_all, rcyl

    rp0, ra0, ecc0, zm0, e0, lz0, x_tr, y_tr, z_tr, r_tr = integrate_batch(q0_fid, p0_fid)

    # 200x Monte-Carlo uncertainty propagation (all 200*n_cl orbits vectorized in one JAX call!)
    n_mc = 200
    rng = np.random.default_rng(2026)
    d_mc = np.clip(mdf["d_kpc"].to_numpy()[:, None] + rng.normal(0, 1, (n_cl, n_mc)) * mdf["d_err"].to_numpy()[:, None], 0.05, 50.0)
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
    rp_m, ra_m, ecc_m, zm_m, e_m, lz_m, *_ = integrate_batch(q_mc.reshape(-1, 3), p_mc.reshape(-1, 3))
    rp_err = np.std(rp_m.reshape(n_cl, n_mc), axis=1)
    ra_err = np.std(ra_m.reshape(n_cl, n_mc), axis=1)
    ecc_err = np.std(ecc_m.reshape(n_cl, n_mc), axis=1)
    zm_err = np.std(zm_m.reshape(n_cl, n_mc), axis=1)
    e_err = np.std(e_m.reshape(n_cl, n_mc), axis=1)
    lz_err = np.std(lz_m.reshape(n_cl, n_mc), axis=1)

    # Classify dynamical population cleanly from (e, z_max, r_peri, r_apo)
    dyn_pop = []
    for rp, ra_v, ec, zm in zip(rp0, ra0, ecc0, zm0):
        if zm > 2.5 or ec > 0.45:
            dyn_pop.append("Halo / Inner-Halo")
        elif zm > 0.7 or ec > 0.22:
            dyn_pop.append("Thick Disk / Transition")
        elif ra_v > 11.5:
            dyn_pop.append("Outer Thin Disk")
        else:
            dyn_pop.append("Thin Disk")

    out = mdf[["cluster_id", "stress_verdict", "n_spec_rv", "d_kpc", "rv_kms", "age_gyr"]].copy()
    out["r_peri_kpc"] = np.round(rp0, 2)
    out["r_peri_err"] = np.round(rp_err, 2)
    out["r_apo_kpc"] = np.round(ra0, 2)
    out["r_apo_err"] = np.round(ra_err, 2)
    out["ecc"] = np.round(ecc0, 3)
    out["ecc_err"] = np.round(ecc_err, 3)
    out["z_max_kpc"] = np.round(zm0, 2)
    out["z_max_err"] = np.round(zm_err, 2)
    out["E_1e5_km2s2"] = np.round(e0, 3)
    out["E_err"] = np.round(e_err, 3)
    out["L_Z_pro_kpckms"] = np.round(lz0, 1)
    out["L_Z_err"] = np.round(lz_err, 1)
    out["dyn_population"] = dyn_pop
    out.to_csv(PROC_DIR / "dr3_galax_orbits.csv", index=False)

    print("\n=== GALAX MILKYWAYPOTENTIAL2022 ORBIT SUMMARY ===", flush=True)
    print(out["dyn_population"].value_counts().to_string())
    print("\nNon-Thin-Disk / Outer-Disk / Key Showcase Orbits:")
    key_show = out[(out["dyn_population"] != "Thin Disk") | (out["cluster_id"].isin(["1-3741", "1-3365", "1-4382", "1-3718", "1-4875", "1-4970", "1-5293"]))]
    print(key_show[["cluster_id", "stress_verdict", "n_spec_rv", "r_peri_kpc", "r_apo_kpc", "ecc", "z_max_kpc", "E_1e5_km2s2", "L_Z_pro_kpckms", "dyn_population"]].to_string(index=False))

    # =========================================================================
    # FIGURE: 4-Panel Publication-Grade Galactic Dynamics (galax MilkyWayPotential2022)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4), dpi=155)
    v_pal = {
        "GOLD_6D_VERIFIED": ("#006d2c", "*", 115, "DR3 Gold-6D"),
        "GOLD_5D_VERIFIED": ("#2ca25f", "o", 60, "DR3 Gold-5D"),
        "FRONTIER_HIGH_VALUE": ("#756bb1", "^", 75, "Frontier high-value"),
        "FRONTIER_DESI_6D": ("#e7298a", "P", 105, "Frontier DESI 6D"),
        "TIER1_BORDERLINE_PROMISING": ("#fe9929", "s", 45, "Benchmark (1-450)"),
        "FAIL_DUST_WINDOW": ("#de2d26", "X", 60, "Dust window"),
    }

    # Compute exact circular-orbit curve E_circ(L_Z) in MilkyWayPotential2022 for R in [1.0, 22.0] kpc
    r_circ = np.linspace(1.0, 22.0, 80)
    q_c = u.Quantity(jnp.stack([jnp.asarray(r_circ), jnp.zeros_like(r_circ), jnp.zeros_like(r_circ)], axis=-1), "kpc")
    # Circular speed v_c = sqrt(R * dPhi/dR)
    acc_c = np.asarray(pot.acceleration(q_c, t=u.Quantity(0.0, "Myr")).uconvert("km2 / (s2 kpc)").value)
    vc = np.sqrt(np.maximum(0.0, -r_circ * acc_c[:, 0]))
    phi_c = np.asarray(pot.potential(q_c, t=u.Quantity(0.0, "Myr")).uconvert("km2 / s2").value)
    e_circ = (phi_c + 0.5 * vc**2) / 1e5
    lz_circ = r_circ * vc

    # (a) Lindblad Integrals of Motion (L_Z vs E)
    ax = axes[0, 0]
    ax.plot(lz_circ, e_circ, "k--", lw=1.2, alpha=0.65, label="Circular orbit boundary ($e=0$, $Z=0$)")
    for v, (col, mk, sz, vlbl) in v_pal.items():
        s = out[out["stress_verdict"] == v]
        if not s.empty:
            ax.errorbar(s["L_Z_pro_kpckms"], s["E_1e5_km2s2"], xerr=s["L_Z_err"], yerr=s["E_err"], fmt="none", ecolor=col, alpha=0.4, lw=0.8)
            s_hi = s[s["n_spec_rv"] >= 3]
            s_lo = s[s["n_spec_rv"] < 3]
            if not s_hi.empty:
                ax.scatter(s_hi["L_Z_pro_kpckms"], s_hi["E_1e5_km2s2"], c=col, marker=mk, s=sz, edgecolors="k", lw=0.45, label=f"{vlbl} ({len(s)})", zorder=4)
            if not s_lo.empty:
                lbl_use = f"{vlbl} ({len(s)})" if s_hi.empty else None
                ax.scatter(s_lo["L_Z_pro_kpckms"], s_lo["E_1e5_km2s2"], facecolors="white", edgecolors=col, marker=mk, s=sz, lw=1.35, label=lbl_use, zorder=4)
    ax.scatter([], [], facecolors="white", edgecolors="0.25", marker="o", s=45, lw=1.35, label=r"Open: provisional $N_{\rm RV}\leq 2$")
    lbl_a = {
        "1-2051": (8, -4, False),
        "1-2603": (-38, 6, False),
        "1-2399": (18, -14, True),
        "1-450": (14, -10, True),
        "1-1932": (-42, 12, True),
        "1-2578": (-42, 10, True),
        "1-1481": (-38, 12, True),
    }
    for _, rr in out.iterrows():
        if rr["cluster_id"] in lbl_a:
            dx, dy, use_arr = lbl_a[rr["cluster_id"]]
            kw = dict(arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7)) if use_arr else {}
            ax.annotate(rr["cluster_id"], (rr["L_Z_pro_kpckms"], rr["E_1e5_km2s2"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, **kw)
    ax.set_xlabel(r"Prograde angular momentum $L_Z = R_G V_\phi$ ($\mathrm{kpc\,km\,s^{-1}}$)")
    ax.set_ylabel(r"Total orbital energy $E$ ($10^5\ \mathrm{km}^2\ \mathrm{s}^{-2}$)")
    ax.set_title("(a) Integrals of motion ($E$–$L_Z$) in MilkyWayPotential2022")
    ax.legend(fontsize=7.1, loc="lower right")
    ax.grid(True, alpha=0.25)

    # (b) Orbital Eccentricity e vs Maximum Vertical Height z_max
    ax = axes[0, 1]
    for v, (col, mk, sz, vlbl) in v_pal.items():
        s = out[out["stress_verdict"] == v]
        if not s.empty:
            ax.errorbar(s["ecc"], s["z_max_kpc"], xerr=s["ecc_err"], yerr=s["z_max_err"], fmt="none", ecolor=col, alpha=0.35, lw=0.8)
            s_hi = s[s["n_spec_rv"] >= 3]
            s_lo = s[s["n_spec_rv"] < 3]
            if not s_hi.empty:
                ax.scatter(s_hi["ecc"], s_hi["z_max_kpc"], c=col, marker=mk, s=sz, edgecolors="k", lw=0.45, label=f"{vlbl} ({len(s)})", zorder=4)
            if not s_lo.empty:
                lbl_use = f"{vlbl} ({len(s)})" if s_hi.empty else None
                ax.scatter(s_lo["ecc"], s_lo["z_max_kpc"], facecolors="white", edgecolors=col, marker=mk, s=sz, lw=1.35, label=lbl_use, zorder=4)
    ax.scatter([], [], facecolors="white", edgecolors="0.25", marker="o", s=45, lw=1.35, label=r"Open: provisional $N_{\rm RV}\leq 2$")
    lbl_b = {
        "1-2051": (5, 4), "1-2603": (6, 2), "1-2399": (5, 3), "1-2578": (5, 3),
        "1-1932": (5, 4), "1-3322": (6, -8), "1-5293": (6, -8), "1-450": (-34, 4), "1-3365": (5, -2),
        "1-3741": (5, 2), "1-1481": (5, 2), "1-1203": (-18, 7), "1-407": (-14, -12),
    }
    for _, rr in out.iterrows():
        if rr["cluster_id"] in lbl_b:
            ax.annotate(rr["cluster_id"], (rr["ecc"], rr["z_max_kpc"]), xytext=lbl_b[rr["cluster_id"]], textcoords="offset points", fontsize=7.6)
    ax.axhline(0.7, ls="--", lw=0.9, c="steelblue", alpha=0.65, label="Thin / thick disc ($z_{\\max}=0.7$ kpc)")
    ax.axvline(0.22, ls=":", lw=0.9, c="darkorange", alpha=0.7, label="Circular / eccentric ($e=0.22$)")
    ax.set_yscale("log")
    ax.set_xlim(-0.02, max(0.56, out["ecc"].max() + 0.08))
    ax.set_ylim(0.03, max(12.0, out["z_max_kpc"].max() * 1.4))
    ax.set_xlabel("Orbital eccentricity $e$")
    ax.set_ylabel(r"Maximum vertical excursion $z_{\max}$ (kpc)")
    ax.set_title("(b) Orbital eccentricity vs. maximum vertical excursion")
    ax.legend(fontsize=7.1, loc="lower right")
    ax.grid(True, which="both", alpha=0.25)

    # (c) Meridional (R, Z) Orbit Trajectories (+/- 500 Myr) for Flagship Gold vs Frontier
    ax = axes[1, 0]
    traj_ids = [
        ("1-3781", "#006d2c", "1-3781 (Gold-6D thin disc)"),
        ("1-3365", "#2ca25f", "1-3365 (Gold-6D 1.4 Gyr disc)"),
        ("1-4831", "#41b6c4", "1-4831 (Gold-6D high-$|b|$)"),
        ("1-2051", "#d95f02", "1-2051 (1 RV; DR4 RV-hot)"),
        ("1-2578", "#756bb1", "1-2578 (1 RV; inner-halo cand.)"),
        ("1-2603", "#e7298a", "1-2603 (DESI Anticentre feather)"),
        ("1-2399", "#984ea3", "1-2399 (2 RVs; DR4 RV-hot)"),
        ("1-1932", "#a65628", "1-1932 (1 RV; DR4 disfavoured)"),
    ]
    cid_to_idx = {c: i for i, c in enumerate(mdf["cluster_id"])}
    # Use central +/- 500 Myr slice (indices 100..300 of 401-point -1000..+1000 Myr trajectory)
    s_lo, s_hi = 100, 301
    for cid, col, lbl in traj_ids:
        if cid in cid_to_idx:
            i = cid_to_idx[cid]
            ax.plot(r_tr[i, s_lo:s_hi], z_tr[i, s_lo:s_hi], color=col, lw=1.35, alpha=0.82, label=lbl)
            ax.scatter([r_tr[i, 200]], [z_tr[i, 200]], c=col, s=55, edgecolors="k", lw=0.6, zorder=5)
    ax.scatter([R_SUN], [Z_SUN], marker="*", s=160, c="gold", edgecolors="k", lw=0.7, zorder=6, label="Sun")
    ax.axhline(0, color="k", ls=":", lw=0.7, alpha=0.5)
    ax.set_xlabel("Galactocentric Cylindrical Radius $R$ (kpc)")
    ax.set_ylabel("Vertical Height $Z$ (kpc)")
    ax.set_title(r"(c) Meridional $(R, Z)$ Orbits ($\pm 500$ Myr in MilkyWayPotential2022)")
    ax.legend(fontsize=7.0, loc="upper left", ncol=1)
    ax.grid(True, alpha=0.25)

    # (d) Top-Down (X, Y) Galactic Plane Orbits (+/- 300 Myr)
    ax = axes[1, 1]
    s_lo2, s_hi2 = 140, 261
    for cid, col, lbl in traj_ids:
        if cid in cid_to_idx:
            i = cid_to_idx[cid]
            ax.plot(x_tr[i, s_lo2:s_hi2], y_tr[i, s_lo2:s_hi2], color=col, lw=1.35, alpha=0.82)
            ax.scatter([x_tr[i, 200]], [y_tr[i, 200]], c=col, s=55, edgecolors="k", lw=0.6, zorder=5, label=cid)
    ax.scatter([0], [0], marker="+", s=120, c="k", lw=1.5, label="Galactic Centre")
    ax.scatter([-R_SUN], [0], marker="*", s=160, c="gold", edgecolors="k", lw=0.7, zorder=6, label="Sun")
    for rc_rad in (4.0, 8.18, 12.0, 16.0):
        th = np.linspace(0, 2 * np.pi, 180)
        ax.plot(rc_rad * np.cos(th), rc_rad * np.sin(th), ls=":", color="gray", lw=0.6, alpha=0.5)
    ax.set_aspect("equal", "box")
    ax.set_xlim(-22, 22)
    ax.set_ylim(-22, 22)
    ax.set_xlabel("Galactocentric $X$ (kpc)")
    ax.set_ylabel("Galactocentric $Y$ (kpc)")
    ax.set_title(r"(d) Top-down $(X, Y)$ Galactic plane orbits ($\pm 300$ Myr)")
    ax.legend(fontsize=7.0, loc="upper right", ncol=2)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dr3_galactic_orbits_galax.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {PROC_DIR / 'dr3_galax_orbits.csv'} & {FIG_DIR / 'dr3_galactic_orbits_galax.png'}", flush=True)


if __name__ == "__main__":
    main()
