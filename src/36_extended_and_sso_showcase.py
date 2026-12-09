#!/usr/bin/env python3
"""Generate publication-grade 6-system showcase figure (Fig. 8 / Sec. 5.3) and DR4 6D galax orbits
for flagship DR4-confirmed extended associations, elongated tidal filaments, and single-star
overlap boundary structures from Appendix D.

Targets (6 rows x 3 cols: Sky+ellipse | Gaia DR4 VPD+RVS | CMD+MIST):
  1. 1-4879  (Nearby broad-CMD 6D cluster/corona: N=93, 93x, 30 DR4 RVS)
  2. 1-2950  (Elongated tidal filament: b/a=0.28, 45x, 7 DR4 RVS)
  3. 1-5079  (Diffuse 6D moving group: Sigma_ell=0.2x, 14 DR4 RVS at 4.4 km/s)
  4. 1-2306  (Elongated dissolving moving group: b/a=0.44, 6 DR4 RVS at 4.2 km/s)
  5. 1-5293  (High-|b| cold 6D group: b=-47.9 deg, 16x, 7 DR4 RVS at 4.2 km/s)
  6. 1-3718  (Single-star KCS20 overlap compact cluster: N=40, 40x, 17 DR4 RVS)
"""

from __future__ import annotations

from pathlib import Path
import astropy.coordinates as coord
import astropy.units as au
import galax.coordinates as gc
import galax.potential as gp
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import unxt as u

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ANN = PROC / "_annulus_batches"
FIGS = ROOT / "figures"

K_G = 0.789
K_BPRP = 0.413

SHOWCASE_6 = [
    ("1-4879", "Nearby 6D (broad CMD)"),
    ("1-2950", "Filament (b/a=0.28)"),
    ("1-4815", "Elongated (b/a=0.44)"),
    ("1-4831", "8.9 Gyr Track B"),
    ("1-5293", "High-|b| 6D group"),
    ("1-3718", "1-star KCS20 overlap"),
]


def tan_proj_arcmin(ra_deg: np.ndarray, dec_deg: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    da = a - a0
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(da)
    xi = np.cos(d) * np.sin(da) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(da)) / cos_c
    return np.degrees(xi) * 60.0, np.degrees(eta) * 60.0


def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def fmt_age_title(age_gyr: float) -> str:
    if age_gyr < 1.0:
        return f"{int(round(age_gyr * 1000))} Myr"
    return f"{age_gyr:.1f} Gyr"


def fit_50pct_ellipse(xi: np.ndarray, eta: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute robust 90%-clipped eigen-aligned 50%-enclosed ellipse (cx, cy, a50, b50, angle_deg)."""
    cx, cy = float(np.median(xi)), float(np.median(eta))
    dx, dy = xi - cx, eta - cy
    r = np.hypot(dx, dy)
    r90 = np.quantile(r, 0.90)
    keep = r <= max(r90, 1e-6)
    pts = np.vstack([dx[keep], dy[keep]])
    cov = np.cov(pts)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-8)
    vecs = vecs[:, order]
    # Project onto eigen axes and scale so 50% of all stars lie inside (u/a)^2 + (v/b)^2 <= 1
    u_proj = vecs[:, 0] @ np.vstack([dx, dy])
    v_proj = vecs[:, 1] @ np.vstack([dx, dy])
    s1, s2 = np.sqrt(vals[0]), np.sqrt(vals[1])
    q_norm = np.sqrt((u_proj / s1) ** 2 + (v_proj / s2) ** 2)
    scale = float(np.median(q_norm))
    a50, b50 = scale * s1, scale * s2
    angle_deg = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    return cx, cy, a50, b50, angle_deg


def integrate_dr4_orbits(rows: list[dict]) -> pd.DataFrame:
    pot = gp.MilkyWayPotential2022()
    frame = coord.Galactocentric()
    ts_fwd = u.Quantity(jnp.linspace(0.0, 1000.0, 201), "Myr")
    ts_bwd = u.Quantity(jnp.linspace(0.0, -1000.0, 201), "Myr")

    c = coord.SkyCoord(
        ra=[r["ra_deg"] for r in rows] * au.deg,
        dec=[r["dec_deg"] for r in rows] * au.deg,
        distance=[r["d_kpc"] for r in rows] * au.kpc,
        pm_ra_cosdec=[r["pmra4"] for r in rows] * au.mas / au.yr,
        pm_dec=[r["pmdec4"] for r in rows] * au.mas / au.yr,
        radial_velocity=[r["rv4_med"] for r in rows] * au.km / au.s,
        frame="icrs",
    ).transform_to(frame)
    q0 = np.stack(
        [c.x.to_value(au.kpc), c.y.to_value(au.kpc), c.z.to_value(au.kpc)],
        axis=-1,
    )
    p0 = np.stack(
        [c.v_x.to_value(au.km / au.s), c.v_y.to_value(au.km / au.s), c.v_z.to_value(au.km / au.s)],
        axis=-1,
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Quantity(jnp.asarray(q0), "kpc"),
        p=u.Quantity(jnp.asarray(p0), "km/s"),
        t=u.Quantity(jnp.zeros(len(q0)), "Myr"),
    )
    of = pot.evaluate_orbit(w0, ts_fwd)
    ob = pot.evaluate_orbit(w0, ts_bwd)
    xf = np.asarray(of.q.x.uconvert("kpc").value)
    yf = np.asarray(of.q.y.uconvert("kpc").value)
    zf = np.asarray(of.q.z.uconvert("kpc").value)
    xb = np.asarray(ob.q.x.uconvert("kpc").value)
    yb = np.asarray(ob.q.y.uconvert("kpc").value)
    zb = np.asarray(ob.q.z.uconvert("kpc").value)
    if xf.shape[0] == len(ts_fwd) and xf.shape[1] == len(q0):
        xf, yf, zf = xf.T, yf.T, zf.T
        xb, yb, zb = xb.T, yb.T, zb.T
    x_all = np.concatenate([xb[:, ::-1], xf[:, 1:]], axis=1)
    y_all = np.concatenate([yb[:, ::-1], yf[:, 1:]], axis=1)
    z_all = np.concatenate([zb[:, ::-1], zf[:, 1:]], axis=1)
    r3 = np.sqrt(x_all**2 + y_all**2 + z_all**2)
    r_peri = np.min(r3, axis=1)
    r_apo = np.max(r3, axis=1)
    ecc = (r_apo - r_peri) / np.maximum(r_apo + r_peri, 1e-6)
    z_max = np.max(np.abs(z_all), axis=1)
    lz_pro = -(q0[:, 0] * p0[:, 1] - q0[:, 1] * p0[:, 0])

    out = pd.DataFrame(rows)
    out["r_peri_kpc"] = np.round(r_peri, 2)
    out["r_apo_kpc"] = np.round(r_apo, 2)
    out["ecc"] = np.round(ecc, 3)
    out["z_max_kpc"] = np.round(z_max, 2)
    out["L_Z_pro_kpckms"] = np.round(lz_pro, 1)
    return out


def main() -> None:
    df_all = pd.read_parquet(PROC / "dr3_all1249_master_vetted.parquet").set_index("cluster_id")
    st_main = pd.read_csv(PROC / "dr3_all407_tier1_stress_tests.csv").set_index("cluster_id")
    st_sso = pd.read_csv(PROC / "dr3_single_star_overlap_stress_tests.csv").set_index("cluster_id")
    st_both = pd.concat([st_main, st_sso[~st_sso.index.isin(st_main.index)]])

    mem = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype(np.int64)
    gstars = pd.read_parquet(PROC / "dr3_all1249_gaia_stars.parquet")[
        ["source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp"]
    ]
    gstars["source_id"] = gstars["source_id"].astype(np.int64)

    dr4 = pd.read_parquet(PROC / "dr4_targeted_all122_stars.parquet").drop_duplicates("dr3_source_id")
    dr4["dr3_source_id"] = dr4["dr3_source_id"].astype(np.int64)
    dr4_idx = dr4.set_index("dr3_source_id")

    cids = [c for c, _ in SHOWCASE_6]
    mg = mem[mem["cluster_id"].isin(cids)].merge(gstars, on="source_id", how="left")
    mem_by_cid = {cid: grp for cid, grp in mg.groupby("cluster_id")}

    grid = pd.read_parquet(PROC / "mist_gaia_dr3_grid.parquet")
    iso_pts = {}
    for (feh, age), grp in grid[grid["phase"] >= 0.0].groupby(["feh", "log_age"]):
        if age <= 10.11 and len(grp) >= 15:
            iso_pts[(round(float(feh), 2), round(float(age), 2))] = (
                grp["BPRP"].to_numpy(dtype=float),
                grp["G"].to_numpy(dtype=float),
            )

    # First compute DR4 summary + 6D galax orbits for all 6 showcase targets
    orb_rows = []
    dr4_stats = {}
    for cid, tag in SHOWCASE_6:
        r = df_all.loc[cid]
        cs = mem_by_cid[cid]
        sub4 = dr4_idx.loc[dr4_idx.index.intersection(cs["source_id"].tolist())]
        d_kpc = float(r["dist_iso_kpc"])
        pm3 = float(r["pm_disp_tot_masyr"])
        pmra4_m, pmdec4_m = float(sub4["pmra"].median()), float(sub4["pmdec"].median())
        pm4 = float(np.hypot(mad_sigma(sub4["pmra"].to_numpy()), mad_sigma(sub4["pmdec"].to_numpy())))
        pm4_err = float(np.nanmedian(np.hypot(sub4["pmra_error"], sub4["pmdec_error"])))
        vtan4 = float(4.74047 * d_kpc * np.sqrt(max(0.0, pm4**2 - pm4_err**2)))
        rv_ok = sub4["radial_velocity"].notna() & (sub4["radial_velocity_error"].fillna(999.0) <= 10.0)
        n_rv4_q10 = int(rv_ok.sum())
        rv4_med = float(sub4.loc[rv_ok, "radial_velocity"].median())
        rv4_mad = mad_sigma(sub4.loc[rv_ok, "radial_velocity"].to_numpy())
        dr4_stats[cid] = {
            "sub4": sub4,
            "rv_ok_ids": set(sub4.index[rv_ok].tolist()),
            "pmra4": pmra4_m,
            "pmdec4": pmdec4_m,
            "pm4_ratio": pm4 / pm3,
            "vtan4": vtan4,
            "n_rv4_q10": n_rv4_q10,
            "rv4_med": rv4_med,
            "rv4_mad": rv4_mad,
        }
        orb_rows.append(
            {
                "cluster_id": cid,
                "category": tag,
                "ra_deg": float(r["ra_deg"]),
                "dec_deg": float(r["dec_deg"]),
                "d_kpc": d_kpc,
                "pmra4": pmra4_m,
                "pmdec4": pmdec4_m,
                "rv4_med": rv4_med,
                "rv4_mad": rv4_mad,
                "n_rv4_q10": n_rv4_q10,
                "vtan4_kms": round(vtan4, 2),
                "pm4_ratio": round(pm4 / pm3, 2),
            }
        )

    orb_df = integrate_dr4_orbits(orb_rows)
    orb_df.to_csv(PROC / "dr4_extended_and_sso_orbits.csv", index=False)
    print("=== DR4 6D GALAX ORBITS FOR 6 SHOWCASE EXTENDED / BOUNDARY SYSTEMS ===")
    print(orb_df[["cluster_id", "category", "d_kpc", "n_rv4_q10", "rv4_med", "rv4_mad", "vtan4_kms", "r_peri_kpc", "r_apo_kpc", "ecc", "z_max_kpc", "L_Z_pro_kpckms"]].to_string(index=False))

    # Build 6 x 3 figure tuned for crisp single-column A&A legibility
    nrows = len(SHOWCASE_6)
    fig, axes = plt.subplots(
        nrows,
        3,
        figsize=(6.4, 2.08 * nrows),
        dpi=220,
        gridspec_kw={
            "width_ratios": [1.0, 1.0, 1.38],
            "left": 0.08,
            "right": 0.99,
            "top": 0.985,
            "bottom": 0.03,
            "wspace": 0.44,
            "hspace": 0.34,
        },
    )
    for row_i, (cid, tag) in enumerate(SHOWCASE_6):
        r = df_all.loc[cid]
        sr = st_both.loc[cid]
        cs = mem_by_cid[cid]
        ds = dr4_stats[cid]
        sub4 = ds["sub4"]
        ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
        fld = pd.read_parquet(ANN / f"ht_samp_{cid}.parquet")
        fld["source_id"] = fld["source_id"].astype(np.int64)
        fld = fld[~fld["source_id"].isin(set(cs["source_id"]))]

        # (1) Sky panel with 50%-enclosed eigen-ellipse
        ax = axes[row_i, 0]
        f_xi, f_eta = tan_proj_arcmin(fld["ra"].to_numpy(float), fld["dec"].to_numpy(float), ra0, dec0)
        c_xi, c_eta = tan_proj_arcmin(cs["ra"].to_numpy(float), cs["dec"].to_numpy(float), ra0, dec0)
        ax.scatter(f_xi, f_eta, s=4.0, c="0.78", alpha=0.55, rasterized=True)
        ax.scatter(c_xi, c_eta, s=26, c="crimson", edgecolors="k", lw=0.35, zorder=4)
        cx, cy, a50, b50, ang = fit_50pct_ellipse(c_xi, c_eta)
        ell = Ellipse(
            (cx, cy),
            width=2.0 * a50,
            height=2.0 * b50,
            angle=ang,
            fill=False,
            edgecolor="#d95f02",
            lw=1.6,
            ls="--",
            zorder=5,
        )
        ax.add_patch(ell)
        lim = max(float(r["r90_arcmin"]) * 1.25, 22.0)
        ax.set_xlim(lim, -lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        corners = [
            (0.03, 0.94, "left", "top", lambda x, y: (x > 0.2 * lim) & (y > 0.45 * lim)),
            (0.97, 0.94, "right", "top", lambda x, y: (x < -0.2 * lim) & (y > 0.45 * lim)),
            (0.03, 0.06, "left", "bottom", lambda x, y: (x > 0.2 * lim) & (y < -0.45 * lim)),
            (0.97, 0.06, "right", "bottom", lambda x, y: (x < -0.2 * lim) & (y < -0.45 * lim)),
        ]
        bx, by, bha, bva, _ = min(corners, key=lambda c: int(np.sum(c[4](c_xi, c_eta))))
        ax.text(
            bx,
            by,
            tag,
            transform=ax.transAxes,
            va=bva,
            ha=bha,
            fontsize=7.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="0.4", alpha=0.90),
            zorder=6,
        )
        ax.set_title(
            f"{cid} | $b/a={sr['axis_ratio_ba']:.2f}$\n$r_{{50}}={r['r50_pc']:.1f}$ pc, "
            f"${sr['sigma_core_field_pm']:.1f}\\times$",
            fontsize=9.1,
            pad=3.5,
        )
        if row_i == nrows - 1:
            ax.set_xlabel(r"$\xi$ (East, arcmin)", fontsize=9.8)
        ax.set_ylabel(r"$\eta$ (arcmin)", fontsize=9.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.8)

        # (2) Gaia DR4 VPD panel highlighting DR4 RVS stars
        ax = axes[row_i, 1]
        ax.scatter(fld["pmra"], fld["pmdec"], s=4.0, c="0.78", alpha=0.55, rasterized=True)
        has_rv = sub4.index.isin(ds["rv_ok_ids"])
        ax.scatter(sub4.loc[~has_rv, "pmra"], sub4.loc[~has_rv, "pmdec"], s=24, c="navy", edgecolors="w", lw=0.3, zorder=4)
        ax.scatter(
            sub4.loc[has_rv, "pmra"],
            sub4.loc[has_rv, "pmdec"],
            s=52,
            marker="*",
            c="#fdae61",
            edgecolors="k",
            lw=0.5,
            zorder=5,
            label="DR4 RVS",
        )
        if row_i == 0:
            ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.90, handletextpad=0.25)
        pmr0, pmd0 = ds["pmra4"], ds["pmdec4"]
        span = max(float(r["pm_disp_tot_masyr"]) * 7.5, 2.5)
        ax.set_xlim(pmr0 - span, pmr0 + span)
        ax.set_ylim(pmd0 - span, pmd0 + span)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"$v_{{\\rm t,4}}={ds['vtan4']:.1f}$ ({ds['pm4_ratio']:.2f}$\\times$)\n"
            f"RV=${ds['rv4_med']:+.0f}\\pm{ds['rv4_mad']:.1f}$ ({ds['n_rv4_q10']})",
            fontsize=9.1,
            pad=3.5,
        )
        if row_i == nrows - 1:
            ax.set_xlabel(r"$\mu_{\alpha*}$ ($\mathrm{mas\,yr^{-1}}$)", fontsize=9.8)
        ax.set_ylabel(r"$\mu_\delta$", fontsize=9.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.8)

        # (3) CMD panel with clean continuous phase>=0 MIST v1.2 isochrone
        ax = axes[row_i, 2]
        ax.scatter(fld["bp_rp"], fld["phot_g_mean_mag"], s=4.0, c="0.78", alpha=0.45, rasterized=True)
        ax.scatter(cs["bp_rp"], cs["phot_g_mean_mag"], s=26, c="#1b9e77", edgecolors="k", lw=0.35, zorder=4)
        key = (round(float(r["feh_iso"]), 2), round(float(r["log_age"]), 2))
        glo, ghi = float(cs["phot_g_mean_mag"].min()) - 1.0, float(cs["phot_g_mean_mag"].max()) + 0.5
        clo, chi = float(cs["bp_rp"].min()) - 0.4, float(cs["bp_rp"].max()) + 0.4
        if key in iso_pts:
            ic, ig = iso_pts[key]
            ic_o = ic + K_BPRP * float(r["av_iso"])
            ig_o = ig + float(r["dm_iso"]) + K_G * float(r["av_iso"])
            vis = (ig_o >= glo) & (ig_o <= ghi) & (ic_o >= clo) & (ic_o <= chi)
            ax.plot(ic_o[vis], ig_o[vis], color="crimson", lw=2.0, zorder=5)
        ax.set_xlim(clo, chi)
        ax.set_ylim(ghi, glo)
        age_s = fmt_age_title(float(r["age_gyr"]))
        ax.set_title(
            f"{age_s}, $d={r['dist_iso_kpc']:.2f}$ kpc\n"
            f"$\\Delta c={r['cmd_resid_mag']:.3f}$ ($p={sr['p_cmd_perm']:.4f}$)",
            fontsize=9.2,
            pad=3.5,
        )
        if row_i == nrows - 1:
            ax.set_xlabel(r"$G_{\rm BP} - G_{\rm RP}$ (mag)", fontsize=9.8)
        ax.set_ylabel(r"$G$ (mag)", fontsize=9.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.8)

    out_png = FIGS / "dr3_extended_and_sso_showcase.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
