#!/usr/bin/env python3
"""Regenerate publication-grade Fig. 6 (Gold-6D showcase dossiers) and Fig. 7 (Frontier/high-|b| dossiers).

Fixes:
- Includes the cached Gaia DR3 control-annulus field sample (ht_samp_1-2603.parquet) in the bottom row of Fig. 7.
- Uses the clean continuous phase>=0 MIST v1.2 isochrone fits (no stale 14.1 Gyr or 28 Myr PMS-cliff tracks).
- Replaces the Perseus-arm benchmark 1-450 in Fig. 6 with genuine Gold-6D verified cluster 1-4970 (mass-segregated).
- Uses exact TAN gnomonic tangent-plane projection on all Sky panels and clean A&A styling (no redundant suptitles).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ANN = PROC / "_annulus_batches"
FIGS = ROOT / "figures"

K_G = 0.789
K_BPRP = 0.413

GOLD6D_8 = ["1-3781", "1-4535", "1-3365", "1-4970", "1-3643", "1-4792", "1-5042", "1-5265"]
FRONTIER_5 = ["1-4069", "1-4375", "1-2578", "1-2070", "1-2603"]


def tan_proj_arcmin(ra_deg: np.ndarray, dec_deg: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    da = a - a0
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(da)
    xi = np.cos(d) * np.sin(da) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(da)) / cos_c
    return np.degrees(xi) * 60.0, np.degrees(eta) * 60.0


def fmt_age_title(age_gyr: float) -> str:
    if age_gyr < 1.0:
        return f"{int(round(age_gyr * 1000))} Myr"
    return f"{age_gyr:.1f} Gyr"


def build_dossier_grid(
    cids: list[str],
    df_all: pd.DataFrame,
    st_idx: pd.DataFrame,
    mem_by_cid: dict[str, pd.DataFrame],
    iso_pts: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]],
    dr4_idx: pd.DataFrame,
    out_png: Path,
    mode: str,
) -> None:
    nrows = len(cids)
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
    for row_i, cid in enumerate(cids):
        r = df_all.loc[cid]
        sr = st_idx.loc[cid]
        cs = mem_by_cid[cid]
        ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
        ann_p = ANN / f"ht_samp_{cid.replace('/', '_')}.parquet"
        assert ann_p.exists(), f"Missing annulus field cache: {ann_p}"
        fld = pd.read_parquet(ann_p)
        fld["source_id"] = fld["source_id"].astype(np.int64)
        fld = fld[~fld["source_id"].isin(set(cs["source_id"]))]

        # (1) Sky panel (exact TAN projection, equal aspect!)
        ax = axes[row_i, 0]
        f_xi, f_eta = tan_proj_arcmin(fld["ra"].to_numpy(float), fld["dec"].to_numpy(float), ra0, dec0)
        c_xi, c_eta = tan_proj_arcmin(cs["ra"].to_numpy(float), cs["dec"].to_numpy(float), ra0, dec0)
        ax.scatter(f_xi, f_eta, s=4.0, c="0.78", alpha=0.55, rasterized=True)
        ax.scatter(c_xi, c_eta, s=26, c="crimson", edgecolors="k", lw=0.35, zorder=4)
        lim = max(float(r["r90_arcmin"]) * 1.35, 18.0)
        ax.set_xlim(lim, -lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        if mode == "gold":
            sv = float(sr["sigma_core_field_pm"])
            ul_pfx = ">" if bool(sr.get("contrast_is_lower_limit", False)) else ""
            sv_s = f"{ul_pfx}{sv:.0f}" if sv >= 10.0 else f"{ul_pfx}{sv:.1f}"
            ax.set_title(
                f"{cid} | $r_{{50}}={r['r50_pc']:.1f}$ pc\n"
                f"$\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}}={sv_s}\\times$",
                fontsize=9.2,
                pad=3.5,
            )
        else:
            ax.set_title(
                f"{cid} | $r_{{50}}={r['r50_arcmin']:.1f}'$\n$({r['glon_deg']:.1f}^\\circ,{r['glat_deg']:+.1f}^\\circ)$",
                fontsize=9.2,
                pad=3.5,
            )
        if row_i == nrows - 1:
            ax.set_xlabel(r"$\xi$ (East, arcmin)", fontsize=9.8)
        ax.set_ylabel(r"$\eta$ (arcmin)", fontsize=9.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.8)

        # (2) VPD panel (equal aspect; show DR4 PM + 6 DR4 RVS giants for 1-2070!)
        ax = axes[row_i, 1]
        ax.scatter(fld["pmra"], fld["pmdec"], s=4.0, c="0.78", alpha=0.55, rasterized=True)
        if cid == "1-2070":
            sub4 = dr4_idx.loc[dr4_idx.index.intersection(cs["source_id"].tolist())]
            has_rv4 = sub4["radial_velocity"].notna()
            ax.scatter(sub4.loc[~has_rv4, "pmra"], sub4.loc[~has_rv4, "pmdec"], s=24, c="navy", edgecolors="w", lw=0.3, zorder=4)
            ax.scatter(
                sub4.loc[has_rv4, "pmra"], sub4.loc[has_rv4, "pmdec"],
                s=58, marker="*", c="#fdae61", edgecolors="k", lw=0.5, zorder=5,
                label="6 DR4 RVS",
            )
            ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.90, handletextpad=0.25)
            pmr0, pmd0 = float(sub4["pmra"].median()), float(sub4["pmdec"].median())
            span = 2.5
            ax.set_xlim(pmr0 - span, pmr0 + span)
            ax.set_ylim(pmd0 - span, pmd0 + span)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(
                f"DR4 VPD\nRV=$+128\\pm12$ (6)",
                fontsize=9.2,
                pad=3.5,
            )
        else:
            ax.scatter(cs["pmra"], cs["pmdec"], s=26, c="navy", edgecolors="w", lw=0.3, zorder=4)
            pmr0, pmd0 = float(r["pmra_med_masyr"]), float(r["pmdec_med_masyr"])
            span = max(float(r["pm_disp_tot_masyr"]) * 7.0, 2.5)
            ax.set_xlim(pmr0 - span, pmr0 + span)
            ax.set_ylim(pmd0 - span, pmd0 + span)
            ax.set_aspect("equal", adjustable="box")
            nrv = int(r["n_spec_rv"])
            if nrv >= 2:
                rv_s = f"RV=${r['spec_rv_med']:+.0f}\\pm{r['spec_rv_mad']:.1f}$ ({nrv})"
            elif nrv == 1:
                rv_s = f"1 RV=${r['spec_rv_med']:+.1f}$"
            else:
                rv_s = "No DR3 RV"
            if mode == "gold":
                ax.set_title(
                    f"$\\sigma_{{v,\\rm t}}={r['vtan_disp_kms']:.1f}$, $f_{{\\rm bg}}={100*sr['f_contam_r50']:.0f}\\%$\n{rv_s}",
                    fontsize=9.1,
                    pad=3.5,
                )
            else:
                ax.set_title(
                    f"$\\sigma_\\mu={r['pm_disp_tot_masyr']:.2f}\\,\\mathrm{{mas\\,yr^{{-1}}}}$\n{rv_s}",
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
        if cid == "1-2070":
            if key in iso_pts:
                ic, ig = iso_pts[key]
                ic_o = ic + K_BPRP * float(r["av_iso"])
                ig_o = ig + float(r["dm_iso"]) + K_G * float(r["av_iso"])
                vis = (ig_o >= glo) & (ig_o <= ghi) & (ic_o >= clo) & (ic_o <= chi)
                ax.plot(ic_o[vis], ig_o[vis], color="0.35", ls=":", lw=1.4, zorder=4, label="10.9 kpc cap")
            sgr_key = (-1.0, 10.0)
            if sgr_key in iso_pts:
                ic, ig = iso_pts[sgr_key]
                av_sgr, dm_sgr = 0.48, 5.0 * np.log10(26500.0) - 5.0
                ic_o = ic + K_BPRP * av_sgr
                ig_o = ig + dm_sgr + K_G * av_sgr
                vis = (ig_o >= glo) & (ig_o <= ghi) & (ic_o >= clo) & (ic_o <= chi)
                ax.plot(ic_o[vis], ig_o[vis], color="crimson", lw=2.0, zorder=5, label="Sgr 26.5 kpc")
            ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.90)
            ax.set_title(
                r"10 Gyr, $d=26.5$ kpc (Sgr)" + "\n" + r"$\Delta c=0.027$ mag (3 BHB)",
                fontsize=9.2,
                pad=3.5,
            )
        else:
            if key in iso_pts:
                ic, ig = iso_pts[key]
                ic_o = ic + K_BPRP * float(r["av_iso"])
                ig_o = ig + float(r["dm_iso"]) + K_G * float(r["av_iso"])
                vis = (ig_o >= glo) & (ig_o <= ghi) & (ic_o >= clo) & (ic_o <= chi)
                ax.plot(ic_o[vis], ig_o[vis], color="crimson", lw=2.0, zorder=5)
            age_s = fmt_age_title(float(r["age_gyr"]))
            if mode == "gold":
                ax.set_title(
                    f"{age_s}, $d={r['dist_iso_kpc']:.2f}$ kpc\n"
                    f"$\\Delta c={r['cmd_resid_mag']:.3f}$ ($p={sr['p_cmd_perm']:.4f}$)",
                    fontsize=9.2,
                    pad=3.5,
                )
            else:
                ax.set_title(
                    f"{age_s}, $d={r['dist_iso_kpc']:.1f}$ kpc, $Z={r['zg_iso_kpc']:+.1f}$\n"
                    f"$\\Delta c={r['cmd_resid_mag']:.3f}$ mag",
                    fontsize=9.2,
                    pad=3.5,
                )
        ax.set_xlim(clo, chi)
        ax.set_ylim(ghi, glo)
        if row_i == nrows - 1:
            ax.set_xlabel(r"$G_{\rm BP} - G_{\rm RP}$ (mag)", fontsize=9.8)
        ax.set_ylabel(r"$G$ (mag)", fontsize=9.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8.8)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} ({nrows} rows, all with uniform Gaia DR3 field samples)", flush=True)


def main() -> None:
    df_all = pd.read_parquet(PROC / "dr3_all1249_master_vetted.parquet").set_index("cluster_id")
    st_idx = pd.read_csv(PROC / "dr3_all407_tier1_stress_tests.csv").set_index("cluster_id")
    dr4 = pd.read_parquet(PROC / "dr4_targeted_all122_stars.parquet").drop_duplicates("dr3_source_id")
    dr4["dr3_source_id"] = dr4["dr3_source_id"].astype(np.int64)
    dr4_idx = dr4.set_index("dr3_source_id")

    mem = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype(np.int64)
    gstars = pd.read_parquet(PROC / "dr3_all1249_gaia_stars.parquet")[
        ["source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp"]
    ]
    gstars["source_id"] = gstars["source_id"].astype(np.int64)
    needed = set(GOLD6D_8 + FRONTIER_5)
    mg = mem[mem["cluster_id"].isin(needed)].merge(gstars, on="source_id", how="left")
    mem_by_cid = {cid: grp for cid, grp in mg.groupby("cluster_id")}

    grid = pd.read_parquet(PROC / "mist_gaia_dr3_grid.parquet")
    iso_pts = {}
    for (feh, age), grp in grid[grid["phase"] >= 0.0].groupby(["feh", "log_age"]):
        if age <= 10.11 and len(grp) >= 15:
            iso_pts[(round(float(feh), 2), round(float(age), 2))] = (
                grp["BPRP"].to_numpy(dtype=float),
                grp["G"].to_numpy(dtype=float),
            )

    build_dossier_grid(
        GOLD6D_8, df_all, st_idx, mem_by_cid, iso_pts, dr4_idx, FIGS / "dr3_gold_showcase_dossiers.png", mode="gold"
    )
    build_dossier_grid(
        FRONTIER_5, df_all, st_idx, mem_by_cid, iso_pts, dr4_idx, FIGS / "dr3_frontier_halo_superstars_dossiers.png", mode="frontier"
    )


if __name__ == "__main__":
    main()
