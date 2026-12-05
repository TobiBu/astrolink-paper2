#!/usr/bin/env python3
"""Uniform Six-Test Validation Suite Across ALL 407 Isolated Tier 1 Candidates (+ Track B Frontier).

Eliminates any intermediate pre-selection gap (previously 81/407) by running ALL SIX quantitative
tests uniformly on EVERY ONE of the 407 isolated Tier 1 new cluster candidates plus the 15 Tier 2
Frontier halo/outer-disc/bulge targets (including DESI-confirmed 1-2603 and dust benchmark 1-705):

1. Exact 3D kinematic (pmra, pmdec, parallax) outer-annulus surface-density contrast & contamination
2. 300x spatially uniform G-matched local-field CMD permutation test (p_CMD, Z_CMD)
3. Parallax-matched dust-window null test (Delta A_G)
4. Non-parametric 2D radial mass segregation (one-sided Mann-Whitney U test, p_mseg)
5. 2D truncated Plummer radial-profile MLE & 1-sample KS test (r_core_pc, plummer_ks_p)
6. Gaia DR3 scanning-law & astrometric quality audit (visibility_periods, excess_noise, ipd_harmonic, RUWE)

Reuses existing cached annulus files under data/processed/_annulus_batches/ (~81 already cached)
and queries only the remaining ~341 clusters via ARI TAP in parallel.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import kstest, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
ANN_DIR = PROC_DIR / "_annulus_batches"
FIG_DIR = ROOT / "figures"

IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
ARI_TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"
ESA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
TAP_ENDPOINTS = [IRSA_TAP]
HDRS = {"User-Agent": "AstroLink-on-DR4/0.5 (All-1409 Uniform Validation)"}

K_G = 0.789
K_BPRP = 0.413
SCALE_C = 5.0

# Track B Frontier halo / bulge / outer-disc / stream targets (evaluated alongside all Tier 1)
FRONTIER_TIER2_IDS: list[str] = [
    "1-2603", "1-4069", "1-4375", "1-2070", "1-2399", "1-2308", "1-3722", "1-2344", "1-3066", "1-705", "1-2950",
]
FRONTIER_HIGHLIGHT_IDS: list[str] = [
    "1-2603", "1-2578", "1-4069", "1-4375", "1-2070", "1-2051",
    "1-3662", "1-2399", "1-2308", "1-3722", "1-2344", "1-1932", "1-1481",
]
FRONTIER_IDS: list[str] = list(dict.fromkeys(FRONTIER_TIER2_IDS + FRONTIER_HIGHLIGHT_IDS + ["1-450"]))


def compute_elliptical_footprint(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray, r50_fallback: float) -> dict:
    """Compute eigen-aligned 2D elliptical 50%-enclosed footprint area and major-axis PA."""
    dra = ((ra - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 60.0
    ddec = (dec - dec0) * 60.0
    ok = np.isfinite(dra) & np.isfinite(ddec)
    dra, ddec = dra[ok], ddec[ok]
    if len(dra) < 6:
        r_eff = max(r50_fallback, 0.5)
        return {
            "axis_ratio_ba": 1.0,
            "pa_major_rad": 0.0,
            "a50_arcmin": r_eff,
            "b50_arcmin": r_eff,
            "area_core_ell": float(np.pi * r_eff**2),
        }
    rr = np.hypot(dra, ddec)
    keep = rr <= np.percentile(rr, 90)
    if int(keep.sum()) < 5:
        keep = np.ones(len(rr), dtype=bool)
    cov = np.cov(dra[keep], ddec[keep])
    evals, evecs = np.linalg.eigh(cov)  # ascending: index 0 = minor, index 1 = major
    sig_b = float(np.sqrt(max(evals[0], 1e-6)))
    sig_a = float(np.sqrt(max(evals[1], 1e-6)))
    ba = float(np.clip(sig_b / max(sig_a, 1e-6), 0.15, 1.0))
    # Major eigenvector (dra, ddec)
    v_maj = evecs[:, 1]
    pa_maj = float(np.arctan2(v_maj[1], v_maj[0]))
    proj = np.column_stack([dra, ddec]) @ evecs
    q = np.hypot(proj[:, 0] / max(sig_b, 1e-4), proj[:, 1] / max(sig_a, 1e-4))
    q50 = float(np.median(q))
    a50 = max(q50 * sig_a, 0.5)
    b50 = max(q50 * sig_b, 0.35)
    # Never let the elliptical core exceed the circular area artificially due to outlier scaling
    area_ell = float(np.pi * a50 * b50)
    return {
        "axis_ratio_ba": round(ba, 3),
        "pa_major_rad": pa_maj,
        "a50_arcmin": round(a50, 2),
        "b50_arcmin": round(b50, 2),
        "area_core_ell": area_ell,
    }


def angular_sep_arcmin(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.radians(ra1), np.radians(dec1)
    r2, d2 = np.radians(ra2), np.radians(dec2)
    a = np.sin((d2 - d1) / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2.0) ** 2
    return np.degrees(2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))) * 60.0


def galactocentric_6d(
    l_deg: float, b_deg: float, d_kpc: float, pmra: float, pmdec: float, rv_kms: float, ra_deg: float, dec_deg: float
) -> tuple[float, float, float]:
    if not all(np.isfinite([l_deg, b_deg, d_kpc, pmra, pmdec, rv_kms, ra_deg, dec_deg])):
        return np.nan, np.nan, np.nan
    A_G = np.array(
        [
            [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
            [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
            [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
        ]
    )
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    k_vec = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    p_vec = np.array([-np.sin(ra), np.cos(ra), 0.0])
    q_vec = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    v_eq = rv_kms * k_vec + 4.74047 * d_kpc * (pmra * p_vec + pmdec * q_vec)
    uvw = A_G @ v_eq
    vx, vy, vz = uvw[0] + 11.1, uvw[1] + 248.0, uvw[2] + 7.25
    l_r, b_r = np.radians(l_deg), np.radians(b_deg)
    xg = d_kpc * np.cos(b_r) * np.cos(l_r) - 8.178
    yg = d_kpc * np.cos(b_r) * np.sin(l_r)
    rg = np.hypot(xg, yg)
    if rg < 1e-4:
        return np.nan, np.nan, np.nan
    vr = (xg * vx + yg * vy) / rg
    vphi = (-xg * vy + yg * vx) / rg
    return round(float(vr), 1), round(float(vphi), 1), round(float(vz), 1)


def tap_csv(q: str, endpoint: str = IRSA_TAP, timeout: int = 60, retries: int = 3) -> pd.DataFrame:
    eps = [endpoint, ARI_TAP if endpoint != ARI_TAP else IRSA_TAP]
    for att in range(1, retries + 1):
        ep = eps[(att - 1) % len(eps)]
        q_use = q.replace("gaiadr3.gaia_source", "gaia_dr3_source") if ep == IRSA_TAP else q
        payload = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q_use}).encode("utf-8")
        try:
            req = urllib.request.Request(ep, data=payload, headers=HDRS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if not raw.strip() or raw.lstrip().startswith("<"):
                if att == retries:
                    return pd.DataFrame()
                time.sleep(1.5 * att)
                continue
            return pd.read_csv(io.StringIO(raw))
        except urllib.error.HTTPError as e:
            if e.code == 403 and att == 1:
                raise
            if att == retries:
                return pd.DataFrame()
            time.sleep(1.5 * att)
        except Exception:
            if att == retries:
                return pd.DataFrame()
            time.sleep(1.5 * att)
    return pd.DataFrame()


def fetch_exact_annulus_stats_and_sample(
    cid: str,
    ra0: float,
    dec0: float,
    r_in_am: float,
    r_out_am: float,
    g_min: float,
    g_max: float,
    endpoint: str = IRSA_TAP,
) -> tuple[dict, pd.DataFrame]:
    safe = cid.replace("/", "_")
    meta_out = ANN_DIR / f"ht_meta_{safe}.json"
    samp_out = ANN_DIR / f"ht_samp_{safe}.parquet"
    if meta_out.exists() and samp_out.exists():
        try:
            m_cached = json.loads(meta_out.read_text())
            s_cached = pd.read_parquet(samp_out)
            if m_cached.get("n_ann_tot", 0) > 0 and len(s_cached) > 0:
                return m_cached, s_cached
        except Exception:
            pass

    rin_d, rout_d = r_in_am / 60.0, r_out_am / 60.0
    g_hi = min(g_max + 0.3, 20.5)
    g_lo = max(g_min - 0.5, 3.0)

    q_outer = (
        "SELECT COUNT(*) AS n_tot, COUNT(ag_gspphot) AS n_ag, SUM(ag_gspphot) AS sum_ag "
        "FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.5f}, {dec0:.5f}, {rout_d:.4f})) = 1 "
        f"AND phot_g_mean_mag BETWEEN {g_lo:.2f} AND {g_hi:.2f} "
        "AND pmra IS NOT NULL AND bp_rp IS NOT NULL"
    )
    q_inner = (
        "SELECT COUNT(*) AS n_tot, COUNT(ag_gspphot) AS n_ag, SUM(ag_gspphot) AS sum_ag "
        "FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.5f}, {dec0:.5f}, {rin_d:.4f})) = 1 "
        f"AND phot_g_mean_mag BETWEEN {g_lo:.2f} AND {g_hi:.2f} "
        "AND pmra IS NOT NULL AND bp_rp IS NOT NULL"
    )
    df_out = tap_csv(q_outer, endpoint=endpoint, timeout=50)
    df_in = tap_csv(q_inner, endpoint=endpoint, timeout=50)
    n_out = int(df_out["n_tot"].iloc[0]) if (not df_out.empty and pd.notna(df_out["n_tot"].iloc[0])) else 0
    n_in = int(df_in["n_tot"].iloc[0]) if (not df_in.empty and pd.notna(df_in["n_tot"].iloc[0])) else 0
    n_ann_tot = max(0, n_out - n_in)
    ag_out_mean_val = None
    if not df_out.empty and not df_in.empty:
        n_ag_ann = (int(df_out["n_ag"].iloc[0] or 0) - int(df_in["n_ag"].iloc[0] or 0))
        if n_ag_ann > 0 and pd.notna(df_out["sum_ag"].iloc[0]):
            s_in = float(df_in["sum_ag"].iloc[0]) if pd.notna(df_in["sum_ag"].iloc[0]) else 0.0
            ag_out_mean_val = (float(df_out["sum_ag"].iloc[0]) - s_in) / n_ag_ann

    cone_scale = (rout_d**2) / max(rout_d**2 - rin_d**2, 1e-6)
    n_cone_est = int(max(n_ann_tot, 2000) * cone_scale)
    mod_k = max(1, int(np.ceil(n_cone_est / 2000.0)))
    mod_clause = f" AND MOD(random_index, {mod_k}) = 0" if mod_k > 1 else ""
    q_samp = (
        "SELECT TOP 3500 source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, ag_gspphot "
        "FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.5f}, {dec0:.5f}, {rout_d:.4f})) = 1 "
        f"AND phot_g_mean_mag BETWEEN {g_lo:.2f} AND {g_hi:.2f} "
        f"AND pmra IS NOT NULL AND bp_rp IS NOT NULL{mod_clause}"
    )
    df_samp = tap_csv(q_samp, endpoint=endpoint, timeout=60)
    if not df_samp.empty:
        df_samp["source_id"] = df_samp["source_id"].astype("int64")

    if n_ann_tot == 0 and not df_samp.empty:
        seps_tmp = angular_sep_arcmin(ra0, dec0, df_samp["ra"].to_numpy(dtype=float), df_samp["dec"].to_numpy(dtype=float))
        n_ann_tot = int(np.sum((seps_tmp >= r_in_am) & (seps_tmp <= r_out_am)) * mod_k)

    meta = {
        "n_ann_tot": n_ann_tot,
        "mod_k": mod_k,
        "ag_out_mean": float(ag_out_mean_val) if ag_out_mean_val is not None else None,
        "ag_in_med": None,
        "n_ag_in": 0,
        "r_in_am": r_in_am,
        "r_out_am": r_out_am,
    }
    meta_out.write_text(json.dumps(meta))
    df_samp.to_parquet(samp_out, index=False)
    return meta, df_samp


def fit_plummer_king_mle(r_arcmin: np.ndarray) -> dict:
    r = r_arcmin[np.isfinite(r_arcmin) & (r_arcmin >= 0)]
    if len(r) < 10:
        return {"r_plummer_arcmin": np.nan, "r_core_arcmin": np.nan, "plummer_ks_p": np.nan, "king_c_est": np.nan}
    rmax = max(float(np.max(r)) * 1.05, 1.0)
    r_med = max(float(np.median(r)), 0.3)

    def neg_ll(log_a):
        a = float(np.exp(log_a[0]))
        norm = (rmax**2) / (rmax**2 + a**2)
        pdf = (2.0 * np.maximum(r, 1e-4) * a**2 / ((r**2 + a**2) ** 2)) / max(norm, 1e-9)
        return -float(np.sum(np.log(np.maximum(pdf, 1e-15))))

    res = minimize(neg_ll, x0=[np.log(r_med)], method="Nelder-Mead")
    a_hat = float(np.exp(res.x[0]))
    norm = (rmax**2) / (rmax**2 + a_hat**2)
    cdf_fn = lambda x: np.clip(((x**2) / (x**2 + a_hat**2)) / norm, 0.0, 1.0)
    _, ks_p = kstest(r, cdf_fn)
    r_core = 0.643 * a_hat
    king_c = np.log10(max(rmax / max(r_core, 0.1), 1.01))
    return {
        "r_plummer_arcmin": round(a_hat, 2),
        "r_core_arcmin": round(r_core, 2),
        "plummer_ks_p": round(float(ks_p), 4),
        "king_c_est": round(float(king_c), 2),
    }


def fetch_astrom_quality_all(sids: list[int]) -> pd.DataFrame:
    """Fetch Gaia DR3 scanning-law, astrometric quality, AND ag_gspphot in cached batches."""
    cache_p = PROC_DIR / "_all407_astrom_quality_stars.parquet"
    have_df = pd.DataFrame()
    if cache_p.exists():
        have_df = pd.read_parquet(cache_p)
    if not have_df.empty and "ag_gspphot" in have_df.columns:
        have_df["source_id"] = have_df["source_id"].astype("int64")
        have_set = set(have_df["source_id"].tolist())
    else:
        have_df = pd.DataFrame()
        have_set = set()

    missing = sorted(set(int(s) for s in sids) - have_set)
    print(f"Gaia astrometric quality + ag_gspphot audit: {len(have_set)} cached, {len(missing)} remaining to fetch...", flush=True)
    if missing:
        batch_sz = 500
        batches = [missing[i : i + batch_sz] for i in range(0, len(missing), batch_sz)]

        def _fetch_b(idx_b: int, b_ids: list[int]) -> pd.DataFrame:
            id_s = ",".join(map(str, b_ids))
            q = (
                "SELECT source_id, astrometric_excess_noise, ipd_gof_harmonic_amplitude, "
                "visibility_periods_used, phot_bp_rp_excess_factor, ruwe, ag_gspphot "
                f"FROM gaiadr3.gaia_source WHERE source_id IN ({id_s})"
            )
            ep = TAP_ENDPOINTS[idx_b % len(TAP_ENDPOINTS)]
            dfb = tap_csv(q, endpoint=ep, timeout=50)
            if not dfb.empty:
                dfb["source_id"] = dfb["source_id"].astype("int64")
            return dfb

        parts = [have_df] if not have_df.empty else []
        done = 0
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_fetch_b, i, b) for i, b in enumerate(batches)]
            for fut in as_completed(futs):
                dfb = fut.result()
                if not dfb.empty:
                    parts.append(dfb)
                done += 1
                if done % 10 == 0 or done == len(batches):
                    print(f"  Astrometry+A_G batch progress: {done}/{len(batches)}", flush=True)
        have_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["source_id"]).reset_index(drop=True)
        have_df.to_parquet(cache_p, index=False)
    return have_df


def make_all407_diagnostic_plot(st_df: pd.DataFrame) -> None:
    """Publication-ready 4-panel stress-test diagnostic plot across ALL Tier 1 + Frontier clusters."""
    # Exclude auxiliary SingleStar_Overlap appendix pool from the main Tier 1 + Frontier figure
    st_df = st_df[st_df["pool"] != "SingleStar_Overlap"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=220)
    plt.subplots_adjust(wspace=0.26, hspace=0.28)

    g6 = st_df["stress_verdict"] == "GOLD_6D_VERIFIED"
    g5 = st_df["stress_verdict"] == "GOLD_5D_VERIFIED"
    fr = st_df["stress_verdict"].isin(["FRONTIER_HIGH_VALUE", "FRONTIER_DESI_6D"])
    dw = st_df["stress_verdict"] == "FAIL_DUST_WINDOW"
    bd = ~(g6 | g5 | fr | dw)

    styles = [
        (bd, f"Tier 1 borderline / extended ({int(bd.sum())})", "#999999", "o", 20, 0.40, "none", 2),
        (g5, f"DR3 Gold-5D ({int(g5.sum())})", "#2166ac", "*", 85, 0.90, "k", 4),
        (g6, f"DR3 Gold-6D ({int(g6.sum())})", "#1b7837", "*", 115, 0.95, "k", 5),
        (fr, f"Frontier high-value ({int(fr.sum())})", "#d95f02", "^", 72, 0.95, "k", 5),
        (dw, f"Dust window rejected ({int(dw.sum())})", "#e41a1c", "X", 90, 0.98, "k", 6),
    ]

    # (a) Local 5D elliptical phase-space contrast vs Z_CMD
    ax = axes[0, 0]
    ax.axhline(3.0, color="#1b7837", ls="--", lw=1.0, alpha=0.75)
    ax.axvline(3.0, color="#1b7837", ls="--", lw=1.0, alpha=0.75)
    for mask, lbl, col, mk, sz, al, ec, zo in styles:
        s = st_df[mask]
        if len(s):
            ax.scatter(
                np.clip(s["z_cmd_perm"].to_numpy(dtype=float), -2, 32),
                np.clip(s["sigma_core_field_pm"].to_numpy(dtype=float), 0.08, 120),
                c=col, marker=mk, s=sz, alpha=al, edgecolors=ec, lw=0.45, zorder=zo, label=lbl,
            )
    ax.set_yscale("log")
    ax.set_xlim(-1.5, 30)
    ax.set_ylim(0.08, 90)
    ax.set_xlabel(r"Local-field CMD permutation significance $Z_{\rm CMD}$ ($\sigma$)")
    ax.set_ylabel(r"Exact elliptical 5D contrast $\Sigma_{\rm core,ell}/\Sigma_{\rm field,5D}$ ($G \leq G_{75}$)")
    ax.set_title(f"(a) Exact local 5D contrast vs. CMD significance ($N={len(st_df)}$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.6)
    ax.grid(alpha=0.22, which="both")

    # (b) Expected contamination vs p_CMD
    ax = axes[0, 1]
    ax.axvline(0.02, color="#1b7837", ls="--", lw=1.0, alpha=0.75)
    ax.axhline(0.333, color="#1b7837", ls="--", lw=1.0, alpha=0.75)
    for mask, lbl, col, mk, sz, al, ec, zo in styles:
        s = st_df[mask]
        if len(s):
            ax.scatter(
                np.clip(s["p_cmd_perm"].to_numpy(dtype=float), 0.0025, 1.0),
                np.clip(s["f_contam_r50"].to_numpy(dtype=float), 0.0, 1.02),
                c=col, marker=mk, s=sz, alpha=al, edgecolors=ec, lw=0.45, zorder=zo,
            )
    ax.set_xscale("log")
    ax.set_xlim(0.0022, 1.1)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"Empirical local-field CMD permutation $p_{\rm CMD}$")
    ax.set_ylabel(r"Exact 5D core field contamination $f_{\rm contam}$ ($G \leq G_{75}$)")
    ax.set_title("(b) Core contamination vs. CMD permutation probability")
    ax.grid(alpha=0.22, which="both")

    # (c) Parallax-matched Dust-Window Null Test
    ax = axes[1, 0]
    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.axvline(3.0, color="#1b7837", ls="--", lw=1.0, alpha=0.75)
    ax.axhline(-0.45, color="#e41a1c", ls="--", lw=1.0, alpha=0.75)
    for mask, lbl, col, mk, sz, al, ec, zo in styles:
        s = st_df[mask]
        if len(s):
            ax.scatter(
                np.clip(s["sigma_core_field_pm"].to_numpy(dtype=float), 0.08, 120),
                np.clip(s["delta_ag_dust"].to_numpy(dtype=float), -1.1, 1.1),
                c=col, marker=mk, s=sz, alpha=al, edgecolors=ec, lw=0.45, zorder=zo,
            )
    # Annotate rejected dust windows and spiral-arm benchmark 1-450
    for cid_a, dx, dy in [
        ("1-705", -42, -16),
        ("1-2809", -16, -18),
        ("1-1751", 10, -14),
        ("1-450", -40, 12),
    ]:
        sub_a = st_df[st_df["cluster_id"] == cid_a]
        if len(sub_a):
            r = sub_a.iloc[0]
            if pd.notna(r["sigma_core_field_pm"]) and pd.notna(r["delta_ag_dust"]):
                ax.annotate(
                    cid_a,
                    (r["sigma_core_field_pm"], r["delta_ag_dust"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="0.35", lw=0.6),
                )
    ax.set_xscale("log")
    ax.set_xlim(0.08, 90)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(r"Exact elliptical 5D contrast $\Sigma_{\rm core,ell}/\Sigma_{\rm field,5D}$ ($G \leq G_{75}$)")
    ax.set_ylabel(r"Parallax-matched extinction offset $\Delta A_G$ (mag)")
    ax.set_title("(c) Parallax-matched dust-window null test")
    ax.grid(alpha=0.22, which="both")

    # (d) 6D Azimuthal velocity V_phi vs R_G
    ax = axes[1, 1]
    has6d = st_df["V_phi_kms"].notna() & st_df["rg_iso_kpc"].notna()
    s6 = st_df[has6d].copy()
    ax.axhline(235.0, color="0.4", ls=":", lw=1.0, label=r"Thin-disc rotation ($\sim 235\,\mathrm{km\,s^{-1}}$)")
    sc = ax.scatter(
        s6["rg_iso_kpc"], s6["V_phi_kms"],
        c=np.clip(np.abs(s6["zg_iso_kpc"]), 0.0, 2.5), cmap="plasma_r",
        s=38, alpha=0.85, edgecolors="k", lw=0.4,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"Galactic height $|Z_G|$ (kpc)")
    for cid_a, dx, dy in [("1-2603", -42, -16), ("1-2051", 10, -10), ("1-2578", -46, -24), ("1-2399", 10, -20)]:
        sa = s6[s6["cluster_id"] == cid_a]
        if len(sa):
            r = sa.iloc[0]
            ax.annotate(
                cid_a,
                (r["rg_iso_kpc"], r["V_phi_kms"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="0.35", lw=0.6),
            )
    ax.set_xlim(0.5, 18.0)
    ax.set_ylim(20, 310)
    ax.set_xlabel(r"Galactocentric radius $R_{G,\mathrm{iso}}$ (kpc)")
    ax.set_ylabel(r"Azimuthal velocity $V_\phi$ ($\mathrm{km\,s^{-1}}$)")
    ax.set_title(f"(d) 6D Galactic kinematics ($N={len(s6)}$ clusters w/ RV)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.8)
    ax.grid(alpha=0.22)

    out_png = FIG_DIR / "dr3_stress_test_diagnostics.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all-407 stress-test diagnostics plot to {out_png}", flush=True)


def main() -> None:
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet")
    df["cluster_id"] = df["cluster_id"].astype(str).str.strip()
    df_idx = df.set_index("cluster_id")

    gstars = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_stars.parquet")
    gstars["source_id"] = gstars["source_id"].astype("int64")
    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    mg = mem.merge(
        gstars[["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "pmra", "pmdec", "pmra_error", "pmdec_error", "radial_velocity", "radial_velocity_error", "ruwe"]],
        on="source_id",
        how="left",
    )

    # Ensure error-deconvolved PM & tangential/radial velocity dispersions exist on master table
    pm_err = mg.groupby("cluster_id").apply(lambda x: float(np.nanmedian(np.hypot(x["pmra_error"], x["pmdec_error"]))), include_groups=False).rename("pm_err_med")
    rv_err = mg.groupby("cluster_id")["radial_velocity_error"].median().rename("rv_err_med")
    df = df.drop(columns=["pm_err_med", "rv_err_med", "pm_disp_int", "vtan_disp_kms", "vrad_disp_int_kms"], errors="ignore")
    df = df.merge(pm_err, on="cluster_id", how="left").merge(rv_err, on="cluster_id", how="left")
    df["pm_disp_int"] = np.sqrt(np.maximum(0.0, df["pm_disp_tot_masyr"] ** 2 - df["pm_err_med"] ** 2)).round(3)
    df["vtan_disp_kms"] = (4.74047 * df["dist_iso_kpc"] * df["pm_disp_int"]).round(2)
    df["vrad_disp_int_kms"] = np.where(
        df["spec_rv_mad"].notna() & df["rv_err_med"].notna(),
        np.sqrt(np.maximum(0.0, df["spec_rv_mad"] ** 2 - df["rv_err_med"] ** 2)).round(2),
        np.nan,
    )
    df.to_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet", index=False)
    df.to_csv(PROC_DIR / "dr3_all1249_master_vetted.csv", index=False)
    df_idx = df.set_index("cluster_id")

    # Target pool = ALL isolated Tier 1 candidates + Track B Frontier targets + auxiliary SingleStar_Overlap appendix clusters
    t1_ids = df[df["discovery_tier"] == "Tier1_New_Discovery"]["cluster_id"].tolist()
    valid_extra_fr = [c for c in FRONTIER_IDS if c in df_idx.index and c not in set(t1_ids)]
    sso_ids = df[df.get("is_single_star_overlap_only", pd.Series(False, index=df.index)).fillna(False).astype(bool)]["cluster_id"].tolist()
    valid_sso = [c for c in sso_ids if c in df_idx.index and c not in set(t1_ids) and c not in set(valid_extra_fr)]
    all_test_ids = list(dict.fromkeys(t1_ids + valid_extra_fr + valid_sso))
    t1_set = set(t1_ids)
    fr_set = set(FRONTIER_IDS)
    sso_set = set(valid_sso)

    print(
        f"Uniform validation pool: {len(all_test_ids)} clusters "
        f"(ALL {len(t1_ids)} isolated Tier 1 + {len(valid_extra_fr)} Tier 2 Frontier + {len(valid_sso)} Single-Star Overlap appendix targets)",
        flush=True,
    )

    mg_sub = mg[mg["cluster_id"].isin(set(all_test_ids))].copy()
    mg_by_cid = {cid: grp.copy() for cid, grp in mg_sub.groupby("cluster_id")}

    def get_ann_radii(r_row) -> tuple[float, float]:
        r50 = float(r_row["r50_arcmin"]) if pd.notna(r_row["r50_arcmin"]) else 10.0
        r90 = float(r_row["r90_arcmin"]) if pd.notna(r_row["r90_arcmin"]) else 20.0
        r_in_am = min(max(r90 * 1.15, r50 * 1.8, 12.0), 85.0)
        width = max(5.0, min(10.0, 350.0 / r_in_am))
        return round(r_in_am, 2), round(r_in_am + width, 2)

    # Step 1: Parallel ARI + ESA TAP annulus fetch (reusing cached clusters)
    ann_meta_map: dict[str, dict] = {}
    ann_samp_map: dict[str, pd.DataFrame] = {}

    def fetch_job(idx_c: int, cid: str) -> tuple[str, dict, pd.DataFrame]:
        r = df_idx.loc[cid]
        r_in_am, r_out_am = get_ann_radii(r)
        ep = TAP_ENDPOINTS[idx_c % len(TAP_ENDPOINTS)]
        meta, samp = fetch_exact_annulus_stats_and_sample(
            cid, float(r["ra_deg"]), float(r["dec_deg"]), r_in_am, r_out_am,
            float(r["g_min"]), float(r["g_max"]), endpoint=ep,
        )
        return cid, meta, samp

    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_job, i, cid) for i, cid in enumerate(all_test_ids)]
        for fut in as_completed(futs):
            cid_d, m_d, s_d = fut.result()
            ann_meta_map[cid_d] = m_d
            ann_samp_map[cid_d] = s_d
            done += 1
            if done % 40 == 0 or done == len(all_test_ids):
                print(f"  Annulus progress: {done}/{len(all_test_ids)}", flush=True)

    # Step 2: Fetch Gaia DR3 scanning-law / astrometric quality for all member stars
    all_member_sids = mg_sub["source_id"].astype("int64").unique().tolist()
    aq_df = fetch_astrom_quality_all(all_member_sids)
    aq_idx = aq_df.set_index("source_id") if not aq_df.empty else pd.DataFrame()

    # Step 2b: Load exact untruncated Gaia DR3 5D annulus contrasts (produced by 29b_exact_untruncated_5d_contrast.py)
    exact5d_p = PROC_DIR / "dr3_all455_exact_5d_contrast.parquet"
    if not exact5d_p.exists():
        raise FileNotFoundError(f"Run src/29b_exact_untruncated_5d_contrast.py first to build {exact5d_p}")
    exact5d_idx = pd.read_parquet(exact5d_p).set_index("cluster_id")
    print(f"Loaded exact untruncated Gaia DR3 5D contrasts for {len(exact5d_idx)} clusters (RUWE<1.2, uncapped annulus, G<=G75).", flush=True)

    # Step 3: Load MIST grid KD-trees for 300x local-field CMD permutation
    grid = pd.read_parquet(PROC_DIR / "mist_gaia_dr3_grid.parquet")
    trees: dict[tuple[str, float, float], cKDTree] = {}
    for (feh, age), grp in grid.groupby(["feh", "log_age"]):
        f_r, a_r = round(float(feh), 2), round(float(age), 2)
        for mode, sub in [("pms", grp if age < 7.5 else grp[grp["phase"] >= 0.0]), ("nopms", grp[grp["phase"] >= 0.0])]:
            if len(sub) >= 15:
                ic, ig = sub["BPRP"].to_numpy(dtype=float), sub["G"].to_numpy(dtype=float)
                trees[(mode, f_r, a_r)] = cKDTree(np.column_stack([ic * SCALE_C, ig]))

    rng = np.random.default_rng(12345)
    test_rows = []
    extra_rows = []

    print(f"Computing all 6 quantitative tests across all {len(all_test_ids)} clusters...", flush=True)
    for cid in all_test_ids:
        r = df_idx.loc[cid]
        c_stars = mg_by_cid[cid]
        meta = ann_meta_map[cid]
        ann = ann_samp_map[cid]

        ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
        r50 = float(r["r50_arcmin"])
        r90 = float(r["r90_arcmin"])
        r_in_am, r_out_am = float(meta["r_in_am"]), float(meta["r_out_am"])

        # Radial separations, mass segregation, and 2D truncated Plummer MLE
        m_seps = angular_sep_arcmin(ra0, dec0, c_stars["ra"].to_numpy(dtype=float), c_stars["dec"].to_numpy(dtype=float))
        g_m = c_stars["phot_g_mean_mag"].to_numpy(dtype=float)
        conc = round(r90 / max(r50, 0.1), 2)

        p_mseg = r_bright_med = r_faint_med = np.nan
        ok_gm = np.isfinite(m_seps) & np.isfinite(g_m)
        if np.sum(ok_gm) >= 12:
            med_g = np.median(g_m[ok_gm])
            rb = m_seps[ok_gm & (g_m <= med_g)]
            rf = m_seps[ok_gm & (g_m > med_g)]
            if len(rb) >= 5 and len(rf) >= 5:
                r_bright_med, r_faint_med = round(float(np.median(rb)), 2), round(float(np.median(rf)), 2)
                p_mseg = round(float(mannwhitneyu(rb, rf, alternative="less").pvalue), 4)

        pk = fit_plummer_king_mle(m_seps)
        d_kpc = float(r["dist_iso_kpc"]) if pd.notna(r["dist_iso_kpc"]) else np.nan
        r_core_pc = round(float(d_kpc * 1000.0 * np.radians(pk["r_core_arcmin"] / 60.0)), 2) if (pd.notna(d_kpc) and pd.notna(pk["r_core_arcmin"])) else np.nan

        # Non-redundant Gaia DR3 astrometric/photometric blending & crowding sanity check
        # (Paper I already enforces RUWE < 1.2 and S_Gaia > 0.99; RUWE is recorded only for reference.)
        sids_c = c_stars["source_id"].astype("int64").tolist()
        aq_sub = aq_idx.loc[aq_idx.index.intersection(sids_c)] if not aq_idx.empty else pd.DataFrame()
        vis_med = float(aq_sub["visibility_periods_used"].median()) if not aq_sub.empty else np.nan
        aen_med = float(aq_sub["astrometric_excess_noise"].median()) if not aq_sub.empty else np.nan
        ipd_med = float(aq_sub["ipd_gof_harmonic_amplitude"].median()) if not aq_sub.empty else np.nan
        bprp_ex = float(aq_sub["phot_bp_rp_excess_factor"].median()) if not aq_sub.empty else np.nan
        ruwe_m = float(aq_sub["ruwe"].median()) if not aq_sub.empty else float(r["ruwe_med"])
        astrom_clean = bool(
            pd.notna(vis_med)
            and vis_med >= 11.0
            and pd.notna(aen_med)
            and aen_med <= 0.5
            and pd.notna(ipd_med)
            and ipd_med <= 0.10
        )

        # Test 1: Exact untruncated Gaia DR3 elliptical 5D contrast (RUWE < 1.2, uncapped annulus, G <= G_75)
        # Computed directly from full Gaia DR3 via 29b_exact_untruncated_5d_contrast.py (zero subsampling floor).
        ell_fp = compute_elliptical_footprint(
            ra0, dec0, c_stars["ra"].to_numpy(dtype=float), c_stars["dec"].to_numpy(dtype=float), r50
        )
        n_ann_stars = int(meta["n_ann_tot"])
        member_sids = set(sids_c)
        field_ann = pd.DataFrame()
        if not ann.empty:
            aseps = angular_sep_arcmin(ra0, dec0, ann["ra"].to_numpy(dtype=float), ann["dec"].to_numpy(dtype=float))
            field_ann = ann[(aseps >= r_in_am) & (aseps <= r_out_am) & (~ann["source_id"].isin(member_sids))]
            if len(field_ann) < 25:
                field_ann = ann[(aseps >= r_in_am * 0.75) & (~ann["source_id"].isin(member_sids))]

        ex5 = exact5d_idx.loc[cid]
        sigma_ratio = round(float(ex5["contrast_mem_g75"]), 2)
        contrast_is_ul = bool(ex5["is_ul_g75"])
        z_lima = round(float(ex5["z_lima_g75"]), 2)
        z_spatial = z_lima
        f_contam = round(float(ex5["f_contam_g75"]), 4)
        k_bg_g75 = int(ex5["k_bg_g75"])
        k_core_g75 = int(ex5["k_core_all_g75"])
        contrast_tot_g75 = round(float(ex5["contrast_tot_g75"]), 2)
        contrast_mem_g50 = round(float(ex5["contrast_mem_g50"]), 2)
        contrast_mem_allg = round(float(ex5["contrast_mem_allg"]), 2)

        # Test 2: 300x local-field CMD permutation
        p_cmd = z_cmd = dc_field_med = np.nan
        if not field_ann.empty:
            mode = "pms" if bool(r["iso_used_pms"]) else "nopms"
            key = (mode, round(float(r["feh_iso"]), 2), round(float(r["log_age"]), 2))
            if len(field_ann) >= 25 and key in trees and pd.notna(r["dm_iso"]) and pd.notna(r["av_iso"]):
                tr = trees[key]
                av_f, dm_f = float(r["av_iso"]), float(r["dm_iso"])
                fc = field_ann["bp_rp"].to_numpy(dtype=float)
                fg = field_ann["phot_g_mean_mag"].to_numpy(dtype=float)
                ok_f = np.isfinite(fc) & np.isfinite(fg)
                fc, fg = fc[ok_f], fg[ok_f]
                if len(fc) >= 25:
                    fdists, _ = tr.query(np.column_stack([(fc - K_BPRP * av_f) * SCALE_C, fg - dm_f - K_G * av_f]), k=1)
                    fdists = fdists / SCALE_C
                    n_draw = min(int(r["n_stars"]), len(fdists))
                    idx_draws = rng.integers(0, len(fdists), size=(300, n_draw))
                    dc_draws = np.median(fdists[idx_draws], axis=1)
                    dc_obs = float(r["cmd_resid_mag"])
                    p_cmd = round(float((1 + np.sum(dc_draws <= dc_obs)) / 301.0), 4)
                    dc_field_med = round(float(np.median(dc_draws)), 3)
                    dc_mad = max(float(1.4826 * np.median(np.abs(dc_draws - dc_field_med))), 0.005)
                    z_cmd = round(float((dc_field_med - dc_obs) / dc_mad), 2)

        # Test 3: Parallax-matched Dust-Window Null Test (member A_G from batched Gaia table or cached meta)
        delta_ag = np.nan
        ag_in_m = meta.get("ag_in_med")
        if ag_in_m is None and not aq_sub.empty and "ag_gspphot" in aq_sub.columns:
            ag_vals = aq_sub["ag_gspphot"].dropna().to_numpy(dtype=float)
            if len(ag_vals) >= 3:
                ag_in_m = float(np.median(ag_vals))
        ag_out_m = None
        if not field_ann.empty:
            plx0 = float(r["parallax_med_mas"]) if pd.notna(r["parallax_med_mas"]) else 0.0
            plx_tol = max(2.5 * (float(r["parallax_mad_mas"]) if pd.notna(r["parallax_mad_mas"]) else 0.25), 0.25)
            dplx_ag = np.abs(field_ann["parallax"].to_numpy(dtype=float) - plx0)
            ag_matched = field_ann.loc[dplx_ag <= plx_tol, "ag_gspphot"].dropna().to_numpy(dtype=float)
            if len(ag_matched) >= 8:
                ag_out_m = float(np.median(ag_matched))
            elif not ann.empty:
                # For nearby clusters (d < 1 kpc) with few foreground stars in the ring subsample,
                # strictly retain parallax matching across all non-member stars in the outer cone
                # rather than falling back to unmatched distant Galactic-plane stars.
                ann_nm = ann[~ann["source_id"].isin(member_sids)]
                dplx_cone = np.abs(ann_nm["parallax"].to_numpy(dtype=float) - plx0)
                ag_cone = ann_nm.loc[dplx_cone <= plx_tol, "ag_gspphot"].dropna().to_numpy(dtype=float)
                if len(ag_cone) >= 5:
                    ag_out_m = float(np.median(ag_cone))
        if ag_in_m is not None and ag_out_m is not None:
            delta_ag = round(float(ag_in_m - ag_out_m), 3)

        # 6D Galactocentric velocities if RV exists
        vr_g, vphi_g, vz_g = galactocentric_6d(
            float(r["glon_deg"]), float(r["glat_deg"]), float(r["dist_iso_kpc"]),
            float(r["pmra_med_masyr"]), float(r["pmdec_med_masyr"]), float(r["spec_rv_med"]),
            ra0, dec0,
        )

        # UNIFORM, OBJECTIVE VERDICT ACROSS ALL 407 TIER 1 + TIER 2 FRONTIER!
        in_t1 = cid in t1_set
        n_rv = int(r["n_spec_rv"]) if pd.notna(r["n_spec_rv"]) else 0
        rv_mad = float(r["spec_rv_mad"]) if pd.notna(r["spec_rv_mad"]) else np.nan
        r50_pc = float(r["r50_pc"]) if pd.notna(r["r50_pc"]) else np.nan
        vtan = float(r["vtan_disp_kms"]) if pd.notna(r["vtan_disp_kms"]) else np.nan
        dc = float(r["cmd_resid_mag"]) if pd.notna(r["cmd_resid_mag"]) else np.nan

        # Threshold A (minimal exact untruncated contrast cut, G <= G_75, RUWE < 1.2):
        passes_spatial = pd.notna(sigma_ratio) and sigma_ratio >= 3.0
        passes_cmd = pd.notna(p_cmd) and p_cmd <= 0.02
        passes_plummer = pd.notna(pk["plummer_ks_p"]) and pk["plummer_ks_p"] > 0.05
        is_dust_hole = pd.notna(delta_ag) and delta_ag < -0.45 and (pd.isna(sigma_ratio) or sigma_ratio < 3.0)

        is_6d_bound = (
            in_t1
            and r["master_class"] == "new_cluster_6d_confirmed"
            and n_rv >= 4
            and pd.notna(rv_mad)
            and rv_mad <= 10.0
            and pd.notna(r50_pc)
            and r50_pc <= 12.5
            and pd.notna(vtan)
            and vtan <= 4.0
            and pd.notna(dc)
            and dc <= 0.090
        )
        is_5d_compact = (
            in_t1
            and pd.notna(r50_pc)
            and r50_pc <= 12.5
            and pd.notna(vtan)
            and vtan <= 4.0
            and pd.notna(dc)
            and dc <= 0.060
        )

        in_sso = cid in sso_set
        if in_sso:
            sso_6d = (n_rv >= 4 and pd.notna(rv_mad) and rv_mad <= 10.0 and pd.notna(r50_pc) and r50_pc <= 12.5 and pd.notna(vtan) and vtan <= 4.0 and pd.notna(dc) and dc <= 0.090)
            sso_5d = (pd.notna(r50_pc) and r50_pc <= 12.5 and pd.notna(vtan) and vtan <= 4.0 and pd.notna(dc) and dc <= 0.060)
            if is_dust_hole:
                verdict = "SSO_DUST_WINDOW"
            elif sso_6d and passes_spatial and passes_cmd and passes_plummer and astrom_clean:
                verdict = "SSO_GOLD6D_LIKE"
            elif sso_5d and passes_spatial and passes_cmd and passes_plummer and astrom_clean:
                verdict = "SSO_GOLD5D_LIKE"
            else:
                verdict = "SSO_OTHER"
        elif is_dust_hole:
            verdict = "FAIL_DUST_WINDOW"
        elif is_6d_bound and passes_spatial and passes_cmd and passes_plummer and astrom_clean:
            verdict = "GOLD_6D_VERIFIED"
        elif is_5d_compact and passes_spatial and passes_cmd and passes_plummer and astrom_clean:
            verdict = "GOLD_5D_VERIFIED"
        elif cid == "1-2603":
            verdict = "FRONTIER_DESI_6D"
        elif cid in set(FRONTIER_HIGHLIGHT_IDS):
            verdict = "FRONTIER_HIGH_VALUE"
        elif in_t1 and (passes_spatial or passes_cmd):
            verdict = "TIER1_BORDERLINE_PROMISING"
        elif in_t1:
            verdict = "TIER1_WEAK_OR_EXTENDED"
        else:
            verdict = "FRONTIER_NEEDS_FOLLOWUP"

        pool = (
            "SingleStar_Overlap" if in_sso
            else ("Tier1_6D" if (in_t1 and r["master_class"] == "new_cluster_6d_confirmed")
                  else ("Tier1_5D" if in_t1 else "Tier2_Frontier"))
        )

        test_rows.append(
            {
                "cluster_id": cid,
                "pool": pool,
                "stress_verdict": verdict,
                "significance_S": round(float(r["significance_S"]), 2),
                "n_stars": int(r["n_stars"]),
                "ra_deg": round(ra0, 4),
                "dec_deg": round(dec0, 4),
                "glon_deg": round(float(r["glon_deg"]), 2),
                "glat_deg": round(float(r["glat_deg"]), 2),
                "r50_arcmin": round(r50, 1),
                "r50_pc": round(r50_pc, 2) if pd.notna(r50_pc) else np.nan,
                "axis_ratio_ba": ell_fp["axis_ratio_ba"],
                "a50_arcmin": ell_fp["a50_arcmin"],
                "b50_arcmin": ell_fp["b50_arcmin"],
                "conc_r90_r50": conc,
                "pm_disp_int_masyr": r["pm_disp_int"],
                "vtan_disp_kms": vtan,
                "age_gyr": r["age_gyr"],
                "log_age": r.get("log_age", np.nan),
                "age_lo_gyr": r.get("age_lo_gyr", np.nan),
                "age_hi_gyr": r.get("age_hi_gyr", np.nan),
                "log_age_span_dex": r.get("log_age_span_dex", np.nan),
                "age_flag": r.get("age_flag", ""),
                "dist_iso_kpc": d_kpc,
                "rg_iso_kpc": r["rg_iso_kpc"],
                "zg_iso_kpc": r["zg_iso_kpc"],
                "av_iso": r["av_iso"],
                "feh_iso": r["feh_iso"],
                "cmd_resid_mag": dc,
                "dc_field_med": dc_field_med,
                "p_cmd_perm": p_cmd,
                "z_cmd_perm": z_cmd,
                "sigma_core_field_pm": sigma_ratio,
                "contrast_is_lower_limit": contrast_is_ul,
                "z_lima_5d": z_lima,
                "z_spatial_pm": z_spatial,
                "f_contam_r50": f_contam,
                "k_5d_bg_g75": k_bg_g75,
                "k_5d_core_g75": k_core_g75,
                "contrast_tot_g75": contrast_tot_g75,
                "contrast_mem_g50": contrast_mem_g50,
                "contrast_mem_allg": contrast_mem_allg,
                "delta_ag_dust": delta_ag,
                "p_mass_seg": p_mseg,
                "r_bright_med": r_bright_med,
                "r_faint_med": r_faint_med,
                "n_spec_rv": n_rv,
                "spec_rv_med": r["spec_rv_med"],
                "spec_rv_mad": rv_mad,
                "vrad_disp_int_kms": r["vrad_disp_int_kms"],
                "n_spec_feh_clean": int(r["n_spec_feh_clean"]),
                "spec_feh_med": r["spec_feh_med"],
                "V_R_kms": vr_g,
                "V_phi_kms": vphi_g,
                "V_Z_kms": vz_g,
                "n_ann_stars": n_ann_stars,
                "simbad_id": r["simbad_id"],
            }
        )
        extra_rows.append(
            {
                "cluster_id": cid,
                "r_plummer_arcmin": pk["r_plummer_arcmin"],
                "r_core_arcmin": pk["r_core_arcmin"],
                "r_core_pc": r_core_pc,
                "king_c_est": pk["king_c_est"],
                "plummer_ks_p": pk["plummer_ks_p"],
                "vis_periods_med": round(vis_med, 1) if pd.notna(vis_med) else np.nan,
                "astrom_excess_noise_mas": round(aen_med, 3) if pd.notna(aen_med) else np.nan,
                "ipd_harmonic_med": round(ipd_med, 4) if pd.notna(ipd_med) else np.nan,
                "bprp_excess_med": round(bprp_ex, 3) if pd.notna(bprp_ex) else np.nan,
                "ruwe_med": round(ruwe_m, 3) if pd.notna(ruwe_m) else np.nan,
                "astrometry_clean": astrom_clean,
            }
        )

    v_ord = {
        "GOLD_6D_VERIFIED": 0,
        "GOLD_5D_VERIFIED": 1,
        "FRONTIER_DESI_6D": 2,
        "FRONTIER_HIGH_VALUE": 3,
        "TIER1_BORDERLINE_PROMISING": 4,
        "TIER1_WEAK_OR_EXTENDED": 5,
        "FRONTIER_NEEDS_FOLLOWUP": 6,
        "FAIL_DUST_WINDOW": 7,
        "SSO_GOLD6D_LIKE": 8,
        "SSO_GOLD5D_LIKE": 9,
        "SSO_OTHER": 10,
        "SSO_DUST_WINDOW": 11,
    }
    st_all = pd.DataFrame(test_rows)
    st_all["_vo"] = st_all["stress_verdict"].map(v_ord)
    st_all = st_all.sort_values(["_vo", "significance_S", "n_spec_rv"], ascending=[True, False, False]).drop(columns=["_vo"]).reset_index(drop=True)

    sso_df = st_all[st_all["pool"] == "SingleStar_Overlap"].copy().reset_index(drop=True)
    st_df = st_all[st_all["pool"] != "SingleStar_Overlap"].copy().reset_index(drop=True)

    ex_df = pd.DataFrame(extra_rows)

    st_df.to_csv(PROC_DIR / "dr3_all407_tier1_stress_tests.csv", index=False)
    st_df.to_csv(PROC_DIR / "dr3_gold_and_frontier_stress_tests.csv", index=False)
    sso_df.to_csv(PROC_DIR / "dr3_single_star_overlap_stress_tests.csv", index=False)
    ex_df.to_csv(PROC_DIR / "dr3_extra_tests_king_astrometry.csv", index=False)

    print("\n=== ALL TIER 1 + TIER 2 FRONTIER UNIFORM VERDICT BREAKDOWN ===")
    print(pd.crosstab(st_df["pool"], st_df["stress_verdict"], margins=True).to_string())
    print("\n=== SINGLE-STAR (n_inter == 1) OVERLAP APPENDIX BREAKDOWN ===")
    print(sso_df["stress_verdict"].value_counts().to_string())
    print("\n=== MASS SEGREGATION (p < 0.05) IN GOLD ===")
    gold_m = st_df[st_df["stress_verdict"].isin(["GOLD_6D_VERIFIED", "GOLD_5D_VERIFIED"])]
    print(f"Total Gold Verified: {len(gold_m)} (Gold-6D: {(gold_m['stress_verdict']=='GOLD_6D_VERIFIED').sum()}, Gold-5D: {(gold_m['stress_verdict']=='GOLD_5D_VERIFIED').sum()})")
    print(f"Gold w/ mass segregation (p_mseg < 0.05): {int((gold_m['p_mass_seg'] < 0.05).sum())}")
    print(f"Dust windows rejected across all {len(st_df)}: {st_df[st_df['stress_verdict']=='FAIL_DUST_WINDOW']['cluster_id'].tolist()}")

    make_all407_diagnostic_plot(st_df)


if __name__ == "__main__":
    main()
