#!/usr/bin/env python3
"""Exact Untruncated Gaia DR3 5D Phase-Space Annulus Contrast Query (v2, All 455 Clusters).

Eliminates ALL three limitations of the earlier subsampled background estimate:
  1. Exact untruncated Gaia DR3 ADQL query (no random_index subsampling, zero N_bg >= 0.5 floor).
  2. Strict RUWE < 1.2 cut matching Paper I's exact clustered input sample.
  3. Uncapped control-annulus geometry:
       r_in  = max(1.15 * r90, 1.8 * r50, 12')
       r_out = sqrt(r_in^2 + max(4.5 * a50 * b50, (r_in + 10')^2 - r_in^2))
     guaranteeing r_in > r90 and effective background area A_bg >= 3.0 * A_core,ell
     even for nearby clusters (d < 0.5 kpc) and elongated systems using transverse sectors.
  4. Multi-window luminosity evaluation from the single exact query:
       - G75  (primary): G in [G_min - 0.5, G_75] (immune to single faint G~20 tail members)
       - G50  (bright):  G in [G_min - 0.5, G_50]
       - AllG (full):    G in [G_min - 0.5, min(G_max + 0.3, 20.5)]
     reporting exact surface-density contrast (member-based and total-core apples-to-apples),
     Gehrels (1986) 1-sigma (84.13%, lambda_UL = 1.841) Poisson lower limits where k_bg = 0,
     exact core contamination fraction, and exact Li & Ma (1983) on/off Poisson significance.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
EXACT_DIR = PROC_DIR / "_annulus_exact_5d_v2"

IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
ESA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
ESA_ASYNC = "https://gea.esac.esa.int/tap-server/tap/async"
HDRS = {"User-Agent": "AstroLink-on-DR4/2.0 (Exact Untruncated 5D Contrast v2)"}

MAXREC_LIMIT = 200000
SAFE_CAP = 150000
GEHRELS_1SIGMA_ZERO = 1.841021645  # -ln(1 - 0.84134475)

FRONTIER_TIER2_IDS: list[str] = [
    "1-2603", "1-4069", "1-4375", "1-2070", "1-2399", "1-2308",
    "1-3722", "1-2344", "1-3066", "1-705", "1-2950",
]
FRONTIER_HIGHLIGHT_IDS: list[str] = [
    "1-2603", "1-2578", "1-4069", "1-4375", "1-2070", "1-2051",
    "1-3662", "1-2399", "1-2308", "1-3722", "1-2344", "1-1932", "1-1481",
]
FRONTIER_IDS: list[str] = list(dict.fromkeys(FRONTIER_TIER2_IDS + FRONTIER_HIGHLIGHT_IDS + ["1-450"]))


def angular_sep_arcmin(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.radians(ra1), np.radians(dec1)
    r2, d2 = np.radians(ra2), np.radians(dec2)
    a = np.sin((d2 - d1) / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2.0) ** 2
    return np.degrees(2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))) * 60.0


def compute_elliptical_footprint(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray, r50_fallback: float) -> dict:
    """Eigen-aligned 2D elliptical 50%-enclosed footprint (with eigenvector basis for exact point-in-ellipse tests)."""
    dra = ((ra - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 60.0
    ddec = (dec - dec0) * 60.0
    ok = np.isfinite(dra) & np.isfinite(ddec)
    dra_ok, ddec_ok = dra[ok], ddec[ok]
    if len(dra_ok) < 6:
        r_eff = max(r50_fallback, 0.5)
        return {
            "axis_ratio_ba": 1.0,
            "pa_major_rad": 0.0,
            "a50_arcmin": r_eff,
            "b50_arcmin": r_eff,
            "area_core_ell": float(np.pi * r_eff**2),
            "evecs": np.eye(2),
            "sig_b": r_eff,
            "sig_a": r_eff,
            "q50": 1.0,
        }
    rr = np.hypot(dra_ok, ddec_ok)
    keep = rr <= np.percentile(rr, 90)
    if int(keep.sum()) < 5:
        keep = np.ones(len(rr), dtype=bool)
    cov = np.cov(dra_ok[keep], ddec_ok[keep])
    evals, evecs = np.linalg.eigh(cov)
    sig_b = float(np.sqrt(max(evals[0], 1e-6)))
    sig_a = float(np.sqrt(max(evals[1], 1e-6)))
    ba = float(np.clip(sig_b / max(sig_a, 1e-6), 0.15, 1.0))
    v_maj = evecs[:, 1]
    pa_maj = float(np.arctan2(v_maj[1], v_maj[0]))
    proj = np.column_stack([dra_ok, ddec_ok]) @ evecs
    q = np.hypot(proj[:, 0] / max(sig_b, 1e-4), proj[:, 1] / max(sig_a, 1e-4))
    q50 = float(np.median(q))
    a50 = max(q50 * sig_a, 0.5)
    b50 = max(q50 * sig_b, 0.35)
    area_ell = float(np.pi * a50 * b50)
    return {
        "axis_ratio_ba": round(ba, 3),
        "pa_major_rad": pa_maj,
        "a50_arcmin": round(a50, 2),
        "b50_arcmin": round(b50, 2),
        "area_core_ell": area_ell,
        "evecs": evecs,
        "sig_b": sig_b,
        "sig_a": sig_a,
        "q50": q50,
    }


def in_elliptical_core(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray, ell_fp: dict) -> np.ndarray:
    """Boolean mask of points inside the 50%-enclosed eigen-ellipse."""
    dra = ((ra - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 60.0
    ddec = (dec - dec0) * 60.0
    proj = np.column_stack([dra, ddec]) @ ell_fp["evecs"]
    q = np.hypot(proj[:, 0] / max(ell_fp["sig_b"], 1e-4), proj[:, 1] / max(ell_fp["sig_a"], 1e-4))
    return np.isfinite(q) & (q <= ell_fp["q50"])


def li_ma_significance(n_on: float, n_off: float, alpha: float) -> float:
    """Signed Li & Ma (1983, ApJ 272, 317, Eq. 17) on/off Poisson likelihood-ratio significance."""
    if alpha <= 0 or (n_on == 0 and n_off == 0):
        return 0.0
    tot = n_on + n_off
    term1 = n_on * np.log(((1.0 + alpha) / alpha) * (n_on / tot)) if n_on > 0 else 0.0
    term2 = n_off * np.log((1.0 + alpha) * (n_off / tot)) if n_off > 0 else 0.0
    val = 2.0 * max(0.0, term1 + term2)
    s = float(np.sqrt(val))
    return round(s if n_on >= alpha * n_off else -s, 2)


def tap_query_csv(q_template: str, timeout: int = 180, retries: int = 4, use_async_first: bool = False, prefer_esa: bool = False) -> tuple[pd.DataFrame, str]:
    """Execute ADQL query on IRSA TAP (primary) with ESA TAP fallback + ESA async."""
    eps = [
        (ESA_TAP, "ESA", "gaiadr3.gaia_source"),
        (IRSA_TAP, "IRSA", "gaia_dr3_source"),
        (ESA_TAP, "ESA", "gaiadr3.gaia_source"),
    ] if prefer_esa else [
        (IRSA_TAP, "IRSA", "gaia_dr3_source"),
        (IRSA_TAP, "IRSA", "gaia_dr3_source"),
        (ESA_TAP, "ESA", "gaiadr3.gaia_source"),
        (IRSA_TAP, "IRSA", "gaia_dr3_source"),
    ]
    last_err = ""
    if not use_async_first:
        for att in range(retries):
            url, name, tbl = eps[att % len(eps)]
            q_use = q_template.replace("__TBL__", tbl)
            payload = urllib.parse.urlencode({
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": str(MAXREC_LIMIT),
                "QUERY": q_use,
            }).encode("utf-8")
            try:
                req = urllib.request.Request(url, data=payload, headers=HDRS)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    raw = r.read().decode("utf-8", errors="replace")
                if not raw.strip() or raw.lstrip().startswith("<"):
                    last_err = f"{name} returned XML/empty: {raw[:200]}"
                    time.sleep(2.0 * (att + 1))
                    continue
                return pd.read_csv(io.StringIO(raw)), name
            except Exception as e:
                last_err = f"{name} {type(e).__name__}: {e}"
                time.sleep(2.5 * (att + 1))

    # Final fallback: ESA Gaia TAP async job (no sync HTTP timeout for wide bulge cones)
    try:
        q_esa = q_template.replace("__TBL__", "gaiadr3.gaia_source")
        payload = urllib.parse.urlencode({
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "PHASE": "RUN",
            "MAXREC": str(MAXREC_LIMIT),
            "QUERY": q_esa,
        }).encode("utf-8")
        req = urllib.request.Request(ESA_ASYNC, data=payload, headers=HDRS)
        with urllib.request.urlopen(req, timeout=60) as r:
            job_url = r.geturl().rstrip("/")
        # Poll phase until COMPLETED
        for _ in range(90):
            time.sleep(4.0)
            with urllib.request.urlopen(urllib.request.Request(f"{job_url}/phase", headers=HDRS), timeout=30) as rp:
                phase = rp.read().decode("utf-8", errors="replace").strip().upper()
            if phase == "COMPLETED":
                with urllib.request.urlopen(urllib.request.Request(f"{job_url}/results/result", headers=HDRS), timeout=120) as rr:
                    raw = rr.read().decode("utf-8", errors="replace")
                return pd.read_csv(io.StringIO(raw)), "ESA_ASYNC"
            if phase in {"ERROR", "ABORTED"}:
                raise RuntimeError(f"ESA_ASYNC phase={phase}")
        raise TimeoutError("ESA_ASYNC exceeded poll window")
    except Exception as e:
        raise RuntimeError(f"TAP query failed after {retries} retries + ESA_ASYNC ({e}): {last_err}")


def eval_window(
    label: str,
    g_cut: float,
    mem_g: np.ndarray,
    mem_in_core: np.ndarray,
    box_df: pd.DataFrame,
    box_in_core: np.ndarray,
    box_in_ann_bg: np.ndarray,
    area_core_ell: float,
    area_bg: float,
) -> dict:
    """Compute exact untruncated metrics for a given upper magnitude threshold g_cut."""
    n_mem_w = int(np.sum(np.isfinite(mem_g) & (mem_g <= g_cut)))
    n_core_mem = int(np.sum(mem_in_core & np.isfinite(mem_g) & (mem_g <= g_cut)))
    # Expected 50% core count (0.5 * n_mem_w) vs exact count inside 50%-ellipse (n_core_mem)
    if box_df.empty:
        k_core_all = n_core_mem
        k_bg = 0
    else:
        g_ok = box_df["phot_g_mean_mag"].to_numpy(dtype=float) <= g_cut
        k_core_all = int(np.sum(box_in_core & g_ok))
        k_bg = int(np.sum(box_in_ann_bg & g_ok))

    alpha = area_core_ell / area_bg
    exp_bg_exact = float(alpha * k_bg)
    is_ul = bool(k_bg == 0)
    exp_bg_ul84 = float(alpha * GEHRELS_1SIGMA_ZERO) if is_ul else exp_bg_exact

    # Member-based surface-density contrast: (n_core_mem / A_core) / (k_bg / A_bg) = n_core_mem / exp_bg
    contrast_mem = round(float(n_core_mem / exp_bg_ul84), 2) if exp_bg_ul84 > 0 else np.nan
    # Apples-to-apples total core density / background density: (k_core_all / A_core) / (k_bg / A_bg)
    contrast_tot = round(float(k_core_all / exp_bg_ul84), 2) if exp_bg_ul84 > 0 else np.nan
    # True contamination fraction in core aperture: exp_bg / max(k_core_all, n_core_mem, 1)
    denom_core = float(max(k_core_all, n_core_mem, 1))
    f_contam_tot = round(float(min(1.0, exp_bg_exact / denom_core)), 4)
    f_contam_mem = round(float(min(1.0, exp_bg_exact / max(float(n_core_mem), 1.0))), 4)
    z_lima = li_ma_significance(float(k_core_all), float(k_bg), alpha)

    return {
        f"g_cut_{label}": round(float(g_cut), 3),
        f"n_mem_{label}": n_mem_w,
        f"n_core_mem_{label}": n_core_mem,
        f"k_core_all_{label}": k_core_all,
        f"k_bg_{label}": k_bg,
        f"exp_bg_{label}": round(exp_bg_exact, 4),
        f"is_ul_{label}": is_ul,
        f"contrast_mem_{label}": contrast_mem,
        f"contrast_tot_{label}": contrast_tot,
        f"f_contam_{label}": f_contam_tot,
        f"f_contam_mem_{label}": f_contam_mem,
        f"z_lima_{label}": z_lima,
    }


def process_cluster(cid: str, r: pd.Series, c_stars: pd.DataFrame) -> dict:
    safe = cid.replace("/", "_")
    cache_p = EXACT_DIR / f"exact5d_v2_{safe}.json"
    if cache_p.exists():
        try:
            d = json.loads(cache_p.read_text())
            if d.get("schema_version") == 2 and "contrast_mem_g75" in d:
                return d
        except Exception:
            pass

    ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
    r50 = float(r["r50_arcmin"]) if pd.notna(r["r50_arcmin"]) else 10.0
    r90 = float(r["r90_arcmin"]) if pd.notna(r["r90_arcmin"]) else 20.0

    c_ra = c_stars["ra"].to_numpy(dtype=float)
    c_dec = c_stars["dec"].to_numpy(dtype=float)
    c_g = c_stars["phot_g_mean_mag"].to_numpy(dtype=float)
    member_sids = set(c_stars["source_id"].astype("int64").tolist())

    ell_fp = compute_elliptical_footprint(ra0, dec0, c_ra, c_dec, r50)
    use_trans = bool(ell_fp["axis_ratio_ba"] < 0.6)
    area_core_ell = float(ell_fp["area_core_ell"])

    # Uncapped annulus geometry: strictly outside r90 and guaranteed A_bg >= 3.0 * A_core,ell
    r_in_am = round(float(max(1.15 * r90, 1.8 * r50, 12.0)), 2)
    dr2_min = (r_in_am + 10.0) ** 2 - r_in_am**2
    dr2_area = 4.5 * ell_fp["a50_arcmin"] * ell_fp["b50_arcmin"]
    r_out_am = round(float(np.sqrt(r_in_am**2 + max(dr2_min, dr2_area))), 2)
    rout_d = r_out_am / 60.0

    area_ann_full = float(np.pi * max(r_out_am**2 - r_in_am**2, 1.0))
    area_bg = float(area_ann_full * (2.0 / 3.0)) if use_trans else area_ann_full

    g_valid = c_g[np.isfinite(c_g)]
    g_lo = max(float(np.min(g_valid)) - 0.5, 3.0) if len(g_valid) else max(float(r["g_min"]) - 0.5, 3.0)
    g_hi = min(float(np.max(g_valid)) + 0.3, 20.5) if len(g_valid) else min(float(r["g_max"]) + 0.3, 20.5)
    g50 = float(np.median(g_valid)) if len(g_valid) else float(r["g_med"])
    g75 = float(np.quantile(g_valid, 0.75)) if len(g_valid) else min(g50 + 1.0, g_hi)

    pmra0, pmdec0 = float(r["pmra_med_masyr"]), float(r["pmdec_med_masyr"])
    plx0 = float(r["parallax_med_mas"]) if pd.notna(r["parallax_med_mas"]) else 0.0
    pm_r = max(2.0 * float(r["pm_disp_tot_masyr"]), 0.15)
    plx_r = max(2.0 * float(r["parallax_mad_mas"]) if pd.notna(r["parallax_mad_mas"]) else 0.20, 0.15)

    if rout_d > 3.5 and (ra0 - rout_d / max(np.cos(np.radians(dec0)), 0.1)) > 0.0 and (ra0 + rout_d / max(np.cos(np.radians(dec0)), 0.1)) < 360.0:
        # Wide nearby cone (e.g. bulge foreground): use parallax-indexed RA/Dec bounding box on ESA TAP
        dra_box = rout_d / max(float(np.cos(np.radians(dec0))), 0.1)
        q_rows = (
            "SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag FROM __TBL__ "
            f"WHERE parallax BETWEEN {plx0 - plx_r:.6f} AND {plx0 + plx_r:.6f} "
            f"AND ra BETWEEN {ra0 - dra_box:.5f} AND {ra0 + dra_box:.5f} "
            f"AND dec BETWEEN {dec0 - rout_d:.5f} AND {dec0 + rout_d:.5f} "
            f"AND phot_g_mean_mag BETWEEN {g_lo:.3f} AND {g_hi:.3f} "
            "AND ruwe < 1.2 AND bp_rp IS NOT NULL AND pmra IS NOT NULL AND pmdec IS NOT NULL "
            f"AND pmra BETWEEN {pmra0 - pm_r:.6f} AND {pmra0 + pm_r:.6f} "
            f"AND pmdec BETWEEN {pmdec0 - pm_r:.6f} AND {pmdec0 + pm_r:.6f}"
        )
        df_box, ep_used = tap_query_csv(q_rows, timeout=180, retries=3, use_async_first=False, prefer_esa=True)
    else:
        q_rows = (
            "SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag FROM __TBL__ "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.6f}, {dec0:.6f}, {rout_d:.5f})) = 1 "
            f"AND phot_g_mean_mag BETWEEN {g_lo:.3f} AND {g_hi:.3f} "
            "AND ruwe < 1.2 AND bp_rp IS NOT NULL AND pmra IS NOT NULL AND pmdec IS NOT NULL AND parallax IS NOT NULL "
            f"AND pmra BETWEEN {pmra0 - pm_r:.6f} AND {pmra0 + pm_r:.6f} "
            f"AND pmdec BETWEEN {pmdec0 - pm_r:.6f} AND {pmdec0 + pm_r:.6f} "
            f"AND parallax BETWEEN {plx0 - plx_r:.6f} AND {plx0 + plx_r:.6f}"
        )
        df_box, ep_used = tap_query_csv(q_rows, timeout=180, retries=4, use_async_first=False)
    n_box_raw = int(len(df_box))
    trunc_guard = bool(n_box_raw >= SAFE_CAP)

    mem_in_core = in_elliptical_core(ra0, dec0, c_ra, c_dec, ell_fp)

    if n_box_raw > 0:
        df_box["source_id"] = df_box["source_id"].astype("int64")
        dpm = np.hypot(df_box["pmra"].to_numpy(dtype=float) - pmra0, df_box["pmdec"].to_numpy(dtype=float) - pmdec0)
        dplx = np.abs(df_box["parallax"].to_numpy(dtype=float) - plx0)
        df_box = df_box.loc[(dpm <= pm_r) & (dplx <= plx_r)].copy()

    if len(df_box) > 0:
        b_ra = df_box["ra"].to_numpy(dtype=float)
        b_dec = df_box["dec"].to_numpy(dtype=float)
        seps = angular_sep_arcmin(ra0, dec0, b_ra, b_dec)
        non_mem = ~df_box["source_id"].isin(member_sids).to_numpy()
        box_in_core = in_elliptical_core(ra0, dec0, b_ra, b_dec, ell_fp)
        in_ann = (seps >= r_in_am) & (seps <= r_out_am) & non_mem
        if use_trans:
            f_dra = ((b_ra - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 60.0
            f_ddec = (b_dec - dec0) * 60.0
            f_ang = np.arctan2(f_ddec, f_dra)
            dtheta = np.abs(np.arctan2(np.sin(f_ang - ell_fp["pa_major_rad"]), np.cos(f_ang - ell_fp["pa_major_rad"])))
            off_axis = np.minimum(dtheta, np.pi - dtheta) > np.radians(30.0)
            box_in_ann_bg = in_ann & off_axis
        else:
            box_in_ann_bg = in_ann
    else:
        box_in_core = np.zeros(0, dtype=bool)
        box_in_ann_bg = np.zeros(0, dtype=bool)

    rec: dict = {
        "schema_version": 2,
        "cluster_id": cid,
        "n_stars": int(r["n_stars"]),
        "ra0": round(ra0, 6),
        "dec0": round(dec0, 6),
        "r50_arcmin": round(r50, 2),
        "r90_arcmin": round(r90, 2),
        "r_in_am": r_in_am,
        "r_out_am": r_out_am,
        "g_lo": round(g_lo, 3),
        "g_hi": round(g_hi, 3),
        "pm_r_masyr": round(pm_r, 4),
        "plx_r_mas": round(plx_r, 4),
        "axis_ratio_ba": ell_fp["axis_ratio_ba"],
        "a50_arcmin": ell_fp["a50_arcmin"],
        "b50_arcmin": ell_fp["b50_arcmin"],
        "area_core_ell_arcmin2": round(area_core_ell, 3),
        "area_bg_arcmin2": round(area_bg, 3),
        "area_ratio_bg_core": round(area_bg / max(area_core_ell, 1e-6), 2),
        "used_transverse": use_trans,
        "n_box_outer_raw": n_box_raw,
        "endpoint_used": ep_used,
        "truncated_guard_triggered": trunc_guard,
    }
    rec.update(eval_window("g75", g75, c_g, mem_in_core, df_box, box_in_core, box_in_ann_bg, area_core_ell, area_bg))
    rec.update(eval_window("g50", g50, c_g, mem_in_core, df_box, box_in_core, box_in_ann_bg, area_core_ell, area_bg))
    rec.update(eval_window("allg", g_hi, c_g, mem_in_core, df_box, box_in_core, box_in_ann_bg, area_core_ell, area_bg))

    cache_p.write_text(json.dumps(rec, indent=2))
    return rec


def main() -> None:
    EXACT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROC_DIR / "dr3_all1249_master_vetted.parquet")
    df["cluster_id"] = df["cluster_id"].astype(str).str.strip()
    df_idx = df.set_index("cluster_id")

    gstars = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_stars.parquet")
    gstars["source_id"] = gstars["source_id"].astype("int64")
    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    mg = mem.merge(
        gstars[["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag"]],
        on="source_id",
        how="left",
    )

    t1_ids = df[df["discovery_tier"] == "Tier1_New_Discovery"]["cluster_id"].tolist()
    valid_extra_fr = [c for c in FRONTIER_IDS if c in df_idx.index and c not in set(t1_ids)]
    sso_ids = df[df.get("is_single_star_overlap_only", pd.Series(False, index=df.index)).fillna(False).astype(bool)]["cluster_id"].tolist()
    valid_sso = [c for c in sso_ids if c in df_idx.index and c not in set(t1_ids) and c not in set(valid_extra_fr)]
    all_ids = list(dict.fromkeys(t1_ids + valid_extra_fr + valid_sso))

    mg_sub = mg[mg["cluster_id"].isin(set(all_ids))].copy()
    mg_by_cid = {cid: grp.copy() for cid, grp in mg_sub.groupby("cluster_id")}

    already = sum(1 for cid in all_ids if (EXACT_DIR / f"exact5d_v2_{cid.replace('/', '_')}.json").exists())
    print(f"Exact untruncated Gaia DR3 5D v2 (RUWE<1.2, uncapped annulus, G75/G50/AllG) across {len(all_ids)} clusters ({already} cached, {len(all_ids) - already} to fetch)...", flush=True)

    t0 = time.time()
    results: list[dict] = []
    failed: list[tuple[str, str]] = []
    done = 0

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(process_cluster, cid, df_idx.loc[cid], mg_by_cid[cid]): cid for cid in all_ids}
        for fut in as_completed(futs):
            cid = futs[fut]
            done += 1
            try:
                results.append(fut.result())
            except Exception as e:
                failed.append((cid, str(e)))
                print(f"  [FAIL] {cid}: {e}", flush=True)
            if done % 25 == 0 or done == len(all_ids):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                eta = (len(all_ids) - done) / max(rate, 1e-3)
                print(f"  Progress: {done}/{len(all_ids)} ({len(failed)} failed) | {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining", flush=True)

    if failed:
        print(f"\nWARNING: {len(failed)} clusters failed:", failed[:10], flush=True)

    out_df = pd.DataFrame(results)
    order_map = {cid: i for i, cid in enumerate(all_ids)}
    out_df["_ord"] = out_df["cluster_id"].map(order_map)
    out_df = out_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    out_df.to_csv(PROC_DIR / "dr3_all455_exact_5d_contrast.csv", index=False)
    out_df.to_parquet(PROC_DIR / "dr3_all455_exact_5d_contrast.parquet", index=False)
    print(f"\nSaved {len(out_df)} v2 exact untruncated 5D rows to data/processed/dr3_all455_exact_5d_contrast.csv", flush=True)
    print(f"k_bg_g75 == 0: {int((out_df['k_bg_g75'] == 0).sum())}/{len(out_df)} | k_bg_allg == 0: {int((out_df['k_bg_allg'] == 0).sum())}/{len(out_df)} | trunc_guard: {int(out_df['truncated_guard_triggered'].sum())}", flush=True)


if __name__ == "__main__":
    main()
