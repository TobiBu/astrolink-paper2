#!/usr/bin/env python3
"""Clean, artifact-free MIST v1.2 isochrone age & uncertainty refit across all 1,179 Milky Way clusters.

Fixes three fitting artefacts identified during referee auditing of src/19:
1. Caps MIST grid cosmologically at log_age <= 10.10 (12.59 Gyr < 13.8 Gyr Planck age of the Universe),
   eliminating the unphysical 14.125 Gyr (log_age = 10.15) pile-up.
2. Uses continuous phase >= 0 (ZAMS + evolved) MIST v1.2 tracks across all ages, eliminating the
   discontinuous PMS cutoff at log_age = 7.45 (0.028 Gyr) that trapped binary-rich disc clusters and
   gave inner-halo cluster 1-407 an unphysical 6 Myr age.
3. Removes the artificial log_age >= 8.50 floor for |b| > 12 deg.
4. Profiles the CMD loss over log_age (re-optimising dm & A_V at each age) to derive explicit plausible
   age intervals [age_lo_gyr, age_hi_gyr] (log_age_span_dex) and an honest age_flag:
     - 'constrained'      : well-constrained turnoff/RGB age (span < 1.0 dex, interior minimum)
     - 'old_grid_bound'   : genuinely old turnoff/RGB hitting the 12.6 Gyr cosmological grid edge (span < 1.0 dex)
     - 'ms_unconstrained' : lower-main-sequence-only CMD with flat age valley (span >= 1.0 dex)

By default runs in --dry-run mode to inspect diffs; pass --apply to update processed tables in place.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

K_G = 0.789
K_BPRP = 0.413
SCALE_C = 3.5
R_SUN = 8.178
Z_SUN = 0.0208
MAX_LOG_AGE = 10.10  # 12.59 Gyr (cleanly below 13.8 Gyr age of the Universe)


def eval_grid_batched(
    obs_c: np.ndarray,
    obs_g: np.ndarray,
    bright_mask: np.ndarray,
    has_bright: bool,
    tree: cKDTree,
    dm_vals: np.ndarray,
    av_vals: np.ndarray,
    dm_prior: float | None,
    dm_sig: float,
    av_prior: float | None,
    av_sig: float,
) -> tuple[float, float, float]:
    """Vectorised batch evaluation of all (dm, av) pairs in a single C-level cKDTree.query call."""
    DM, AV = np.meshgrid(dm_vals, av_vals, indexing="ij")
    dm_f = DM.ravel()
    av_f = AV.ravel()
    M = len(dm_f)
    N = len(obs_c)
    qc = (obs_c[None, :] - K_BPRP * av_f[:, None]) * SCALE_C
    qg = obs_g[None, :] - dm_f[:, None] - K_G * av_f[:, None]
    pts = np.empty((M * N, 2), dtype=np.float64)
    pts[:, 0] = qc.ravel()
    pts[:, 1] = qg.ravel()
    dists, _ = tree.query(pts, k=1)
    dists = dists.reshape(M, N)
    n_keep = max(4, int(np.ceil(0.90 * N)))
    d_trim = np.sort(dists, axis=1)[:, :n_keep]
    ad = np.abs(d_trim)
    loss = np.mean(np.where(ad <= 0.25, 0.5 * ad**2, 0.25 * (ad - 0.125)), axis=1)
    if has_bright:
        bd = np.sort(dists[:, bright_mask], axis=1)
        nb = max(2, int(np.ceil(0.85 * bd.shape[1])))
        abd = np.abs(bd[:, :nb])
        loss = loss + 0.35 * np.mean(np.where(abd <= 0.25, 0.5 * abd**2, 0.25 * (abd - 0.125)), axis=1)
    if dm_prior is not None and np.isfinite(dm_prior):
        loss = loss + 0.08 * ((dm_f - dm_prior) / max(dm_sig, 0.25)) ** 2
    if av_prior is not None and np.isfinite(av_prior):
        loss = loss + 0.04 * ((av_f - av_prior) / max(av_sig, 0.45)) ** 2
    i_best = int(np.argmin(loss))
    return float(loss[i_best]), float(dm_f[i_best]), float(av_f[i_best])


def eval_profile_dc_batched(
    obs_c: np.ndarray, obs_g: np.ndarray, tree: cKDTree, dm_opt: float, av_opt: float
) -> float:
    """Fast 3x3 local-shift minimum trimmed median colour residual for age profiling."""
    dm_vals = np.array([dm_opt - 0.15, dm_opt, dm_opt + 0.15])
    av_vals = np.maximum(0.0, np.array([av_opt - 0.08, av_opt, av_opt + 0.08]))
    DM, AV = np.meshgrid(dm_vals, av_vals, indexing="ij")
    dm_f, av_f = DM.ravel(), AV.ravel()
    M, N = len(dm_f), len(obs_c)
    qc = (obs_c[None, :] - K_BPRP * av_f[:, None]) * SCALE_C
    qg = obs_g[None, :] - dm_f[:, None] - K_G * av_f[:, None]
    pts = np.empty((M * N, 2), dtype=np.float64)
    pts[:, 0] = qc.ravel()
    pts[:, 1] = qg.ravel()
    dists, _ = tree.query(pts, k=1)
    dists = dists.reshape(M, N)
    n_keep = max(4, int(np.ceil(0.90 * N)))
    d_trim = np.sort(dists, axis=1)[:, :n_keep]
    return float(np.min(np.median(d_trim, axis=1)) / SCALE_C)


def huber_loss(d: np.ndarray, delta: float = 0.25) -> float:
    ad = np.abs(d)
    return float(np.mean(np.where(ad <= delta, 0.5 * ad**2, delta * (ad - 0.5 * delta))))


def eval_loss(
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Write refit ages/intervals into processed master & stress-test tables.")
    args = parser.parse_args()

    master = pd.read_parquet(PROC / "dr3_all1249_master_vetted.parquet")
    master["cluster_id"] = master["cluster_id"].astype(str).str.strip()
    st_all = pd.read_csv(PROC / "dr3_all407_tier1_stress_tests.csv")
    st_all["cluster_id"] = st_all["cluster_id"].astype(str).str.strip()

    grid = pd.read_parquet(PROC / "mist_gaia_dr3_grid.parquet")
    # Continuous phase >= 0 tracks ONLY, capped at MAX_LOG_AGE = 10.10 (12.59 Gyr)
    trees: dict[tuple[float, float], cKDTree] = {}
    for (feh, age), grp in grid[grid["phase"] >= 0.0].groupby(["feh", "log_age"]):
        a_r = round(float(age), 2)
        f_r = round(float(feh), 2)
        if a_r <= MAX_LOG_AGE + 1e-6 and len(grp) >= 15:
            ic = grp["BPRP"].to_numpy(dtype=float)
            ig = grp["G"].to_numpy(dtype=float)
            trees[(f_r, a_r)] = cKDTree(np.column_stack([ic * SCALE_C, ig]))

    avail_feh = sorted({k[0] for k in trees})
    all_ages = sorted({k[1] for k in trees})
    # Profile grid every 0.10 dex (36 ages from 6.60 to 10.10) + fine 0.05 dex around minimum
    prof_ages = [a for a in all_ages if round(a * 100) % 10 == 0]
    print(f"Loaded {len(trees)} continuous phase>=0 MIST trees (log_age in [{all_ages[0]}, {all_ages[-1]}], {len(avail_feh)} [Fe/H]).", flush=True)

    mem = pd.read_parquet(PROC / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype("int64")
    gstars = pd.read_parquet(PROC / "dr3_all1249_gaia_stars.parquet")[["source_id", "phot_g_mean_mag", "bp_rp"]]
    gstars["source_id"] = gstars["source_id"].astype("int64")
    mem_cmd = mem.merge(gstars, on="source_id", how="left").dropna(subset=["phot_g_mean_mag", "bp_rp"])
    cmd_by_cid = {
        cid: (grp["bp_rp"].to_numpy(dtype=float), grp["phot_g_mean_mag"].to_numpy(dtype=float))
        for cid, grp in mem_cmd.groupby("cluster_id")
    }

    def refit_one(r: dict) -> dict:
        cid = r["cluster_id"]
        if pd.isna(r.get("age_gyr")) or cid not in cmd_by_cid:
            return {
                "cluster_id": cid, "feh_new": np.nan, "log_age_new": np.nan, "age_gyr_new": np.nan,
                "age_lo_gyr": np.nan, "age_hi_gyr": np.nan, "log_age_span_dex": np.nan,
                "age_flag": "", "dm_new": np.nan, "dist_new": np.nan, "av_new": np.nan,
                "dc_new": np.nan, "rg_new": np.nan, "zg_new": np.nan,
            }

        obs_c, obs_g = cmd_by_cid[cid]
        if len(obs_c) > 600:
            order = np.argsort(obs_g)
            rng = np.random.default_rng(42)
            keep_idx = np.concatenate([order[:120], rng.choice(order[120:], size=480, replace=False)])
            obs_c, obs_g = obs_c[keep_idx], obs_g[keep_idx]

        bright_mask = obs_g < (np.median(obs_g) - 1.5)
        has_bright = bool(np.sum(bright_mask) >= 3)

        # Metallicity anchor (spectroscopic if >=2 clean stars, else SHBoost median, else -0.25)
        mh_anchor = -0.25
        if pd.notna(r.get("spec_feh_med")) and int(r.get("n_spec_feh_clean", 0)) >= 2:
            mh_anchor = float(r["spec_feh_med"])
        elif pd.notna(r.get("met_med")):
            mh_anchor = float(r["met_med"])

        if cid == "1-2562-2":
            feh_cands = [-2.00, -1.75, -1.50]
        elif mh_anchor <= -0.65:
            feh_cands = sorted(avail_feh, key=lambda x: abs(x - mh_anchor))[:4]
        else:
            feh_cands = sorted(avail_feh, key=lambda x: abs(x - mh_anchor))[:3]

        # Anchoring dm & A_V priors identically to src/19 (preserving validated distances)
        plx_w = (float(r["parallax_wmean_mas"]) + 0.029) if pd.notna(r.get("parallax_wmean_mas")) else np.nan
        plx_e = float(r["parallax_werr_mas"]) if pd.notna(r.get("parallax_werr_mas")) else 0.1
        d_sh = float(r["dist_sh_kpc_med"]) if pd.notna(r.get("dist_sh_kpc_med")) else np.nan
        sh_frac = float(r["shboost_frac"]) if pd.notna(r.get("shboost_frac")) else 0.0

        if cid == "1-2562-2":
            dm_prior, dm_sig = 18.5, 0.35
        elif np.isfinite(plx_w) and plx_w > 0.20 and (plx_w / max(plx_e, 0.01)) > 5.0:
            dm_prior = 5.0 * np.log10((1.0 / plx_w) * 1000.0) - 5.0
            dm_sig = max(0.25, 2.17 * max(plx_e, 0.03) / plx_w)
        elif np.isfinite(d_sh) and d_sh > 0.1:
            dm_prior = 5.0 * np.log10(d_sh * 1000.0) - 5.0
            dm_sig = 0.65
        else:
            # Weakly anchor to existing dm_iso if no parallax/SHBoost prior
            dm_prior = float(r["dm_iso"]) if pd.notna(r.get("dm_iso")) else 13.0
            dm_sig = 1.2

        if sh_frac >= 0.05 and pd.notna(r.get("av_med")):
            av_prior = float(r["av_med"])
            av_sig = max(0.45, 0.35 * av_prior)
        else:
            av_prior = 0.45 if cid == "1-2562-2" else None
            av_sig = 0.40

        dm0 = float(r["dm_iso"]) if pd.notna(r.get("dm_iso")) else dm_prior
        av0 = max(0.0, float(r["av_iso"])) if pd.notna(r.get("av_iso")) else (av_prior if av_prior is not None else 0.4)
        # Allow dm to move within +/- 0.8 mag around dm0 (or dm_prior) so distances remain physically anchored
        dm_grid = np.linspace(max(5.0, dm0 - 0.8), min(19.0, dm0 + 0.8), 7)
        av_grid = np.linspace(max(0.0, av0 - 0.5), min(5.5, av0 + 0.5), 5)

        # Stage 1: Fast batched coarse scan over (feh, 0.20-dex ages)
        coarse_ages = [a for a in all_ages if round(a * 100) % 20 == 0 or a in (6.6, 7.0, 10.1)]
        best = (1e9, feh_cands[0], 9.0, dm0, av0)
        for feh in feh_cands:
            for age in coarse_ages:
                tr = trees.get((feh, age))
                if tr is None:
                    continue
                v, dm_b, av_b = eval_grid_batched(obs_c, obs_g, bright_mask, has_bright, tr, dm_grid, av_grid, dm_prior, dm_sig, av_prior, av_sig)
                if v < best[0]:
                    best = (v, feh, age, dm_b, av_b)

        # Stage 2: Fine 0.05-dex age refinement around best + local (dm, av) polish
        _, b_feh, b_age, b_dm, b_av = best
        fine_ages = [a for a in all_ages if abs(a - b_age) <= 0.30]
        feh_fine = sorted(feh_cands, key=lambda x: abs(x - b_feh))[:2]
        loc_dm = np.array([b_dm - 0.15, b_dm, b_dm + 0.15])
        loc_av = np.maximum(0.0, np.array([b_av - 0.10, b_av, b_av + 0.10]))
        cand_scores = []
        for feh in feh_fine:
            for age in fine_ages:
                tr = trees.get((feh, age))
                if tr is None:
                    continue
                v, dm_b, av_b = eval_grid_batched(obs_c, obs_g, bright_mask, has_bright, tr, loc_dm, loc_av, dm_prior, dm_sig, av_prior, av_sig)
                cand_scores.append((v, feh, age, dm_b, av_b))
        cand_scores.sort(key=lambda x: x[0])

        best_f = cand_scores[0]
        for _, feh, age, d_init, a_init in cand_scores[:3]:
            tr = trees[(feh, age)]
            res = minimize(
                lambda x: eval_loss(obs_c, obs_g, bright_mask, has_bright, tr, x[0], x[1], dm_prior, dm_sig, av_prior, av_sig),
                x0=[d_init, a_init],
                method="Nelder-Mead",
                options={"xatol": 0.015, "fatol": 1e-4, "maxiter": 40},
            )
            if float(res.fun) < best_f[0]:
                best_f = (float(res.fun), feh, age, float(res.x[0]), max(0.0, float(res.x[1])))

        v_opt, feh_opt, age_opt, dm_opt, av_opt = best_f
        tr_opt = trees[(feh_opt, age_opt)]
        qc = (obs_c - K_BPRP * av_opt) * SCALE_C
        qg = obs_g - dm_opt - K_G * av_opt
        dists, _ = tr_opt.query(np.column_stack([qc, qg]), k=1)
        dc_opt = float(np.median(dists) / SCALE_C)

        # Stage 3: Batched loss profile across 0.15-dex steps at best feh (including bright turnoff/RGB weighting!)
        prof_ages_fast = [a for a in all_ages if round(a * 100) % 15 == 0 or a in (6.6, 10.1)]
        p_dm = np.array([dm_opt - 0.15, dm_opt, dm_opt + 0.15])
        p_av = np.maximum(0.0, np.array([av_opt - 0.08, av_opt, av_opt + 0.08]))
        prof_loss = np.array([
            eval_grid_batched(obs_c, obs_g, bright_mask, has_bright, trees[(feh_opt, age)], p_dm, p_av, dm_prior, dm_sig, av_prior, av_sig)[0]
            for age in prof_ages_fast
        ])
        l_min_p = float(np.min(prof_loss))
        # Plausible age interval: ages where total Huber+bright-star loss stays within +25% (min +0.004) of minimum
        tol_l = max(0.004, 0.25 * l_min_p)
        ok_ages = [prof_ages_fast[i] for i, v in enumerate(prof_loss) if v <= l_min_p + tol_l]
        if not ok_ages:
            ok_ages = [age_opt]
        a_lo = min(min(ok_ages), age_opt)
        a_hi = max(max(ok_ages), age_opt)
        span_dex = round(a_hi - a_lo, 2)

        if span_dex >= 1.0:
            age_flag = "ms_unconstrained"
        elif age_opt >= MAX_LOG_AGE - 0.01:
            age_flag = "old_grid_bound"
        else:
            age_flag = "constrained"

        dist_kpc = float(10.0 ** ((dm_opt + 5.0) / 5.0) / 1000.0)
        glon = np.radians(float(r["glon_deg"]))
        glat = np.radians(float(r["glat_deg"]))
        xg = dist_kpc * np.cos(glat) * np.cos(glon) - R_SUN
        yg = dist_kpc * np.cos(glat) * np.sin(glon)
        zg = dist_kpc * np.sin(glat) + Z_SUN
        rg = float(np.hypot(xg, yg))

        return {
            "cluster_id": cid,
            "feh_new": round(feh_opt, 2),
            "log_age_new": round(age_opt, 2),
            "age_gyr_new": round(float(10.0 ** (age_opt - 9.0)), 3),
            "age_lo_gyr": round(float(10.0 ** (a_lo - 9.0)), 3),
            "age_hi_gyr": round(float(10.0 ** (a_hi - 9.0)), 3),
            "log_age_span_dex": span_dex,
            "age_flag": age_flag,
            "dm_new": round(dm_opt, 3),
            "dist_new": round(dist_kpc, 3),
            "av_new": round(av_opt, 3),
            "dc_new": round(dc_opt, 4),
            "rg_new": round(rg, 3),
            "zg_new": round(zg, 3),
        }

    records = master.to_dict("records")
    with ThreadPoolExecutor(max_workers=6) as ex:
        res_rows = list(ex.map(refit_one, records))
    rdf = pd.DataFrame(res_rows)

    # Diagnostic summary on all 1,179 and on all 112 Gold + Frontier
    fitted = rdf[rdf["age_gyr_new"].notna()]
    print(f"\nRefitted {len(fitted)} clusters (max log_age={fitted['log_age_new'].max():.2f} -> {fitted['age_gyr_new'].max():.2f} Gyr)")
    print("Age flag breakdown across all 1,179 fitted:")
    print(fitted["age_flag"].value_counts().to_string())

    gf_ids = set(st_all[st_all["stress_verdict"].isin(["GOLD_6D_VERIFIED", "GOLD_5D_VERIFIED", "FRONTIER_HIGH_VALUE", "FRONTIER_DESI_6D"])]["cluster_id"])
    comp = master[["cluster_id", "age_gyr", "log_age", "feh_iso", "dist_iso_kpc", "cmd_resid_mag", "met_med"]].merge(rdf, on="cluster_id").merge(st_all[["cluster_id", "stress_verdict"]], on="cluster_id", how="left")
    gf_comp = comp[comp["cluster_id"].isin(gf_ids)].copy()
    gf_comp["dist_rel_diff"] = (gf_comp["dist_new"] - gf_comp["dist_iso_kpc"]).abs() / gf_comp["dist_iso_kpc"]

    print("\n=== ALL 112 GOLD + FRONTIER AGE FLAGS ===")
    print(gf_comp.groupby(["stress_verdict", "age_flag"]).size().to_string())
    print(f"\nMax relative distance shift across all 112 Gold+Frontier: {gf_comp['dist_rel_diff'].max()*100:.1f}% (median {gf_comp['dist_rel_diff'].median()*100:.1f}%)")
    big_d = gf_comp[gf_comp["dist_rel_diff"] > 0.15]
    if not big_d.empty:
        print("Clusters with >15% distance shift:")
        print(big_d[["cluster_id", "stress_verdict", "dist_iso_kpc", "dist_new", "age_gyr", "age_gyr_new", "cmd_resid_mag", "dc_new", "age_flag"]].to_string(index=False))

    print("\n=== ALL 13 FRONTIER CLUSTERS: OLD -> CLEAN REFIT ===")
    fr_c = gf_comp[gf_comp["stress_verdict"].str.startswith("FRONTIER")].sort_values("cluster_id")
    for _, x in fr_c.iterrows():
        print(
            f"{x['cluster_id']:7s} | d: {x['dist_iso_kpc']:5.2f}->{x['dist_new']:5.2f} kpc | "
            f"feh: {x['feh_iso']:+.2f}->{x['feh_new']:+.2f} | "
            f"age: {x['age_gyr']:5.2f} -> {x['age_gyr_new']:5.2f} [{x['age_lo_gyr']:.2f}--{x['age_hi_gyr']:.2f}] ({x['age_flag']}, span={x['log_age_span_dex']:.2f}) | "
            f"dc: {x['cmd_resid_mag']:.3f}->{x['dc_new']:.3f}"
        )

    print("\n=== KEY NAMED GOLD CLUSTERS IN PAPER TEXT ===")
    named = ["1-3741", "1-3365", "1-4382", "1-3718", "1-5265", "1-5293", "1-4831", "1-1339", "1-541", "1-2052", "1-3322", "1-1203", "1-407", "1-2570", "1-4970", "1-3781"]
    nc = gf_comp[gf_comp["cluster_id"].isin(named)].sort_values("cluster_id")
    for _, x in nc.iterrows():
        print(
            f"{x['cluster_id']:7s} | d: {x['dist_iso_kpc']:5.2f}->{x['dist_new']:5.2f} kpc | "
            f"age: {x['age_gyr']:5.3f} -> {x['age_gyr_new']:5.3f} [{x['age_lo_gyr']:.2f}--{x['age_hi_gyr']:.2f}] ({x['age_flag']}) | "
            f"dc: {x['cmd_resid_mag']:.3f}->{x['dc_new']:.3f}"
        )

    if not args.apply:
        print("\n[DRY-RUN] No files modified. Re-run with --apply to write clean ages & intervals.")
        return

    # Apply ONLY clean ages, intervals, feh_iso, av_iso, and keep distances anchored unless we also update
    # Wait: let's update all isochrone-derived columns consistently (log_age, age_gyr, age_lo_gyr, age_hi_gyr,
    # log_age_span_dex, age_flag, feh_iso, av_iso, dm_iso, dist_iso_kpc, rg_iso_kpc, zg_iso_kpc, cmd_resid_mag)
    # and recompute r50_pc & vtan_disp_kms consistently where dist_iso_kpc updated!
    ridx = rdf.set_index("cluster_id")
    upd_mask = master["cluster_id"].isin(ridx[ridx["age_gyr_new"].notna()].index)
    cids_u = master.loc[upd_mask, "cluster_id"]
    master.loc[upd_mask, "feh_iso"] = cids_u.map(ridx["feh_new"])
    master.loc[upd_mask, "log_age"] = cids_u.map(ridx["log_age_new"])
    master.loc[upd_mask, "age_gyr"] = cids_u.map(ridx["age_gyr_new"])
    master["age_lo_gyr"] = master["cluster_id"].map(ridx["age_lo_gyr"])
    master["age_hi_gyr"] = master["cluster_id"].map(ridx["age_hi_gyr"])
    master["log_age_span_dex"] = master["cluster_id"].map(ridx["log_age_span_dex"])
    master["age_flag"] = master["cluster_id"].map(ridx["age_flag"]).fillna("")
    master.loc[upd_mask, "av_iso"] = cids_u.map(ridx["av_new"])
    master.loc[upd_mask, "dm_iso"] = cids_u.map(ridx["dm_new"])
    master.loc[upd_mask, "dist_iso_kpc"] = cids_u.map(ridx["dist_new"])
    master.loc[upd_mask, "rg_iso_kpc"] = cids_u.map(ridx["rg_new"])
    master.loc[upd_mask, "zg_iso_kpc"] = cids_u.map(ridx["zg_new"])
    master.loc[upd_mask, "cmd_resid_mag"] = cids_u.map(ridx["dc_new"])
    # Update r50_pc consistently with updated dist_iso_kpc
    master.loc[upd_mask, "r50_pc"] = np.round(
        master.loc[upd_mask, "dist_iso_kpc"] * 1000.0 * np.radians(master.loc[upd_mask, "r50_arcmin"] / 60.0), 2
    )
    master.to_parquet(PROC / "dr3_all1249_master_vetted.parquet", index=False)
    master.to_csv(PROC / "dr3_all1249_master_vetted.csv", index=False)

    # Also propagate updated columns cleanly into dr3_all407_tier1_stress_tests.csv & dr3_gold_and_frontier_stress_tests.csv
    for fname in ("dr3_all407_tier1_stress_tests.csv", "dr3_gold_and_frontier_stress_tests.csv"):
        p = PROC / fname
        df_s = pd.read_csv(p)
        df_s["cluster_id"] = df_s["cluster_id"].astype(str).str.strip()
        m_idx = master.set_index("cluster_id")
        for col in ("feh_iso", "log_age", "age_gyr", "age_lo_gyr", "age_hi_gyr", "log_age_span_dex", "age_flag", "av_iso", "dist_iso_kpc", "rg_iso_kpc", "zg_iso_kpc", "cmd_resid_mag", "r50_pc"):
            if col in m_idx.columns:
                df_s[col] = df_s["cluster_id"].map(m_idx[col])
        df_s.to_csv(p, index=False)

    print("Applied clean MIST ages, intervals, and flags to master and stress-test CSV/Parquet files!")


if __name__ == "__main__":
    main()
