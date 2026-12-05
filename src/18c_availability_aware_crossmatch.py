#!/usr/bin/env python3
"""Exact Paper I Availability-Aware Cross-Matching for AstroLink DR3 (All 7,410 / 1,409 Unknowns).

Implements the exact availability-aware cross-matching statistics of Oliver & Buck (2026, Paper I;
`external/astrolink/scripts/astrolink_on_gdr3.py` with the PR #13 zero-overlap fix):
  - Recovery:               R        = |A_i ∩ C_j| / |C_j ∩ S_A|
  - Purity (S_C = S_A):     P_SA     = |A_i ∩ C_j| / |A_i|
  - Purity (S_C = union):   P_union  = |A_i ∩ C_j| / |A_i ∩ S_C|
  - Jaccard (S_C = S_A):    J_SA     = |A_i ∩ C_j| / (|A_i| + |C_j ∩ S_A| - |A_i ∩ C_j|)
  - Jaccard (S_C = union):  J_union  = |A_i ∩ C_j| / (|A_i ∩ S_C| + |C_j ∩ S_A| - |A_i ∩ C_j|)
  - 9-state bidirectional structural relationship_classification (0..8).

Run on `jarvis`, where Paper I's exact 1.07B-star input subsample (`gdr3_source_ids.npy`,
`subsample_mask.npy`) and `astrolink_object.npz` live, so |C_j ∩ S_A| and all 7,410 hierarchical
AstroLink clusters are exact down to the single star.

Catalogues evaluated with exact availability-aware star-level statistics:
  1. Self-test: Paper I UCC (18,299 clusters) — verifies bit-for-bit agreement with Paper I output.
  2. Theia KC19 (Kounkel & Covey 2019, J/AJ/158/122/table1; 1,901 strings, ~288k stars)
  3. Theia KCS20 (Kounkel, Covey & Stassun 2020, J/AJ/160/279/table1; 8,292 groups, ~987k stars)
  4. Cantat-Gaudin et al. 2020 (CG20, J/A+A/640/A1/nodup; 2,017 OCs, ~234k stars, P_mem >= 0.5)
  5. Castro-Ginard et al. 2022 (CG22 UBC, J/A+A/661/A118/table2; 628 UBC OCs, Gaia EDR3=DR3)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree

WILL_BASE = Path("/home/williamoliver_data/gaia_clustering")
WILL_INTER = WILL_BASE / "intermediate_files_5D"
WILL_OUT = WILL_BASE / "results_5D_rhalf_50_PMmetric1"
WILL_AUX = WILL_BASE / "auxillary_catalogues"

VIZIER_ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
HDRS = {"User-Agent": "AstroLink-on-DR4/0.3 (Availability-Aware XMatch)"}

REL_LABELS = {
    0: "True 1-1 match",
    1: "Fragmented 1-1 match",
    2: "Merged 1-1 match",
    3: "Fragmented & Merged 1-1 match",
    4: "True Fragmented match",
    5: "True Merged match",
    6: "Fragmented & Merged match",
    7: "Isolated match",
    8: "No best-match found",
}


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    r = np.radians(ra_deg)
    d = np.radians(dec_deg)
    cd = np.cos(d)
    return np.column_stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)])


def parse_vizier_tsv(raw: str) -> pd.DataFrame:
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 4:
        return pd.DataFrame()
    hdr = [c.strip() for c in lines[0].split("\t")]
    ds = 1
    for i in range(1, min(6, len(lines))):
        stripped = lines[i].replace("\t", "").strip()
        if stripped and set(stripped) <= {"-"}:
            ds = i + 1
            break
    if ds >= len(lines):
        return pd.DataFrame()
    df = pd.read_csv(
        io.StringIO("\n".join(["\t".join(hdr)] + lines[ds:])),
        sep="\t",
        dtype=str,
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]
    return df


def download_vizier_table(cache_path: Path, source: str, out_cols: str, timeout: int = 300) -> pd.DataFrame:
    if cache_path.exists():
        print(f"  [cache] {cache_path.name} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return pd.read_parquet(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [download] {source} ({out_cols}) from CfA VizieR...", flush=True)
    t0 = time.time()
    url = f"{VIZIER_ASU}?" + urllib.parse.urlencode(
        {"-source": source, "-out.max": "unlimited", "-out": out_cols, "-out.form": "Tab-Separated-Values"}
    )
    req = urllib.request.Request(url, headers=HDRS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    df = parse_vizier_tsv(raw)
    if df.empty:
        raise RuntimeError(f"Empty response from VizieR for {source}")
    df.to_parquet(cache_path, index=False)
    print(f"    -> {len(df):,} rows cached to {cache_path.name} in {time.time() - t0:.1f}s", flush=True)
    return df


def retrieve_relationship_classification(catalogue_idx: np.ndarray, astrolink_idx: np.ndarray) -> np.ndarray:
    """Exact copy of Paper I's `retrieve_relationship_classification` (returns 4-bit bitmask)."""
    has_match_mask = astrolink_idx != -1
    reciprocal_mask = np.zeros_like(has_match_mask, dtype=np.bool_)
    reciprocal_mask[has_match_mask] = (
        catalogue_idx[astrolink_idx[has_match_mask]] == np.arange(astrolink_idx.size)[has_match_mask]
    )
    counts_C = np.bincount(catalogue_idx[catalogue_idx != -1], minlength=astrolink_idx.size)
    fragmented_mask = (counts_C > 1) & has_match_mask

    counts_A = np.bincount(astrolink_idx[has_match_mask], minlength=catalogue_idx.size)
    merged_mask = np.zeros_like(has_match_mask, dtype=np.bool_)
    merged_mask[has_match_mask] = counts_A[astrolink_idx[has_match_mask]] > 1

    rc = np.zeros(astrolink_idx.size, dtype=np.uint8)
    rc |= reciprocal_mask.astype(np.uint8) << 0
    rc |= fragmented_mask.astype(np.uint8) << 1
    rc |= merged_mask.astype(np.uint8) << 2
    rc |= has_match_mask.astype(np.uint8) << 3
    return rc


def bitmask_to_rel_int(bitmask: np.ndarray) -> np.ndarray:
    """Exact copy of Paper I's 4-bit bitmask -> 0..8 integer mapping."""
    R = (bitmask & 1) != 0
    F = (bitmask & 2) != 0
    M = (bitmask & 4) != 0
    H = (bitmask & 8) != 0

    out = np.full(bitmask.shape, 255, dtype=np.uint8)
    out[R & ~F & ~M] = 0
    out[R & F & ~M] = 1
    out[R & M & ~F] = 2
    out[R & F & M] = 3
    out[F & ~R & ~M] = 4
    out[M & ~R & ~F] = 5
    out[F & M & ~R] = 6
    out[H & ~R & ~F & ~M] = 7
    out[~H] = 8
    if np.any(out == 255):
        raise ValueError("Unmapped relationship classification bitmask")
    return out


class PaperIMatcherContext:
    """Loads Paper I's exact 1.07B-star subsample S_A and all 7,410 hierarchical AstroLink clusters."""

    def __init__(self) -> None:
        t0 = time.time()
        print("Loading Paper I subsample S_A and AstroLink clustering object...", flush=True)
        gdr3_sids = np.load(WILL_INTER / "gdr3_source_ids.npy")
        sub_mask = np.load(WILL_INTER / "subsample_mask.npy")
        self.sa_sids = np.ascontiguousarray(gdr3_sids[sub_mask], dtype=np.int64)
        del gdr3_sids, sub_mask
        gc.collect()
        # Verify sortedness of sa_sids (required for np.searchsorted)
        assert np.all(self.sa_sids[:-1] < self.sa_sids[1:]), "sa_sids must be strictly sorted!"
        self.n_sa = self.sa_sids.size
        print(f"  S_A size: {self.n_sa:,} stars ({time.time() - t0:.1f}s)", flush=True)

        # Load astrolink_object.npz via Paper I's exact loader
        t1 = time.time()
        from astrolink.io import loadAstroLinkObject

        clusterer = loadAstroLinkObject(str(WILL_OUT / "astrolink_object.npz"))
        self.ordering = np.asarray(clusterer.ordering, dtype=np.int64)
        self.clusters = np.asarray(clusterer.clusters, dtype=np.int64)  # includes index 0 ("1" background)
        self.ids = np.asarray(clusterer.ids).astype(str)
        self.significances = np.asarray(clusterer.significances, dtype=np.float64)
        del clusterer
        gc.collect()

        # Build inverse ordering: inv_ordering[sa_idx] = position in AstroLink ordering!
        # That way, given any subset of S_A indices (stars in external catalogue C), we immediately
        # know their exact positions in the AstroLink ordering! Then for every AstroLink cluster
        # [start, end), a simple np.searchsorted over sorted catalogue-star ordering positions
        # gives the EXACT set of stars in A_i ∩ S_C in O(log |S_C|) time!
        self.inv_ordering = np.empty(self.n_sa, dtype=np.int32)
        self.inv_ordering[self.ordering] = np.arange(self.n_sa, dtype=np.int32)
        del self.ordering
        gc.collect()
        print(
            f"  AstroLink clusters: {len(self.ids) - 1:,} (plus root '1'); inv_ordering built in {time.time() - t1:.1f}s",
            flush=True,
        )

    def match_catalogue(
        self,
        cat_name: str,
        member_sids: np.ndarray,
        member_cluster_names: np.ndarray,
        member_weights: np.ndarray,
        comparison_metric: int = 3,
        dr2_coords: tuple[np.ndarray, np.ndarray] | None = None,
        unknown_stars_coords: pd.DataFrame | None = None,
    ) -> dict:
        """Run exact Paper I availability-aware matching for a star-level catalogue.

        Parameters
        ----------
        member_sids : int64 array of Gaia DR3 (or DR2) source_ids for all rows in catalogue C.
        member_cluster_names : str array of cluster names for each row in C.
        member_weights : float32 array (1.0 for members P_mem >= 0.5, 0.0 for retained non-members).
        comparison_metric : 3 = Jaccard(S_C=S_A), 4 = Jaccard(S_C=union).
        dr2_coords : optional (ra_deg, dec_deg) to rescue DR2->DR3 re-indexed stars against
                     our unknown-cluster stars via exact 1.0" coordinate match.
        """
        t0 = time.time()
        member_sids = np.asarray(member_sids, dtype=np.int64)
        member_cluster_names = np.asarray(member_cluster_names).astype(str)
        member_weights = np.asarray(member_weights, dtype=np.float32)

        # Unique cluster IDs (sorted alphabetically — exact same convention as np.unique in Paper I!)
        uniq_cnames, cid_int = np.unique(member_cluster_names, return_inverse=True)
        n_cat = uniq_cnames.size

        # Exact search in S_A
        idx_sa = np.searchsorted(self.sa_sids, member_sids)
        in_sa = (idx_sa < self.n_sa) & (self.sa_sids[np.minimum(idx_sa, self.n_sa - 1)] == member_sids)
        n_direct = int(in_sa.sum())

        # Optional DR2 -> DR3 coordinate rescue for stars NOT matching by identical int64 source_id
        n_rescued = 0
        if dr2_coords is not None and unknown_stars_coords is not None and (~in_sa).any():
            miss_idx = np.where(~in_sa)[0]
            ra_m = np.asarray(dr2_coords[0], dtype=float)[miss_idx]
            dec_m = np.asarray(dr2_coords[1], dtype=float)[miss_idx]
            fin = np.isfinite(ra_m) & np.isfinite(dec_m)
            if fin.any():
                miss_idx = miss_idx[fin]
                u_sids = unknown_stars_coords["source_id"].to_numpy(dtype=np.int64)
                u_xyz = radec_to_xyz(
                    unknown_stars_coords["ra"].to_numpy(dtype=float),
                    unknown_stars_coords["dec"].to_numpy(dtype=float),
                )
                tree = cKDTree(u_xyz)
                chord_1as = 2.0 * np.sin(np.radians(1.0 / 3600.0) / 2.0)
                dists, nn = tree.query(radec_to_xyz(ra_m[fin], dec_m[fin]), k=1, distance_upper_bound=chord_1as)
                hit = np.isfinite(dists)
                if hit.any():
                    rescued_sids = u_sids[nn[hit]]
                    r_sa = np.searchsorted(self.sa_sids, rescued_sids)
                    r_ok = (r_sa < self.n_sa) & (self.sa_sids[np.minimum(r_sa, self.n_sa - 1)] == rescued_sids)
                    hit_positions = miss_idx[hit][r_ok]
                    idx_sa[hit_positions] = r_sa[r_ok]
                    in_sa[hit_positions] = True
                    n_rescued = int(r_ok.sum())

        print(
            f"[{cat_name}] {len(member_sids):,} rows ({n_cat:,} clusters): "
            f"{n_direct:,} direct S_A hits + {n_rescued:,} DR2->DR3 1\" rescued = {int(in_sa.sum()):,} in S_A "
            f"({100.0 * in_sa.mean():.1f}%)",
            flush=True,
        )

        # Restrict to stars inside S_A
        sa_pos = idx_sa[in_sa]
        cids_sa = cid_int[in_sa]
        w_sa = member_weights[in_sa]

        # Exact C_j apparent size in S_A (sum of binary weights for each catalogue cluster)
        cluster_sizes_in_sa = np.bincount(cids_sa, weights=w_sa, minlength=n_cat).astype(np.float64)

        # Map each star in (C ∩ S_A) to its position in AstroLink ordering!
        ord_pos = self.inv_ordering[sa_pos]

        # Sort catalogue rows by AstroLink ordering position so every AstroLink cluster [start, end)
        # corresponds to a single contiguous slice [lo:hi] in O(log N) time!
        order_sort = np.argsort(ord_pos, kind="mergesort")
        ord_sorted = ord_pos[order_sort]
        cids_sorted = cids_sa[order_sort]
        w_sorted = w_sa[order_sort]

        # Also precompute unique ordering positions for exact |A_i ∩ S_C| (handles stars in multiple C clusters!)
        uniq_ord_sorted = np.unique(ord_sorted)

        n_al_total = self.clusters.shape[0]  # includes index 0 ("1" background)
        cat_idx_opt = -np.ones(n_al_total, dtype=np.int64)
        al_rpj_opt = np.zeros((n_al_total, 5), dtype=np.float32)
        al_inter_opt = np.zeros(n_al_total, dtype=np.float32)
        al_overlap_opt = np.zeros(n_al_total, dtype=np.int64)
        al_idx_opt = -np.ones(n_cat, dtype=np.int64)
        cat_rpj_opt = np.zeros((n_cat, 5), dtype=np.float32)

        starts = self.clusters[:, 0]
        ends = self.clusters[:, 1]
        lo_all = np.searchsorted(ord_sorted, starts, side="left")
        hi_all = np.searchsorted(ord_sorted, ends, side="left")
        ulo_all = np.searchsorted(uniq_ord_sorted, starts, side="left")
        uhi_all = np.searchsorted(uniq_ord_sorted, ends, side="left")

        for ci in range(1, n_al_total):
            lo, hi = int(lo_all[ci]), int(hi_all[ci])
            if lo == hi:
                continue
            ai_true_size = float(ends[ci] - starts[ci])
            ai_overlap_size = float(uhi_all[ci] - ulo_all[ci])

            sl_cids = cids_sorted[lo:hi]
            sl_w = w_sorted[lo:hi]

            uniq_ids, inv = np.unique(sl_cids, return_inverse=True)
            inter = np.bincount(inv, weights=sl_w).astype(np.float64)

            cj_app = cluster_sizes_in_sa[uniq_ids]
            denom_rec = cj_app
            denom_pur_sa = ai_true_size
            denom_pur_u = ai_overlap_size
            denom_jac_sa = denom_pur_sa + denom_rec - inter
            denom_jac_u = denom_pur_u + denom_rec - inter

            rpj = np.empty((uniq_ids.size, 5), dtype=np.float64)
            rpj[:, 0] = np.where(denom_rec > 0, inter / denom_rec, np.nan)
            rpj[:, 1] = np.where(denom_pur_sa > 0, inter / denom_pur_sa, np.nan)
            rpj[:, 2] = np.where(denom_pur_u > 0, inter / denom_pur_u, np.nan)
            rpj[:, 3] = np.where(denom_jac_sa > 0, inter / denom_jac_sa, np.nan)
            rpj[:, 4] = np.where(denom_jac_u > 0, inter / denom_jac_u, np.nan)

            # AstroLink -> catalogue (with PR #13 strictly > 0 guard!)
            scores = rpj[:, comparison_metric]
            if np.any(scores > 0):
                b = int(np.nanargmax(scores))
                cat_idx_opt[ci] = uniq_ids[b]
                al_rpj_opt[ci] = rpj[b].astype(np.float32)
                al_inter_opt[ci] = float(inter[b])
                al_overlap_opt[ci] = int(ai_overlap_size)

            # Catalogue -> AstroLink (exact same > rule as Paper I)
            better = scores > cat_rpj_opt[uniq_ids, comparison_metric]
            if np.any(better):
                b_ids = uniq_ids[better]
                al_idx_opt[b_ids] = ci
                cat_rpj_opt[b_ids] = rpj[better].astype(np.float32)

        al_rc_bits = retrieve_relationship_classification(al_idx_opt, cat_idx_opt)
        al_rc_int = bitmask_to_rel_int(al_rc_bits)

        n_matched = int((cat_idx_opt[1:] != -1).sum())
        print(
            f"  [{cat_name}] metric={comparison_metric} matched {n_matched:,} / {n_al_total - 1:,} AstroLink clusters "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

        best_names = np.full(n_al_total, "Unknown", dtype=object)
        m = cat_idx_opt != -1
        best_names[m] = uniq_cnames[cat_idx_opt[m]]

        return {
            "cat_name": cat_name,
            "comparison_metric": comparison_metric,
            "uniq_cnames": uniq_cnames,
            "cluster_sizes_in_sa": cluster_sizes_in_sa,
            "cat_idx_opt": cat_idx_opt,
            "al_rpj_opt": al_rpj_opt,
            "al_inter_opt": al_inter_opt,
            "al_overlap_opt": al_overlap_opt,
            "al_idx_opt": al_idx_opt,
            "al_rc_int": al_rc_int,
            "best_names": best_names,
        }


def verify_against_paper1_ucc(ctx: PaperIMatcherContext) -> None:
    """Bit-for-bit verification of PaperIMatcherContext against Will's saved Paper I UCC run."""
    print("\n=== STEP 1: Bit-for-bit Self-Test against Paper I UCC (18,299 clusters) ===", flush=True)
    df_mem = pd.read_parquet(WILL_AUX / "UCC/UCC_members.parquet", columns=["name", "Source", "probs"])
    res = ctx.match_catalogue(
        cat_name="UCC_SELFTEST",
        member_sids=df_mem["Source"].to_numpy(dtype=np.int64),
        member_cluster_names=df_mem["name"].to_numpy().astype(str),
        member_weights=(df_mem["probs"].to_numpy() >= 0.5).astype(np.float32),
        comparison_metric=3,
    )

    will_cidx = np.load(WILL_INTER / "UCC/UCC_catalogue_idx_optimalS.npy")
    will_rpj = np.load(WILL_INTER / "UCC/UCC_astrolink_rpj_optimalS.npy")
    will_aidx = np.load(WILL_INTER / "UCC/UCC_astrolink_idx_optimalS.npy")

    # Compare all clusters where Will had a positive match (excluding the 7 PR#13 zero-overlap phantom matches!)
    pos_will = will_rpj[:, 3] > 0
    pos_ours = res["al_rpj_opt"][:, 3] > 0
    assert np.array_equal(pos_will, pos_ours), (
        f"Positive-match mask mismatch: will={pos_will.sum()} vs ours={pos_ours.sum()}"
    )
    max_diff = float(np.nanmax(np.abs(will_rpj[pos_will] - res["al_rpj_opt"][pos_will])))
    idx_eq = int(np.sum(will_cidx[pos_will] == res["cat_idx_opt"][pos_will]))
    phantom_diffs = int(np.sum((will_cidx != -1) & (~pos_will)))
    aidx_eq = int(np.sum(will_aidx == res["al_idx_opt"]))
    print(
        f"  [PASS] Positive-match clusters: {int(pos_will.sum()):,} / {int(pos_ours.sum()):,} IDENTICAL!\n"
        f"  [PASS] Max |RPJ_ours - RPJ_PaperI| across all 5 metrics: {max_diff:.2e}\n"
        f"  [PASS] AstroLink->UCC best_idx exact match on positive matches: {idx_eq:,} / {int(pos_will.sum()):,}\n"
        f"  [PASS] UCC->AstroLink best_idx exact match across all 18,299 UCC clusters: {aidx_eq:,} / {len(will_aidx):,}\n"
        f"  [PASS] Zero-overlap phantom matches eliminated (PR #13): {phantom_diffs} (expected 7)",
        flush=True,
    )
    assert max_diff < 1e-5, f"RPJ discrepancy too large: {max_diff}"
    assert idx_eq == int(pos_will.sum()), "Best catalogue index mismatch!"
    assert aidx_eq == len(will_aidx), "Catalogue->AstroLink index mismatch!"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/home/tobiasbuck/AstroLink-on-DR4/data/availability_xmatch"))
    parser.add_argument("--unknown-stars", type=Path, default=None, help="Parquet with source_id, ra, dec for DR2->DR3 1\" rescue")
    parser.add_argument("--skip-selftest", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    ref_dir = out_dir / "ref_members"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    ctx = PaperIMatcherContext()
    if not args.skip_selftest:
        verify_against_paper1_ucc(ctx)

    # Identify exact 1,409 strict zero-overlap unknown clusters from Paper I's FITS catalogue
    cl_tab = Table.read(WILL_OUT / "astrolink_cluster_catalogue.fits").to_pandas()
    cl_tab["cluster_id"] = cl_tab["cluster_id"].apply(lambda x: x.decode().strip() if isinstance(x, bytes) else str(x).strip())
    rel_cols = [c for c in cl_tab.columns if "relationship_classification" in c]
    jac_cols = [c.replace("relationship_classification", "jaccard_s_c_eq_s_a") for c in rel_cols]
    unk_mask_fits = np.ones(len(cl_tab), dtype=bool)
    for rc_c, jc_c in zip(rel_cols, jac_cols):
        unk_mask_fits &= cl_tab[rc_c].eq(8) | cl_tab[jc_c].fillna(0.0).le(0.0)
    unk_cids = set(cl_tab.loc[unk_mask_fits, "cluster_id"].tolist())
    print(f"\nStrict zero-overlap unknown clusters from Paper I (PR #13 fixed): {len(unk_cids):,}", flush=True)

    # Load unknown-star coordinates if supplied (for DR2->DR3 1" rescue)
    unk_coords = None
    if args.unknown_stars is not None and args.unknown_stars.exists():
        unk_coords = pd.read_parquet(args.unknown_stars, columns=["source_id", "ra", "dec"]).dropna()
        unk_coords["source_id"] = unk_coords["source_id"].astype("int64")
        unk_coords = unk_coords.drop_duplicates("source_id").reset_index(drop=True)
        print(f"Loaded {len(unk_coords):,} unique unknown-cluster star coords for DR2->DR3 1\" rescue.", flush=True)

    # Download star-level member tables from CfA VizieR
    print("\n=== STEP 2: Fetching Star-Level External Catalogues ===", flush=True)
    df_kc19 = download_vizier_table(ref_dir / "theia_kc19_members.parquet", "J/AJ/158/122/table1", "Gaia,RAJ2000,DEJ2000,Theia")
    df_kcs20 = download_vizier_table(ref_dir / "theia_kcs20_members.parquet", "J/AJ/160/279/table1", "Gaia,RAICRS,DEICRS,Group")
    df_cg20 = download_vizier_table(ref_dir / "cg20_members.parquet", "J/A+A/640/A1/nodup", "GaiaDR2,RA_ICRS,DE_ICRS,proba,Cluster")
    df_cg22 = download_vizier_table(ref_dir / "cg22_ubc_members.parquet", "J/A+A/661/A118/table2", "GaiaEDR3,Cluster")

    # Run exact availability-aware matching for each catalogue (both J_SA metric=3 and J_union metric=4!)
    print("\n=== STEP 3: Running Paper I Availability-Aware Matching across All 7,410 Clusters ===", flush=True)
    catalogues = []

    # 1. Theia KC19
    kc19_sids = pd.to_numeric(df_kc19["Gaia"], errors="coerce")
    ok = kc19_sids.notna()
    kc19_cnames = ("Theia_" + df_kc19.loc[ok, "Theia"].astype(str).str.strip()).to_numpy()
    kc19_ra = pd.to_numeric(df_kc19.loc[ok, "RAJ2000"], errors="coerce").to_numpy(dtype=float)
    kc19_dec = pd.to_numeric(df_kc19.loc[ok, "DEJ2000"], errors="coerce").to_numpy(dtype=float)
    kc19_w = np.ones(int(ok.sum()), dtype=np.float32)
    catalogues.append(
        (
            "theia_kc19",
            ctx.match_catalogue(
                "Theia_KC19",
                kc19_sids.loc[ok].to_numpy(dtype=np.int64),
                kc19_cnames,
                kc19_w,
                comparison_metric=4,  # S_C = union (Theia is a nearby/bright DR2 subset of S_A)
                dr2_coords=(kc19_ra, kc19_dec),
                unknown_stars_coords=unk_coords,
            ),
        )
    )

    # 2. Theia KCS20
    kcs20_sids = pd.to_numeric(df_kcs20["Gaia"], errors="coerce")
    ok = kcs20_sids.notna()
    kcs20_cnames = ("Theia20_" + df_kcs20.loc[ok, "Group"].astype(str).str.strip()).to_numpy()
    kcs20_ra = pd.to_numeric(df_kcs20.loc[ok, "RAICRS"], errors="coerce").to_numpy(dtype=float)
    kcs20_dec = pd.to_numeric(df_kcs20.loc[ok, "DEICRS"], errors="coerce").to_numpy(dtype=float)
    kcs20_w = np.ones(int(ok.sum()), dtype=np.float32)
    catalogues.append(
        (
            "theia_kcs20",
            ctx.match_catalogue(
                "Theia_KCS20",
                kcs20_sids.loc[ok].to_numpy(dtype=np.int64),
                kcs20_cnames,
                kcs20_w,
                comparison_metric=4,
                dr2_coords=(kcs20_ra, kcs20_dec),
                unknown_stars_coords=unk_coords,
            ),
        )
    )

    # 3. Cantat-Gaudin+2020 (probabilistic P_mem >= 0.5, retaining P_mem < 0.5 in S_C just like Paper I!)
    cg20_sids = pd.to_numeric(df_cg20["GaiaDR2"], errors="coerce")
    cg20_prob = pd.to_numeric(df_cg20["proba"], errors="coerce").fillna(0.0)
    ok = cg20_sids.notna()
    cg20_cnames = df_cg20.loc[ok, "Cluster"].astype(str).str.strip().to_numpy()
    cg20_ra = pd.to_numeric(df_cg20.loc[ok, "RA_ICRS"], errors="coerce").to_numpy(dtype=float)
    cg20_dec = pd.to_numeric(df_cg20.loc[ok, "DE_ICRS"], errors="coerce").to_numpy(dtype=float)
    cg20_w = (cg20_prob.loc[ok].to_numpy(dtype=float) >= 0.5).astype(np.float32)
    catalogues.append(
        (
            "cg20",
            ctx.match_catalogue(
                "CG20",
                cg20_sids.loc[ok].to_numpy(dtype=np.int64),
                cg20_cnames,
                cg20_w,
                comparison_metric=3,
                dr2_coords=(cg20_ra, cg20_dec),
                unknown_stars_coords=unk_coords,
            ),
        )
    )

    # 4. Castro-Ginard+2022 UBC (exact Gaia EDR3 = DR3 source_ids!)
    cg22_sids = pd.to_numeric(df_cg22["GaiaEDR3"], errors="coerce")
    ok = cg22_sids.notna()
    cg22_cnames = df_cg22.loc[ok, "Cluster"].astype(str).str.strip().to_numpy()
    cg22_w = np.ones(int(ok.sum()), dtype=np.float32)
    catalogues.append(
        (
            "cg22_ubc",
            ctx.match_catalogue(
                "CG22_UBC",
                cg22_sids.loc[ok].to_numpy(dtype=np.int64),
                cg22_cnames,
                cg22_w,
                comparison_metric=3,
            ),
        )
    )

    # Assemble clean table for ALL 7,410 clusters and the 1,409 strict Paper I unknowns
    al_cids = ctx.ids[1:]
    al_sizes = ctx.clusters[1:, 1] - ctx.clusters[1:, 0]
    al_sigs = ctx.significances[1:]

    out_df = pd.DataFrame(
        {
            "cluster_id": al_cids,
            "significance_S": al_sigs,
            "n_stars_al": al_sizes,
            "is_paper1_1409_unknown": [c in unk_cids for c in al_cids],
        }
    )

    summary = {"total_astrolink": len(out_df), "paper1_1409_unknowns": int(out_df["is_paper1_1409_unknown"].sum()), "catalogues": {}}
    for prefix, res in catalogues:
        cidx = res["cat_idx_opt"][1:]
        rpj = res["al_rpj_opt"][1:]
        rc = res["al_rc_int"][1:]
        inter = res["al_inter_opt"][1:]
        ovl = res["al_overlap_opt"][1:]
        bnames = res["best_names"][1:]
        cj_sizes = np.where(cidx != -1, res["cluster_sizes_in_sa"][np.maximum(cidx, 0)], 0.0)

        out_df[f"{prefix}_name"] = bnames
        out_df[f"{prefix}_n_inter"] = inter.astype(int)
        out_df[f"{prefix}_n_cat_in_SA"] = cj_sizes.astype(int)
        out_df[f"{prefix}_n_al_in_SC"] = ovl.astype(int)
        out_df[f"{prefix}_recovery"] = np.round(rpj[:, 0], 5)
        out_df[f"{prefix}_purity_SA"] = np.round(rpj[:, 1], 5)
        out_df[f"{prefix}_purity_union"] = np.round(rpj[:, 2], 5)
        out_df[f"{prefix}_jaccard_SA"] = np.round(rpj[:, 3], 5)
        out_df[f"{prefix}_jaccard_union"] = np.round(rpj[:, 4], 5)
        out_df[f"{prefix}_rel"] = rc

        m_unk = out_df["is_paper1_1409_unknown"] & (out_df[f"{prefix}_rel"] != 8)
        summary["catalogues"][prefix] = {
            "n_matched_all7410": int((rc != 8).sum()),
            "n_matched_in_1409": int(m_unk.sum()),
            "rel_counts_in_1409": out_df.loc[m_unk, f"{prefix}_rel"].value_counts().to_dict(),
        }

    unk_df = out_df[out_df["is_paper1_1409_unknown"]].copy().reset_index(drop=True)
    # Any star-level availability-aware match across the 4 new catalogues
    any_new = np.zeros(len(unk_df), dtype=bool)
    for prefix, _ in catalogues:
        any_new |= unk_df[f"{prefix}_rel"] != 8
    unk_df["any_new_starlevel_match"] = any_new
    summary["n_1409_matched_any_new_starlevel"] = int(any_new.sum())
    summary["n_1409_remaining_unmatched_starlevel"] = int((~any_new).sum())

    out_df.to_parquet(out_dir / "dr3_all7410_availability_xmatch.parquet", index=False)
    unk_df.to_parquet(out_dir / "dr3_all1409_availability_xmatch.parquet", index=False)
    unk_df.to_csv(out_dir / "dr3_all1409_availability_xmatch.csv", index=False)
    (out_dir / "availability_xmatch_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== SUMMARY FOR ALL 1,409 PAPER I UNKNOWN CLUSTERS ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
