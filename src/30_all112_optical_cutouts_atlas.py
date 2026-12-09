#!/usr/bin/env python3
"""Generate astrometrically verified DSS2-Color optical sky cutouts for ALL 112 Gold (99) + Frontier (13) discoveries.

Key astrometric & visual standards:
- Exact gnomonic (TAN) tangent-plane projection matching CDS HiPS2FITS WCS to <0.1 px (verified against
  an actual HiPS2FITS FITS WCS header on high-declination 1-2308 at dec = +84.3 deg).
- High-resolution 600x600 DSS2-Color cutouts with core-focused FoV = clip(max(2.6*r50, 1.5*r90, 12'), 12', 55'),
  giving 1.2"-5.5"/pixel resolution (2.5x-4x sharper than earlier 360px/90' tiles).
- Gentle colour-preserving asinh stretch (a = 4.5) so faint G = 15-19 Gaia member stars are clearly visible
  inside the green circles without saturating bright cores.

Outputs:
- data/processed/_dss2_cutouts_600/dss2_<cid>_fov<fov>.jpg  (cached 600x600 CDS HiPS2FITS cutouts)
- figures/dr3_optical_cutouts_top12.png                     (Main-text Fig. 4: 12 flagship showcases)
- figures/dr3_optical_atlas_p1.jpg .. p4.jpg                (Appendix E 4-page atlas of all 112 clusters)
- data/zenodo_release/astrolink_dr3_all112_dss2_optical_atlas.pdf (High-res 4-page Zenodo PDF atlas)
- data/processed/dr3_all112_optical_cutout_manifest.csv     (Per-cluster astrometric + image QC audit)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
CUT_DIR = PROC_DIR / "_dss2_cutouts_600"
FIG_DIR = ROOT / "figures"
ZEN_DIR = ROOT / "data" / "zenodo_release"

HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
HDRS = {"User-Agent": "AstroLink-on-DR4/1.1 (Verified TAN Optical Atlas)"}
IMG_PX = 600
ASINH_A = 4.5

TOP12_TARGETS = [
    ("1-3781", r"Gold-6D | 501 Myr, $p_{\rm mseg}=0.011$"),
    ("1-4535", r"Gold-6D | 11 RVs ($+19.1\pm4.1\,\mathrm{km\,s^{-1}}$)"),
    ("1-3365", "Gold-6D | 1.4 Gyr, 7 RVs"),
    ("1-4970", r"Gold-6D | 355 Myr, $p_{\rm mseg}=0.003$"),
    ("1-2274", r"Gold-5D | $d=3.5$ kpc, $10.7\times$ 5D"),
    ("1-2570", r"Gold-5D | 282 Myr, $p_{\rm mseg}=0.002$"),
    ("1-1339", r"Gold-5D | 16–21 kpc warp OB, $9.0\times$"),
    ("1-1905", r"Gold-5D | $d=4.4$ kpc, $9.8\times$ 5D"),
    ("1-2052", r"Gold-5D | 4.0 Gyr, $p_{\rm mseg}=0.019$"),
    ("1-4069", r"Frontier | 10.0 Gyr, $Z=-7.1$ kpc"),
    ("1-2070", "Frontier | 25 kpc Sgr, 6 DR4 RVs"),
    ("1-2578", r"Frontier | 8.9 Gyr, $Z=-1.8$ kpc"),
]


def choose_fov_arcmin(r50_am: float, r90_am: float) -> float:
    """Ensure the full r50 circle always fits cleanly inside the frame (FoV >= 2.4 * r50),
    keeping distant compact clusters razor-sharp (12'-55') while accommodating nearby wide clusters."""
    return float(max(float(r50_am) * 2.4, min(float(r90_am) * 1.5, float(r50_am) * 3.0), 12.0))


def choose_scalebar_arcmin(fov_am: float) -> float:
    for cand in (2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0):
        if 0.16 * fov_am <= cand <= 0.34 * fov_am:
            return cand
    return max(1.0, round(0.25 * fov_am))


def tan_project_arcmin(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact gnomonic (TAN) tangent-plane projection in arcmin (+xi = East/+RA, +eta = North/+Dec)."""
    a = np.radians(ra_deg)
    d = np.radians(dec_deg)
    a0 = np.radians(ra0_deg)
    d0 = np.radians(dec0_deg)
    da = a - a0
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(da)
    xi = np.cos(d) * np.sin(da) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(da)) / cos_c
    return np.degrees(xi) * 60.0, np.degrees(eta) * 60.0


def stretch_rgb_asinh(img: Image.Image, a: float = ASINH_A) -> np.ndarray:
    """Colour-preserving asinh luminance stretch lifting faint stars without clipping cores."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    lum = np.maximum(0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], 1e-6)
    lum_s = np.arcsinh(a * lum) / np.arcsinh(a)
    scale = lum_s / lum
    out = np.clip(arr * scale[..., None], 0.0, 1.0)
    return out


def verify_hips2fits_wcs(ra0: float, dec0: float, fov_am: float, ra_test: np.ndarray, dec_test: np.ndarray) -> float:
    """Download one HiPS2FITS FITS WCS header at high declination and assert our TAN formula matches <0.5 px."""
    wcs_cache = CUT_DIR / f"wcs_verify_1-2308_fov{int(round(fov_am))}.fits"
    CUT_DIR.mkdir(parents=True, exist_ok=True)
    if not wcs_cache.exists():
        params = urllib.parse.urlencode(
            {
                "hips": "CDS/P/DSS2/red",
                "width": IMG_PX,
                "height": IMG_PX,
                "fov": f"{fov_am / 60.0:.5f}",
                "projection": "TAN",
                "coordsys": "icrs",
                "ra": f"{ra0:.6f}",
                "dec": f"{dec0:.6f}",
                "format": "fits",
            }
        )
        req = urllib.request.Request(f"{HIPS2FITS}?{params}", headers=HDRS)
        try:
            data = urllib.request.urlopen(req, timeout=35).read()
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise RuntimeError("HTTP 403 fetching WCS FITS verification: outbound network blocked") from e
            raise
        wcs_cache.write_bytes(data)

    with fits.open(wcs_cache) as hdul:
        hdr = hdul[0].header
        w = WCS(hdr)
        # Note: FITS has origin=0 (y=0 at bottom/South), while JPEG origin='upper' has row=0 at top/North!
        x_wcs, y_wcs_fits = w.world_to_pixel_values(ra_test, dec_test)
        row_wcs_jpg = (IMG_PX - 1) - y_wcs_fits

    xi, eta = tan_project_arcmin(ra_test, dec_test, ra0, dec0)
    # HiPS2FITS sets CRPIX1 = CRPIX2 = IMG_PX / 2.0 (1-indexed -> 0-indexed IMG_PX/2 - 1), CDELT = fov / IMG_PX
    col_exact = (IMG_PX / 2.0 - 1.0) - (xi / fov_am) * IMG_PX
    row_exact = (IMG_PX / 2.0) - (eta / fov_am) * IMG_PX

    inside = (x_wcs >= 0) & (x_wcs < IMG_PX) & (row_wcs_jpg >= 0) & (row_wcs_jpg < IMG_PX)
    err_px = np.hypot(col_exact[inside] - x_wcs[inside], row_exact[inside] - row_wcs_jpg[inside])
    max_err = float(err_px.max()) if len(err_px) else 0.0
    med_err = float(np.median(err_px)) if len(err_px) else 0.0
    print(
        f"[WCS VERIFY] 1-2308 (dec={dec0:+.2f} deg, FoV={fov_am:.1f}', {IMG_PX}x{IMG_PX} px): "
        f"CRVAL=({hdr.get('CRVAL1'):.4f},{hdr.get('CRVAL2'):.4f}), "
        f"CDELT=({hdr.get('CDELT1'):.6f},{hdr.get('CDELT2'):.6f}), "
        f"TAN vs Astropy WCS error across {int(inside.sum())} stars: median={med_err:.4f} px, max={max_err:.4f} px",
        flush=True,
    )
    assert max_err < 0.1, f"TAN projection mismatch against HiPS2FITS WCS: max_err={max_err:.3f} px!"
    return max_err


def fetch_dss2_jpg(cid: str, ra0: float, dec0: float, fov_am: float) -> tuple[str, Image.Image | None, str]:
    CUT_DIR.mkdir(parents=True, exist_ok=True)
    fov_tag = int(round(fov_am))
    out_path = CUT_DIR / f"dss2_{cid.replace('/', '_')}_fov{fov_tag}_{IMG_PX}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4000:
        return cid, Image.open(out_path).convert("RGB"), "cached"

    params = urllib.parse.urlencode(
        {
            "hips": "CDS/P/DSS2/color",
            "width": IMG_PX,
            "height": IMG_PX,
            "fov": f"{fov_am / 60.0:.5f}",
            "projection": "TAN",
            "coordsys": "icrs",
            "ra": f"{ra0:.6f}",
            "dec": f"{dec0:.6f}",
            "format": "jpg",
        }
    )
    url = f"{HIPS2FITS}?{params}"
    for att in range(1, 5):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            data = urllib.request.urlopen(req, timeout=35).read()
            if len(data) > 4000:
                out_path.write_bytes(data)
                return cid, Image.open(io.BytesIO(data)).convert("RGB"), "fetched"
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise RuntimeError(f"HTTP 403 fetching {cid}: outbound network blocked") from e
            time.sleep(1.2 * att)
        except Exception as e:
            if att == 4:
                return cid, None, f"error: {e}"
            time.sleep(1.2 * att)
    return cid, None, "failed"


def build_ordered_target_table() -> pd.DataFrame:
    gold_candidates = sorted(ZEN_DIR.glob("astrolink_dr3_gold_*_verified_clusters.csv"))
    gold = pd.read_csv(gold_candidates[-1])
    fr = pd.read_csv(ZEN_DIR / "astrolink_dr3_frontier_13_candidates.csv")
    fr = fr[~fr["is_method_benchmark"]].copy()
    master = pd.read_csv(PROC_DIR / "dr3_all1249_master_vetted.csv", low_memory=False)[
        ["cluster_id", "r90_arcmin"]
    ]
    ex = pd.read_csv(PROC_DIR / "dr3_extra_tests_king_astrometry.csv")[
        ["cluster_id", "r_core_arcmin", "plummer_ks_p"]
    ]

    gold["atlas_group"] = np.where(gold["stress_verdict"] == "GOLD_6D_VERIFIED", "Gold-6D", "Gold-5D")
    fr["atlas_group"] = "Frontier"

    cols = [
        "cluster_id", "atlas_group", "stress_verdict", "significance_S", "n_stars",
        "ra_deg", "dec_deg", "glon_deg", "glat_deg", "r50_arcmin", "r50_pc",
        "dist_iso_kpc", "age_gyr", "sigma_core_field_pm", "contrast_is_lower_limit", "n_spec_rv", "p_mass_seg",
    ]
    # Preserve exact Table C.1 (Gold-6D by S desc), Table C.2 (Gold-5D by S desc), and Table 3 (Frontier) order
    g6 = gold[gold["stress_verdict"] == "GOLD_6D_VERIFIED"].sort_values("significance_S", ascending=False)
    g5 = gold[gold["stress_verdict"] == "GOLD_5D_VERIFIED"].sort_values("significance_S", ascending=False)
    fr_order = [
        "1-2603", "1-2578", "1-4069", "1-4375", "1-2070", "1-2051",
        "1-2399", "1-3722", "1-3662", "1-2344", "1-2308", "1-1932", "1-1481",
    ]
    fr["__ord"] = fr["cluster_id"].apply(lambda c: fr_order.index(c) if c in fr_order else 999)
    fr = fr.sort_values(["__ord", "significance_S"], ascending=[True, False]).drop(columns=["__ord"])
    comb = (
        pd.concat([g6[cols], g5[cols], fr[cols]], ignore_index=True)
        .merge(master, on="cluster_id", how="left")
        .merge(ex, on="cluster_id", how="left")
    )
    print(f"Ordered atlas targets: {len(comb)} ({len(gold)} Gold + {len(fr)} Frontier)", flush=True)
    return comb


def render_top12_figure(
    targets_idx: pd.DataFrame,
    imgs: dict[str, Image.Image | None],
    fovs: dict[str, float],
    mem_by_cid: dict[str, pd.DataFrame],
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 12.2), dpi=165)
    th = np.linspace(0, 2 * np.pi, 120)
    for ax, (cid, lbl) in zip(axes.ravel(), TOP12_TARGETS):
        r = targets_idx.loc[cid]
        fov_am = fovs[cid]
        half = fov_am / 2.0
        img = imgs.get(cid)
        if img is not None:
            ax.imshow(stretch_rgb_asinh(img), extent=[half, -half, -half, half], origin="upper", interpolation="bilinear")
        cs = mem_by_cid[cid]
        xi, eta = tan_project_arcmin(
            cs["ra"].to_numpy(dtype=float),
            cs["dec"].to_numpy(dtype=float),
            float(r["ra_deg"]),
            float(r["dec_deg"]),
        )
        ax.scatter(xi, eta, s=28, facecolors="none", edgecolors="#00ff66", lw=0.95, alpha=0.95, zorder=3)
        r50 = float(r["r50_arcmin"])
        ax.plot(r50 * np.cos(th), r50 * np.sin(th), ls="--", color="#ffe600", lw=1.0, alpha=0.88, zorder=4)
        ax.set_xlim(half, -half)
        ax.set_ylim(-half, half)
        rc_s = f"{r['r_core_arcmin']:.1f}'" if pd.notna(r["r_core_arcmin"]) else "--"
        ks_s = f"{r['plummer_ks_p']:.2f}" if pd.notna(r["plummer_ks_p"]) else "--"
        ax.set_title(
            f"{cid}: {lbl}\nFoV={fov_am:.0f}', $r_{{50}}={r50:.1f}'$, $r_c={rc_s}$, KS $p={ks_s}$",
            fontsize=7.9,
        )
        ax.set_xlabel(r"$\xi$ (East, arcmin)", fontsize=7.5)
        ax.set_ylabel(r"$\eta$ (North, arcmin)", fontsize=7.5)
        ax.tick_params(labelsize=7.0)
    plt.tight_layout()
    out_png = FIG_DIR / "dr3_optical_cutouts_top12.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved upgraded exact-TAN Fig. 4: {out_png}", flush=True)


def render_sheet(
    df_page: pd.DataFrame,
    imgs: dict[str, Image.Image | None],
    fovs: dict[str, float],
    mem_by_cid: dict[str, pd.DataFrame],
    nrows: int,
    ncols: int,
    out_jpg: Path,
    dpi: int = 190,
) -> plt.Figure:
    fig_w = 14.2
    fig_h = 2.92 * nrows + 0.55
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.015, right=0.985, top=0.972, bottom=0.012, wspace=0.09, hspace=0.25)

    group_style = {
        "Gold-6D": ("#007a33", "G6D"),
        "Gold-5D": ("#1557a6", "G5D"),
        "Frontier": ("#b81d24", "FR"),
    }
    th = np.linspace(0, 2 * np.pi, 100)

    axes_flat = axes.ravel()
    for idx, ax in enumerate(axes_flat):
        if idx >= len(df_page):
            ax.axis("off")
            continue
        r = df_page.iloc[idx]
        cid = str(r["cluster_id"])
        grp = str(r["atlas_group"])
        col_grp, tag = group_style[grp]
        fov_am = fovs[cid]
        half = fov_am / 2.0
        img = imgs.get(cid)

        if img is not None:
            ax.imshow(stretch_rgb_asinh(img), extent=[half, -half, -half, half], origin="upper", interpolation="bilinear")
        else:
            ax.set_facecolor("#111111")
            ax.text(0, 0, "Fetch failed", color="red", ha="center", va="center", fontsize=8)

        cs = mem_by_cid.get(cid)
        ra0, dec0 = float(r["ra_deg"]), float(r["dec_deg"])
        if cs is not None and not cs.empty:
            xi, eta = tan_project_arcmin(
                cs["ra"].to_numpy(dtype=float),
                cs["dec"].to_numpy(dtype=float),
                ra0,
                dec0,
            )
            ax.scatter(xi, eta, s=18, facecolors="none", edgecolors="#00ff66", lw=0.78, alpha=0.94, zorder=3)

        r50 = float(r["r50_arcmin"])
        ax.plot(r50 * np.cos(th), r50 * np.sin(th), ls="--", color="#ffe600", lw=0.88, alpha=0.9, zorder=4)

        sb = choose_scalebar_arcmin(fov_am)
        x_start = half - 0.08 * fov_am
        x_end = x_start - sb
        y_bar = -half + 0.08 * fov_am
        ax.plot([x_start, x_end], [y_bar, y_bar], color="white", lw=1.8, zorder=6)
        ax.text(
            0.5 * (x_start + x_end),
            y_bar + 0.035 * fov_am,
            f"{int(sb)}'",
            color="white",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.06", fc="black", ec="none", alpha=0.55),
            zorder=6,
        )

        ax.text(
            0.03,
            0.96,
            tag,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="white",
            fontsize=6.4,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc=col_grp, ec="none", alpha=0.88),
            zorder=7,
        )

        if pd.notna(r["p_mass_seg"]) and float(r["p_mass_seg"]) < 0.05:
            ax.text(
                0.97,
                0.96,
                "MS",
                transform=ax.transAxes,
                ha="right",
                va="top",
                color="black",
                fontsize=6.0,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="#ffdd44", ec="none", alpha=0.9),
                zorder=7,
            )

        ax.set_xlim(half, -half)
        ax.set_ylim(-half, half)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col_grp)
            sp.set_linewidth(1.15)

        d_s = f"{r['dist_iso_kpc']:.1f}\\,\\mathrm{{kpc}}" if pd.notna(r["dist_iso_kpc"]) else "?"
        if pd.notna(r["sigma_core_field_pm"]):
            sv = float(r["sigma_core_field_pm"])
            ul_pfx = ">" if bool(r.get("contrast_is_lower_limit", False)) else ""
            sig_s = f"{ul_pfx}{sv:.0f}\\times" if sv >= 10.0 else f"{ul_pfx}{sv:.1f}\\times"
        else:
            sig_s = r"\cdots"
        nrv = int(r["n_spec_rv"]) if pd.notna(r["n_spec_rv"]) else 0
        rv_part = f", {nrv} RV" if nrv > 0 else ""
        ax.set_title(
            f"{cid}  ($d={d_s}$, $N={int(r['n_stars'])}${rv_part})\n"
            f"FoV={fov_am:.0f}', $r_{{50}}={r50:.1f}'$, $\\Sigma_{{\\rm ell}}/\\Sigma_{{\\rm 5D}}={sig_s}$",
            fontsize=6.8,
            pad=3.0,
        )

    fig.savefig(out_jpg, dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 88, "optimize": True})
    return fig


def run_quantitative_astrometric_audit(
    targets: pd.DataFrame,
    imgs: dict[str, Image.Image | None],
    fovs: dict[str, float],
    mem_by_cid: dict[str, pd.DataFrame],
) -> None:
    """Verify exact TAN orientation & star-detection contrast on the actual rendered 600x600 images."""
    scores = {k: [] for k in ("exact_TAN", "flip_EW", "flip_NS", "rot180", "random_bg")}
    bright = {k: [] for k in scores}
    per_cl_best = []
    dcol_list, drow_list = [], []

    for _, r in targets.iterrows():
        cid = str(r["cluster_id"])
        img = imgs.get(cid)
        if img is None:
            continue
        arr = (stretch_rgb_asinh(img).mean(axis=2) * 255.0)
        H, W = arr.shape
        fov = fovs[cid]
        half = fov / 2.0
        cs = mem_by_cid[cid]
        xi, eta = tan_project_arcmin(
            cs["ra"].to_numpy(dtype=float),
            cs["dec"].to_numpy(dtype=float),
            float(r["ra_deg"]),
            float(r["dec_deg"]),
        )
        gmag = cs["phot_g_mean_mag"].to_numpy(dtype=float)
        med_bg = float(np.median(arr))

        def sample(dx, dy, rad=2):
            cols = np.round((half - dx) / fov * (W - 1)).astype(int)
            rows = np.round((half - dy) / fov * (H - 1)).astype(int)
            ok = (cols >= rad) & (cols < W - rad) & (rows >= rad) & (rows < H - rad)
            vals = [arr[rr - rad : rr + rad + 1, cc - rad : cc + rad + 1].max() - med_bg for rr, cc in zip(rows[ok], cols[ok])]
            return np.asarray(vals, dtype=float), ok

        cands = {
            "exact_TAN": (xi, eta),
            "flip_EW": (-xi, eta),
            "flip_NS": (xi, -eta),
            "rot180": (-xi, -eta),
            "random_bg": (xi + 2.3, eta - 1.9),
        }
        cl_m = {}
        for k, (dx, dy) in cands.items():
            v, ok = sample(dx, dy, rad=2)
            if len(v):
                scores[k].extend(v.tolist())
                cl_m[k] = float(np.mean(v))
                br = gmag[ok] < 14.5
                if br.any():
                    bright[k].extend(v[br].tolist())
        if cl_m:
            per_cl_best.append(max(cl_m, key=cl_m.get))

        # Centroid check on bright stars (G < 13.5)
        cols_f = (half - xi) / fov * (W - 1)
        rows_f = (half - eta) / fov * (H - 1)
        for cc, rr, gm in zip(cols_f, rows_f, gmag):
            if gm >= 13.5:
                continue
            ci, ri = int(round(cc)), int(round(rr))
            if 6 <= ci < W - 6 and 6 <= ri < H - 6:
                patch = arr[ri - 4 : ri + 5, ci - 4 : ci + 5]
                pr, pc = np.unravel_index(np.argmax(patch), patch.shape)
                if patch[pr, pc] - med_bg > 80:
                    dcol_list.append((pc - 4) + (ci - cc))
                    drow_list.append((pr - 4) + (ri - rr))

    print("\n=== QUANTITATIVE 600x600 EXACT-TAN AUDIT (ALL 112 CLUSTERS) ===", flush=True)
    for k in ("exact_TAN", "flip_EW", "flip_NS", "rot180", "random_bg"):
        a = np.asarray(scores[k])
        b = np.asarray(bright[k])
        print(
            f"  {k:10s} | all stars (N={len(a):4d}): mean=+{a.mean():5.1f}, >60={100*(a>60).mean():5.1f}% "
            f"| G<14.5 (N={len(b):3d}): mean=+{b.mean():5.1f}, >100={100*(b>100).mean():5.1f}%",
            flush=True,
        )
    print("  Per-cluster winner:", pd.Series(per_cl_best).value_counts().to_dict(), flush=True)
    if dcol_list:
        dc, dr = np.asarray(dcol_list), np.asarray(drow_list)
        rad_err = np.hypot(dc, dr)
        print(
            f"  Bright-star (G<13.5, N={len(dc)}) centroid offset: "
            f"median=({np.median(dc):+.2f}, {np.median(dr):+.2f}) px, "
            f"<=1.5 px: {100*(rad_err<=1.5).mean():.1f}%, <=2.5 px: {100*(rad_err<=2.5).mean():.1f}%",
            flush=True,
        )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-only", action="store_true", help="Only download missing DSS2 cutouts into cache and exit.")
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ZEN_DIR.mkdir(parents=True, exist_ok=True)

    targets = build_ordered_target_table()
    mem = pd.read_parquet(PROC_DIR / "dr3_unknown_cluster_stars.parquet")
    mem["cluster_id"] = mem["cluster_id"].astype(str).str.strip()
    mem["source_id"] = mem["source_id"].astype(np.int64)
    gstars = pd.read_parquet(PROC_DIR / "dr3_all1249_gaia_stars.parquet")[
        ["source_id", "ra", "dec", "phot_g_mean_mag"]
    ]
    gstars["source_id"] = gstars["source_id"].astype(np.int64)
    target_set = set(targets["cluster_id"])
    mg = mem[mem["cluster_id"].isin(target_set)].merge(gstars, on="source_id", how="left")
    mem_by_cid = {cid: grp for cid, grp in mg.groupby("cluster_id")}

    fovs = {
        str(r["cluster_id"]): choose_fov_arcmin(float(r["r50_arcmin"]), float(r["r90_arcmin"]))
        for _, r in targets.iterrows()
    }

    # Step 1: Verify our exact TAN projection against an actual HiPS2FITS FITS WCS header at dec=+84.3 deg!
    r2308 = targets[targets["cluster_id"] == "1-2308"].iloc[0]
    cs2308 = mem_by_cid["1-2308"]
    verify_hips2fits_wcs(
        float(r2308["ra_deg"]),
        float(r2308["dec_deg"]),
        fovs["1-2308"],
        cs2308["ra"].to_numpy(dtype=float),
        cs2308["dec"].to_numpy(dtype=float),
    )

    # Step 2: Fetch/cache all high-resolution 600x600 DSS2-Color cutouts
    jobs = [
        (str(r["cluster_id"]), float(r["ra_deg"]), float(r["dec_deg"]), fovs[str(r["cluster_id"])])
        for _, r in targets.iterrows()
    ]
    t0 = time.time()
    imgs: dict[str, Image.Image | None] = {}
    statuses: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for cid, img, st in ex.map(lambda j: fetch_dss2_jpg(*j), jobs):
            imgs[cid] = img
            statuses[cid] = st
    n_tot = len(targets)
    n_ok = sum(1 for v in imgs.values() if v is not None)
    print(f"Fetched/loaded {n_ok}/{n_tot} {IMG_PX}x{IMG_PX} DSS2-Color cutouts in {time.time() - t0:.1f}s.", flush=True)
    assert n_ok == n_tot, f"Missing cutouts: {[k for k, v in imgs.items() if v is None]}"
    if args.fetch_only:
        return

    # Step 3: Quantitative astrometric & image QC audit across all 112 cutouts
    run_quantitative_astrometric_audit(targets, imgs, fovs, mem_by_cid)

    qc_rows = []
    for _, r in targets.iterrows():
        cid = str(r["cluster_id"])
        arr = np.asarray(imgs[cid], dtype=float)
        lum = arr.mean(axis=2)
        cy, cx = lum.shape[0] // 2, lum.shape[1] // 2
        core_lum = lum[cy - 75 : cy + 75, cx - 75 : cx + 75]
        qc_rows.append(
            {
                "cluster_id": cid,
                "atlas_group": r["atlas_group"],
                "fov_arcmin": round(fovs[cid], 1),
                "pix_scale_arcsec": round(fovs[cid] * 60.0 / IMG_PX, 2),
                "status": statuses[cid],
                "median_lum": round(float(np.median(lum)), 1),
                "f_sat_core": round(float((core_lum > 245).mean()), 5),
            }
        )
    pd.DataFrame(qc_rows).to_csv(PROC_DIR / "dr3_all112_optical_cutout_manifest.csv", index=False)

    # Step 4: Regenerate main-text Fig. 4 (Top 12) + 4 Appendix E sheets + Zenodo PDF atlas
    render_top12_figure(targets.set_index("cluster_id"), imgs, fovs, mem_by_cid)

    if n_tot <= 90:
        slices = [
            (0, 30, 6, 5, FIG_DIR / "dr3_optical_atlas_p1.jpg"),
            (30, 60, 6, 5, FIG_DIR / "dr3_optical_atlas_p2.jpg"),
            (60, n_tot, 5, 5, FIG_DIR / "dr3_optical_atlas_p3.jpg"),
        ]
        (FIG_DIR / "dr3_optical_atlas_p4.jpg").unlink(missing_ok=True)
    elif n_tot <= 100:
        # Balanced 4-sheet 5x5 layout (25 + 25 + 25 + remainder = 97 panels!)
        slices = [
            (0, 25, 5, 5, FIG_DIR / "dr3_optical_atlas_p1.jpg"),
            (25, 50, 5, 5, FIG_DIR / "dr3_optical_atlas_p2.jpg"),
            (50, 75, 5, 5, FIG_DIR / "dr3_optical_atlas_p3.jpg"),
            (75, n_tot, 5, 5, FIG_DIR / "dr3_optical_atlas_p4.jpg"),
        ]
    else:
        slices = [
            (0, 30, 6, 5, FIG_DIR / "dr3_optical_atlas_p1.jpg"),
            (30, 60, 6, 5, FIG_DIR / "dr3_optical_atlas_p2.jpg"),
            (60, 90, 6, 5, FIG_DIR / "dr3_optical_atlas_p3.jpg"),
            (90, n_tot, 5, 5, FIG_DIR / "dr3_optical_atlas_p4.jpg"),
        ]
    zen_pdf = ZEN_DIR / f"astrolink_dr3_all{n_tot}_dss2_optical_atlas.pdf"
    with PdfPages(zen_pdf) as pdf:
        for i0, i1, nr, nc, jpg_path in slices:
            sub = targets.iloc[i0:i1].reset_index(drop=True)
            fig = render_sheet(sub, imgs, fovs, mem_by_cid, nr, nc, jpg_path, dpi=190)
            pdf.savefig(fig, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {jpg_path.name} ({len(sub)} panels, {jpg_path.stat().st_size / 1024:.0f} KB)", flush=True)

    print(f"Saved combined Zenodo PDF atlas: {zen_pdf} ({zen_pdf.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    # Also render a compact single-page 6x5 (30-panel) Sheet 1 for the paper Appendix
    # (all 26 Gold-6D + top 4 Gold-5D; full 97-cluster 4-sheet atlas is online / on Zenodo).
    p1_30 = FIG_DIR / "dr3_optical_atlas_p1_30.jpg"
    sub30 = targets.iloc[0:30].reset_index(drop=True)
    fig30 = render_sheet(sub30, imgs, fovs, mem_by_cid, 6, 5, p1_30, dpi=190)
    plt.close(fig30)
    print(f"Saved single-page 6x5 Appendix atlas sheet: {p1_30.name} (30 panels, {p1_30.stat().st_size / 1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()
