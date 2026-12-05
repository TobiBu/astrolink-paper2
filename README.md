# The Hierarchical Structure of the Milky Way II

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24863117-blue)](https://doi.org/10.5281/zenodo.24863117)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reproducible analysis, cross-matching, validation, orbit-integration, plotting, and table-generation pipeline for:

> **The hierarchical structure of the Milky Way. II. New star clusters and halo candidates confirmed with *Gaia* DR4**  
> Tobias Buck & William H. Oliver (2026), submitted to *Astronomy & Astrophysics*

Built directly on Paper I ([Oliver & Buck 2026](https://arxiv.org/abs/2611.10548); Zenodo dataset [`10.5281/zenodo.23114479`](https://zenodo.org/records/23114479)), this repository reproduces the complete astrophysical classification of all **1,409** uncatalogued *Gaia* DR3 `AstroLink` structures (127,420 memberships across 120,819 unique `int64` stars), uniform Track A / Track B validation across all 438 isolated Tier 1 candidates (selecting 84 strictly unmatched DR3 Gold candidates and 13 Frontier candidates), $\pm 1\,\mathrm{Gyr}$ 6D Milky Way orbit integrations in `galax`, and blind *Gaia* DR4 astrometric & RVS verification (confirming 68 of 70 bright $G_{\rm med} < 18.6$ Gold candidates, including 37 in 6D, plus 30 of 31 Appendix D boundary systems cold in DR4 proper motion, and exposing a sharp faint-end proper-motion noise-truncation horizon at $G_{\rm med} \approx 18.6$).

---

## Companion Digital Data Release (Zenodo)

All derived catalogues (FITS, CSV, Parquet), exact 64-bit integer *Gaia* DR3 member-star tables, *Gaia* DR4 verification tables, and the 4-page high-resolution DSS2-Color optical cutout atlas are archived on Zenodo:

* **DOI:** [`10.5281/zenodo.24863117`](https://doi.org/10.5281/zenodo.24863117)
* **Column schema & units:** see [SCHEMA.md](SCHEMA.md)

### Quick-Start Python Example

```python
from astropy.table import Table
import pandas as pd

# Load all 84 Track A DR3 Gold candidates (68 Gaia DR4-confirmed star clusters)
gold = Table.read("astrolink_dr3_gold_84_verified_clusters.fits").to_pandas()

# Load targeted Gaia DR4 verification metrics & verdicts (97 Gold + Frontier systems)
dr4 = Table.read("astrolink_dr4_targeted_confirmation_97_clusters.fits").to_pandas()

# Load exact 64-bit signed integer Gaia DR3 member stars (NEVER cast source_id to float64!)
members = pd.read_parquet("astrolink_dr3_unknowns_127420_member_stars.parquet")
c1_3781 = members[members["cluster_id"] == "1-3781"]
```

---

## Installation

Python $\ge 3.11$ is recommended:

```bash
git clone https://github.com/TobiBu/astrolink-paper2.git
cd astrolink-paper2
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For 6D Galactic orbit integration (`src/23_galactic_orbits_galax.py`, `src/34_dr4_unlocked_orbits.py`, `src/36_extended_and_sso_showcase.py`), install the optional dynamics dependencies:

```bash
pip install -e ".[orbits]"
```

---

## Reproducing Paper II End-to-End

All scripts are numbered in pipeline order under `src/` and preserve exact 64-bit signed integer (`int64`) *Gaia* `source_id` keys throughout. Intermediate outputs are cached under `data/processed/` so every stage is resumable.

### Stage 1 — Parent Sample, Multi-Survey Cross-Matching & Isochrones
1. `python src/01_download_and_audit_dr3.py` — Downloads Paper I Zenodo catalogues (`10.5281/zenodo.23114479`) and reconstructs hierarchical memberships for all 1,409 strict unknown clusters.
2. `python src/02_crossmatch_shboost.py` — Stream-joins member `source_id`s against SHBoost 2024 Parquet splits on AIP S3 (`10.17876/data/2024_3`) via DuckDB `httpfs`.
3. `python src/03_build_vetting_table.py` — Merges hierarchical ancestry and SHBoost stellar parameters.
4. `python src/17_bulk_gaia_dr3_all1249.py` — Fetches *Gaia* DR3 astrometry, photometry, DSC probabilities, GSP-Phot extinctions, RVS, and GSP-Spec/FLAME parameters via ESA TAP.
5. `python src/18_bulk_spec_and_catalogs_all1249.py` — Cross-matches against DESI DR1, GALAH DR3/DR4, APOGEE DR17, LAMOST DR7, and legacy centroid compilations (SIMBAD, MWSC, Bica+19).
6. `python src/18c_availability_aware_crossmatch.py` — Runs Paper I's exact star-level availability-aware cross-matching across Theia KC19, Theia KCS20, CG20, and CG22.
7. `python src/19_all1249_isochrones_and_classification.py` — Fits MIST v1.2 isochrones, produces the 6-tier / 12-class physical census, and generates **Fig. 1**.
8. `python src/31_refit_clean_mist_ages.py` — Continuous `phase >= 0` MIST v1.2 refit (cosmologically capped at $12.6\,\mathrm{Gyr}$) with profiled age-uncertainty flags.

### Stage 2 — Uniform Track A / Track B Validation & 6D Orbits
9. `python src/29b_exact_untruncated_5d_contrast.py` — Computes exact untruncated *Gaia* DR3 morphology-adaptive elliptical 5D local contrasts ($G \le G_{75}$), transverse flanking sectors, and Li & Ma (1983) significances across all 448 + 15 tested systems.
10. `python src/29_stress_test_all407_tier1.py` — Runs the full validation suite (300-draw local CMD permutations, parallax-matched dust-window null tests, 2D truncated Plummer fits, Mann–Whitney $U$ radial mass segregation, blending checks) and generates **Fig. 3**.
11. `python src/23_galactic_orbits_galax.py` — Integrates $\pm 1\,\mathrm{Gyr}$ 6D Milky Way orbits ($200\times$ Monte Carlo) in `galax` (`MilkyWayPotential2022`) and generates **Fig. 5**.

### Stage 3 — Targeted *Gaia* DR4 Verification, Figures & Tables
12. `python src/26_gaia_dr4_targeted_confirm.py` — Cross-matches all 2,474 Gold + Frontier member stars against ESA *Gaia* DR4 (`Dr3Neighbourhood`, `GaiaSource`, `ApRvs`, `NssMultiplicity`) and generates **Fig. 9** (use `--from-cache` to replot from local Parquet).
13. `python src/34_dr4_unlocked_orbits.py` — Integrates DR4-unlocked 6D `galax` orbits for the 11 newly 6D-confirmed Gold-5D clusters and `1-2070` (**Table 4**).
14. `python src/28_update_fig2_and_mass_functions.py` — Generates global spectroscopic validation (**Fig. 2**) and SHBoost cluster/stellar mass functions (**Fig. B.1**).
15. `python src/30_all112_optical_cutouts_atlas.py` — Fetches DSS2-Color cutouts via CDS `hips2fits` in exact gnomonic (`TAN`) projection and builds **Fig. 4** and the 4-page **Appendix E Optical Atlas** (**Figs. E.1–E.4**).
16. `python src/32_regenerate_dossiers_fig6_fig7.py` — Generates Gold-6D (**Fig. 6**) and Frontier (**Fig. 7**) sky/VPD/CMD dossiers.
17. `python src/35_appendix_sso_and_extended.py` — Audits the 15 single-star catalogue-overlap clusters (**Table D.1**) and 16 notable extended/elongated Track B structures (**Table D.2**) against *Gaia* DR4.
18. `python src/36_extended_and_sso_showcase.py` — Generates the extended & boundary showcase (**Fig. 8**) and their DR4 6D orbits.
19. `python src/25_build_zenodo_release.py` — Packages the checksummed Zenodo digital data release (`FITS`, `CSV`, `Parquet`, `SHA256SUMS.txt`).
20. `python src/24_generate_latex_tables.py` — Regenerates LaTeX Tables 1–3, C.1, C.2, and F.1.
21. `python src/27_fetch_verified_bibtex.py` — Fetches authoritative BibTeX entries verbatim from ADS/DOI/arXiv.
22. `python src/33_build_submission_tarball.py` — Builds the self-contained A&A / arXiv LaTeX submission tarball.

---

## Citation

If you use this code or the companion Zenodo catalogue, please cite Paper II (Buck & Oliver 2026) together with Paper I (Oliver & Buck 2026, `arXiv:2611.10548`) and the Zenodo dataset (`10.5281/zenodo.24863117`). See [CITATION.cff](CITATION.cff).

## Acknowledgements

T.B. is funded by the Carl-Zeiss-Stiftung through the NEXUS program. This work is supported by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) — 573580088.
