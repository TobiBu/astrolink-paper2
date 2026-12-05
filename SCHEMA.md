# Column Schema & Units

## Cluster Catalogues (`master_1409`, `gold_84`, `frontier_13`)

| Column | Unit | Description |
| :--- | :--- | :--- |
| `cluster_id` | --- | Hierarchical AstroLink DR3 cluster identifier (Paper I) |
| `significance_S` | sigma | AstroLink detection significance S in Gaussian sigma |
| `discovery_tier` | --- | Top-level 6-way classification across all 1,409 unknowns |
| `master_class` | --- | Fine-grained physical sub-classification |
| `stress_verdict` | --- | Track A validation outcome (GOLD_6D_VERIFIED, GOLD_5D_VERIFIED, FRONTIER_HIGH_VALUE, etc.) |
| `in_gold_verified` | --- | True for all 84 Track A DR3 Gold candidates (26 Gold-6D + 58 Gold-5D; 68 DR4-confirmed) |
| `in_frontier_13` | --- | True for all 13 Track B Frontier high-reward discoveries |
| `is_method_benchmark` | --- | True for methodological benchmarks (1-450 Perseus wave, 1-705 dust window) |
| `n_stars` | --- | Total hierarchical member count (including descendant sub-clusters) |
| `ra_deg` | deg | Median Gaia DR3 Right Ascension (ICRS) |
| `dec_deg` | deg | Median Gaia DR3 Declination (ICRS) |
| `glon_deg` | deg | Median Galactic longitude l |
| `glat_deg` | deg | Median Galactic latitude b |
| `r50_arcmin` | arcmin | Angular half-number radius |
| `r50_pc` | pc | Physical half-number radius at d_iso |
| `r_core_pc` | pc | 2D truncated Plummer MLE core radius |
| `plummer_ks_p` | --- | 1-sample KS p-value against best-fit 2D Plummer radial profile |
| `dist_iso_kpc` | kpc | MIST v1.2 isochrone heliocentric distance |
| `rg_iso_kpc` | kpc | Galactocentric cylindrical radius R_G at d_iso (R_sun = 8.178 kpc) |
| `zg_iso_kpc` | kpc | Galactocentric vertical height Z_G at d_iso (Z_sun = 0.0208 kpc) |
| `age_gyr` | Gyr | Best-fit continuous phase>=0 MIST v1.2 isochrone age (cosmologically capped at 12.6 Gyr) |
| `age_lo_gyr` | --- | Lower bound of profiled plausible MIST age interval |
| `age_hi_gyr` | --- | Upper bound of profiled plausible MIST age interval |
| `age_flag` | --- | Age constraint flag (constrained, old_grid_bound, or ms_unconstrained) |
| `feh_iso` | dex | Best-fit MIST v1.2 metallicity [Fe/H] (anchored to spectroscopic [Fe/H] where available) |
| `av_iso` | mag | Best-fit MIST v1.2 V-band extinction A_V |
| `cmd_resid_mag` | mag | Median orthogonal CMD color residual Delta_c relative to best-fit MIST isochrone |
| `p_cmd_perm` | --- | 300x local-field CMD permutation p-value (min 1/301 = 0.0033) |
| `sigma_core_field_pm` | --- | Conservative exact untruncated Gaia DR3 elliptical 5D local member-only surface-density contrast (G <= G_75; Gehrels 1-sigma lower limit if k_bg=0) |
| `contrast_is_lower_limit` | --- | True when exact untruncated control annulus contains k_bg = 0 5D field stars (Gehrels lambda_UL=1.841 lower limit) |
| `z_lima_5d` | --- | Signed Li & Ma (1983) on/off Poisson significance from total on-region counts N_on (sigma) |
| `delta_ag_dust` | mag | Parallax-matched extinction offset Delta A_G = A_G(cluster) - A_G(annulus); negative flags dust windows |
| `p_mass_seg` | --- | 1-sided Mann-Whitney U p-value for 2D radial mass segregation (brighter vs fainter half) |
| `astrometry_clean` | --- | True if median visibility_periods >= 11, excess_noise <= 0.5 mas, ipd_harmonic <= 0.10, RUWE <= 1.25 |
| `n_spec_rv` | --- | Total unique members with spectroscopic radial velocity (Gaia RVS + GALAH + DESI + APOGEE + LAMOST) |
| `spec_rv_med` | km / s | Median spectroscopic heliocentric radial velocity |
| `spec_rv_mad` | km / s | 1.4826 * MAD spectroscopic RV dispersion |
| `r_peri_kpc` | kpc | Pericentric distance from +/-1 Gyr galax MilkyWayPotential2022 orbit integration (200x MC) |
| `r_apo_kpc` | kpc | Apocentric distance from galax MilkyWayPotential2022 orbit integration |
| `ecc` | --- | Orbital eccentricity (r_apo - r_peri) / (r_apo + r_peri) |
| `z_max_kpc` | kpc | Maximum vertical excursion |Z|_max along +/-1 Gyr orbit |
| `E_1e5_km2s2` | 1e5 km2 / s2 | Specific total orbital energy in 10^5 km^2 s^-2 |
| `L_Z_pro_kpckms` | kpc km / s | Prograde-positive vertical angular momentum L_Z |
| `dyn_population` | --- | Dynamical population assignment (Thin Disk, Outer Thin Disk, Thick Disk / Transition, Halo / Inner-Halo) |
