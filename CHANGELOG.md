# Changelog

## v2.0 — December 2026 (manuscript revision R1)

### Fixed
- `scripts/reduce_month.py`: SSRD de-accumulation now follows the ERA5-Land convention (01 UTC = first accumulated hour; 00 UTC = previous 24 h). The former version grouped by UTC day and produced an aberrant shortwave flux at 00 UTC (01:00 CET / 02:00 CEST). This hour lies outside the 06:00–23:00 analysis window, so **none of the published counts, trends or figures change**. `compute_s3_solar_sensitivity.py` already used the correct convention.

### Added (`revision_jort/`)
- Annual 1991–2025 series of H_fav,day for France and the Mediterranean domain at all thresholds (Figure S7).
- Trends for the 17:00–21:00 and 06:00–09:00 slots; high-exposure percentile sensitivity (75th/80th/90th, Table S2); Figure 2 differences converted to days per month.
- Day length, civil twilight, sunset and solar noon by latitude and city (Table S1).
- MJJAS warming trends (mean T2m, mean daily Tmax, mean daily maximum WBGT) for France and the Mediterranean domain.
- WBGT at 04:00–05:00 local time; absolute trends of H_fav,day, H_fav,dark and LD for the 06–23 h and 04–23 h windows (Table S3).
- France land mask on the 0.1° grid (`mask_france_0p1.nc`).

### Changed
- `scripts/make_paper_figures.py`: larger fonts; solar-curve legend (Fig. 2); region abbreviations, country names and 200 km scale bar (Fig. 3); every lit/unlit partition labelled, including segments below 6% and regions at 0% (Fig. 5) or below 4% (Fig. 6c); English activity labels (“Football (soccer)”, “Pétanque (boules)”).
- Repository restructured: scripts in `scripts/`, `Snakefile` and `environment.yml` added. Files from v1.0 replaced: `wbgt_core.py` → `scripts/physics.py` + `scripts/solar.py`; `compute_s3_solar_sensitivity_v2.py` → `scripts/compute_s3_solar_sensitivity.py`; `make_paper_figures_final_v4.py` → `scripts/make_paper_figures.py`.
- Title aligned with the revised manuscript.

## v1.0 — 2026 (initial submission)
