# R1 revision analyses (JORTOUR-D-26-00795)

Scripts added for the first revision. All read the products of the main pipeline (`annual/`, `trends/`, `cross_dataEs/`, `hour_decade/`) or the hourly ERA5-Land monthly files.

| Script | Output | Used in |
|---|---|---|
| `revision_analyses.py` | `A_annual_series_Hfavday.csv`, `FigureS7_annual_series.png`; `B_*` slot trends; `C_high_exposure_percentile_sensitivity.csv`; `D_fig2_*`; `report.json` | Section 3.1, Fig. S7, Table S2 |
| `astronomy_latitude.py` | `E_daylength_by_latitude.csv`, `E_cities_solar_times_CEST.csv` | Table S1, Section 4.7 |
| `compute_warming_trend.py` | `F_warming_series_MJJAS.csv`, `F_warming_trend_summary.csv` | Section 3.1 |
| `check_early_hours.py` | `early_hours/early_YYYY.csv` | Sections 2.1, 3.6 |
| `ld_window_analysis.py` | `G_ld_window_report.json` | Section 3.6, Table S3 |

Key numbers (MJJAS, 28 °C): H_fav,day trend −1.09 (France) and −2.27 min day⁻¹ decade⁻¹ (Mediterranean); H_fav,dark trend 0 in every cell; maximum WBGT at 04:00–05:00 = 25.8 °C over 1991–2025; May–September mean T2m +0.49 °C decade⁻¹.

Note: Table S1 use the apparent horizon (−0.833°) for day length and sunset, whereas the main analysis uses solar elevation > −6° and Fig. S3 the geometric horizon (0°).
