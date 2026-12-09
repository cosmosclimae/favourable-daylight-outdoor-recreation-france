# Observed warming is shrinking favourable daylight windows for outdoor recreation in France

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22079435.svg)](https://doi.org/10.5281/zenodo.22079435)
[![Code](https://img.shields.io/badge/code-MIT-2ea44f?logo=github&logoColor=white)](LICENSE)
[![Data](https://img.shields.io/badge/data-CC%20BY%204.0-6f42c1?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](environment.yml)
[![ERA5--Land](https://img.shields.io/badge/climate-ERA5--Land-0b74de)](https://cds.climate.copernicus.eu/)

🌡️ **Heat stress** · ☀️ **Daylight** · 🏟️ **Outdoor sports facilities** · 🗺️ **France 1991–2025**

Reproducible pipeline and figures for:

> **Defrance, D. (2026).** *Observed warming is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France.* Revised manuscript (R1), *Journal of Outdoor Recreation and Tourism*.
> Data: Zenodo **10.5281/zenodo.22079435** (version 2.0).

This repository quantifies how warming changes the **time of day during which outdoor activity is both thermally favourable and naturally lit**. It combines hourly **ERA5-Land** meteorology, a reconstructed **Wet-Bulb Globe Temperature (WBGT)**, solar geometry and the French **Data ES** inventory (ES: *équipements sportifs*, sports facilities) of 226,516 outdoor sports facilities over metropolitan France, 1991–2025.

**Version 2.0** accompanies the first revision (R1) of the manuscript. See [CHANGELOG.md](CHANGELOG.md).

---

## Contents

```text
.
├── README.md
├── CHANGELOG.md
├── LICENSE
├── environment.yml            # conda environment (Python 3.12)
├── Snakefile                  # main pipeline
├── scripts/
│   ├── physics.py             # RH, Stull wet-bulb, Hajizadeh globe temperature, WBGT
│   ├── solar.py               # NOAA solar position, civil-twilight mask
│   ├── reduce_month.py        # hourly ERA5-Land -> monthly favourable day/dark counts
│   ├── build_annual.py        # monthly -> annual products
│   ├── build_decadal.py       # annual -> decadal products
│   ├── compute_metrics.py     # decadal metrics (H_fav,day, LD)
│   ├── hour_decade_prob.py    # hour x month probabilities by decade
│   ├── compute_trends.py      # Theil–Sen + Mann–Kendall grid-cell trends
│   ├── compute_s3_solar_sensitivity.py   # 0° vs -6° daylight definition (Fig. S3)
│   ├── cross_data_es_lit.py   # facility-level sampling of trends (Data ES)
│   ├── cross_osm_lit.py       # optional OSM lighting cross-check (not used in the paper)
│   ├── plot_france_dataes.py  # exploratory Data ES maps
│   └── make_paper_figures.py  # Figures 1–6 and S1–S6
└── revision_jort/             # analyses added for the R1 revision
    ├── README.md
    ├── revision_analyses.py   # annual series (Fig. S7), 17–21 h / 06–09 h slots, percentile sensitivity, Fig. 2 in days
    ├── astronomy_latitude.py  # day length, civil twilight, solar noon (Table S1)
    ├── compute_warming_trend.py   # MJJAS warming trends from ERA5-Land
    ├── check_early_hours.py   # WBGT at 04:00–05:00 local time
    ├── ld_window_analysis.py  # H_fav,day, H_fav,dark and LD, 06–23 h vs 04–23 h (Table S3)
    └── mask_france_0p1.nc     # metropolitan France land mask on the 0.1° grid
```

---

## Data

Data are **not stored in Git**. Processed products are archived on Zenodo: [10.5281/zenodo.22079435](https://doi.org/10.5281/zenodo.22079435). Raw ERA5-Land files are not redistributed.

| Dataset | Provider | Use |
|---|---|---|
| ERA5-Land hourly reanalysis | Copernicus Climate Data Store | 2-m air and dew-point temperature, surface solar radiation downwards |
| Data ES | French Ministry responsible for Sports | Geolocated outdoor facilities, activity, region and lighting status |

---

## Study design

- **Domain:** metropolitan France, ERA5-Land 0.1° grid (about 85 km² per cell at 46°N)
- **Period:** 1991–2025 (35 complete May–September seasons)
- **Hours:** 06:00–23:00 local legal time (Europe/Paris); 04:00–23:00 as sensitivity test
- **Main season:** May–September (MJJAS); April–October (AMJJASO) as sensitivity test only
- **Main WBGT threshold:** 28 °C; sensitivity at 26, 30 and 32 °C
- **Natural light:** solar elevation > −6° (civil twilight); 0° (geometric horizon) as sensitivity test
- **Facilities:** strict outdoor selection (`découvert`, `site naturel`, `site naturel aménagé`)

## Key methods

**WBGT.** WBGT = 0.7 T_w + 0.2 T_g + 0.1 T_a, with saturation vapour pressure from Bolton (1980), wet-bulb temperature from Stull (2011) and globe temperature from Hajizadeh et al. (2017). The index is a meteorological approximation, not an ISO 7243-compliant measurement: T_w is psychrometric rather than natural wet-bulb, the globe regression does not resolve wind, and the outdoor weighting is applied at all hours.

**Shortwave radiation.** ERA5-Land SSRD is accumulated from 00 UTC; the value at 01 UTC is the first hour of the day and the value at 00 UTC holds the previous 24 h. Hourly fluxes are obtained by differencing within that convention (fixed in v2.0, see CHANGELOG).

**Metrics.** H_fav,day: mean daily hours with WBGT below the threshold and natural light; H_fav,dark: the same outside natural light; LD = 100 × H_fav,dark / (H_fav,day + H_fav,dark). LD is a relative indicator: at 28 °C, H_fav,dark has no trend, so an increase in LD reflects the loss of favourable daylight hours, not a shift of favourable time into the evening.

**Trends.** Theil–Sen slopes and a Mann–Kendall-type test (Kendall's tau against time), at least 80% of annual values per cell, p < 0.05, no correction for serial autocorrelation or multiple testing (pointwise maps).

**High exposure.** 80th percentile of the loss rate among unique 0.1° cells containing at least one facility (1.43 min day⁻¹ decade⁻¹); 75th and 90th percentiles as sensitivity test.

---

## Reproduce

```bash
conda env create -f environment.yml
conda activate climae-daylight
```

**Path A (recommended): from the Zenodo products.** Arrange the Zenodo files in a data folder with this layout (the default root is set by `DEFAULT_ROOT` at the top of `scripts/make_paper_figures.py`; paths can also be passed as arguments):

```text
<Daylight_FR>/
├── annual/annual_1991.nc … annual_2025.nc
├── trends/trends_MJJAS.nc, trends_AMJJASO.nc
├── hour_decade/prob_1991-2000.nc … prob_2016-2025.nc
├── sensitivity_solar/trends_solar_sensitivity_MJJAS.nc
└── cross_dataEs/cross_MJJAS.parquet, cross_AMJJASO.parquet
```

Then:

```bash
python scripts/make_paper_figures.py --only everything
python revision_jort/revision_analyses.py <Daylight_FR> <out_dir> <ne_10m_admin_0_countries.geojson>
python revision_jort/ld_window_analysis.py <Daylight_FR> <out_dir>
python revision_jort/astronomy_latitude.py
```

**Path B (full): from hourly ERA5-Land.** Download the hourly fields (monthly files `era5land_full_YYYY-MM.nc`), set the paths in the `Snakefile`, then:

```bash
snakemake -j 8
python revision_jort/compute_warming_trend.py --era5 <monthly_dir> --mask revision_jort/mask_france_0p1.nc --out <out_dir>
python revision_jort/check_early_hours.py <monthly_dir> revision_jort/mask_france_0p1.nc <out_dir> 1991 2025
```

---

## Outputs

| Figure / table | Content |
|---|---|
| Figure 1 | Conceptual framework and Data ES facility density |
| Figure 2 | Hour × month favourable probability, Mediterranean France, 1991–2000 vs 2016–2025 |
| Figure 3 | Trends in H_fav,day and LD, with region labels and scale bar |
| Figure 4 | Facility-level trends by region |
| Figure 5 | High-exposure facilities by region and lighting status |
| Figure 6 | Activity geography (location quotients), exposure and lighting |
| Figures S1–S6 | Threshold, season and daylight-definition sensitivity; significance; latitude bands; Data ES structure |
| Figure S7 | Annual series of H_fav,day, 1991–2025 (new in v2.0) |
| Tables S1–S3 | Astronomy by latitude and city; high-exposure percentile sensitivity; H_fav,day / H_fav,dark / LD for two daily windows (new in v2.0) |

## Interpretation

The analysis measures **potential temporal accessibility**, not observed participation. ERA5-Land does not resolve facility microclimate; 28 °C is an analytical benchmark, not a universal safety limit; Data ES is a present-day snapshot; lighting presence does not imply night-time opening or use; differences among sports mainly reflect where facilities are located.

---

## Licences

- **Code:** MIT ([LICENSE](LICENSE)).
- **Derived data and figures:** CC BY 4.0 (Zenodo record).
- **Original data:** ERA5-Land and Data ES keep their own terms. Derived products contain modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use made of it.

## Citation

> Defrance, D. (2026). *Observed warming is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France.* Journal of Outdoor Recreation and Tourism [under revision; DOI to be added].

> Defrance, D. (2026). *Derived hourly climate and sports-facility data for assessing favourable daylight windows for outdoor recreation in France (1991–2025)* (Version 2.0). Zenodo. https://doi.org/10.5281/zenodo.22079435

## Acknowledgements

Produced by **CosmosClimae** (climae.io). ERA5-Land: Copernicus Climate Change Service (C3S). Data ES: French Ministry responsible for Sports.
