# Climate change is shrinking favourable daylight windows for outdoor recreation in France

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22079435.svg)](https://doi.org/10.5281/zenodo.22079435)
[![Code](https://img.shields.io/badge/code-MIT-2ea44f?logo=github&logoColor=white)](LICENSE)
[![Data](https://img.shields.io/badge/data-CC%20BY%204.0-6f42c1?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ERA5--Land](https://img.shields.io/badge/climate-ERA5--Land-0b74de?logo=icloud&logoColor=white)](https://cds.climate.copernicus.eu/)
[![France](https://img.shields.io/badge/study%20area-France-0055A4?logo=googlemaps&logoColor=white)](#study-design)

🌡️ **Heat stress** · ☀️ **Daylight** · 🏟️ **Outdoor sports facilities** · 🗺️ **France 1991–2025**
Reproducible pipeline and figures for:

> **Defrance, D. (2026).** *Climate change is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France.* Prepared for *Journal of Outdoor Recreation and Tourism*.  
> Data snapshot: Zenodo **10.5281/zenodo.22079435**.

This repository quantifies how climate warming is changing the **time of day available for outdoor recreation under both thermally favourable conditions and natural daylight**. It combines **hourly ERA5-Land** meteorology, reconstructed **Wet-Bulb Globe Temperature (WBGT)**, astronomical solar geometry, and the French **Data ES** national inventory of outdoor sports facilities over metropolitan France for 1991–2025.

Headline result: favourable daylight time contracts most strongly in southern and south-western France, particularly during summer afternoons. The remaining thermally favourable time is increasingly concentrated towards the cooler margins of the day, where natural light is more limited. Intersecting these trends with **226,516 outdoor sports facilities** reveals strong regional inequalities in exposure and in present-day lighting capacity.

---

## Contents

```text
.
├── README.md
├── LICENSE
├── wbgt_core.py
├── reduce_month.py
├── build_annual.py
├── compute_trends.py
├── hour_decade_prob.py
├── compute_s3_solar_sensitivity_v2.py
└── make_paper_figures_final_v4.py
```

The scripts cover:

- hourly WBGT reconstruction;
- solar-elevation and daylight classification;
- monthly and annual aggregation;
- favourable daylight and favourable dark-hour metrics;
- Theil–Sen trend estimation and monotonic-trend testing;
- hour-by-month diagnostics;
- sensitivity analyses; and
- generation of the six main and six supplementary figures.

---

## Data

The data are **not stored in Git**. The processed products used in the paper are archived in the companion Zenodo record:

**Zenodo data record:** [10.5281/zenodo.22079435](https://doi.org/10.5281/zenodo.22079435)

At the top level of the Zenodo record:

| File | What it is |
|------|------------|
| `annual_1991.nc` … `annual_2025.nc` | Annual hourly-derived favourable daylight/dark counts and metrics |
| `trends_MJJAS.nc` | 1991–2025 trends for the main May–September analysis |
| `trends_AMJJASO.nc` | April–October seasonal sensitivity |
| `prob_1991-2000.nc` | Hour × month probability of thermally favourable conditions, early period |
| `prob_2016-2025.nc` | Hour × month probability of thermally favourable conditions, recent period |
| `trends_solar_sensitivity_MJJAS.nc` | Sensitivity to the natural-light definition |
| `data_es_outdoor_analysis.*` | Processed outdoor sports-facility dataset used in the exposure analysis |
| `Figure*.png` / `Figure*.pdf` | Final manuscript and supplementary figures, if included |

Raw ERA5-Land files are **not redistributed**.

### Original sources

| Dataset | Provider / access | Use |
|---------|-------------------|-----|
| ERA5-Land hourly reanalysis | Copernicus Climate Data Store | 2-m air temperature, 2-m dew-point temperature and surface solar radiation |
| Data ES | French Ministry responsible for Sports | Geolocated outdoor sports facilities, activity, region and present-day lighting status |

The original datasets remain subject to their own terms and licences.

---

## Study design

- **Domain:** metropolitan France
- **Period:** 1991–2025
- **Grid:** ERA5-Land, 0.1°
- **Hours analysed:** 06:00–23:00 local time
- **Main season:** May–September (MJJAS)
- **Sensitivity season:** April–October (AMJJASO)
- **Main WBGT threshold:** 28 °C
- **Sensitivity thresholds:** 26, 30 and 32 °C
- **Main natural-light definition:** solar elevation ≥ −6° (civil twilight)
- **Sensitivity definition:** solar elevation ≥ 0° (geometric horizon)

The strict Data ES outdoor selection retains facilities classified as `découvert`, `site naturel`, or `site naturel aménagé`; `extérieur couvert` facilities are excluded.

---

## Key methods

### WBGT

Relative humidity is reconstructed from air temperature and dew-point temperature. Natural wet-bulb temperature is estimated using **Stull (2011)** and black-globe temperature using **Hajizadeh et al. (2017)**.

\[
WBGT = 0.7T_w + 0.2T_g + 0.1T_a
\]

The reconstructed WBGT is used as a consistent meteorological heat-stress proxy rather than an in-situ physiological measurement.

### Favourable daylight window

An hour is considered part of the favourable daylight window when:

\[
WBGT < T_c
\]

and

\[
\alpha_{\mathrm{solar}} \ge -6^\circ
\]

for the main analysis.

Seasonal mean favourable daylight time is denoted:

\[
H_{\mathrm{fav,day}}
\]

Thermally favourable hours outside the natural-light window are retained as:

\[
H_{\mathrm{fav,dark}}
\]

The climatic **Lighting Dependency** indicator is:

\[
LD = 100 \times
\frac{H_{\mathrm{fav,dark}}}
{H_{\mathrm{fav,day}} + H_{\mathrm{fav,dark}}}
\]

`LD` is a climatic timing indicator; it does not measure electricity use or observed behavioural dependence on lighting.

### Trends

- **Magnitude:** Theil–Sen slope
- **Significance:** Mann–Kendall-type monotonic trend test
- **Minimum coverage:** 80% of annual values
- `H_fav,day` trend: `min day⁻¹ decade⁻¹`
- `LD` trend: `percentage points decade⁻¹`

### High exposure

High exposure is defined from the distribution of climate-cell loss rates among unique 0.1° cells containing at least one outdoor facility.

The threshold is the **80th percentile** of this occupied-cell distribution. Facilities in cells at or above this value are classified as highly exposed.

---

## Reproduce

There are two practical entry points.

### Path A — short (recommended): start from the Zenodo derived data

Download the processed products from Zenodo and place them at the paths expected by the scripts.

Then regenerate the final figures with:

```bash
python make_paper_figures_final_v4.py --only everything
```

This reproduces the manuscript figures without downloading or reprocessing the complete hourly ERA5-Land archive.

### Path B — full: rebuild the climate products from ERA5-Land

Starting from the original hourly ERA5-Land fields:

```text
ERA5-Land hourly fields
        ↓
WBGT + solar geometry
        ↓
monthly / annual favourable-hour counts
        ↓
1991–2025 trends + hour-by-month diagnostics
        ↓
Data ES intersection
        ↓
main + supplementary figures
```

The scripts in this repository implement these processing steps. Local data paths must be adapted to the user's environment.

---

## Pipeline overview

| Script | Main role |
|--------|-----------|
| `wbgt_core.py` | Reconstruct RH, wet-bulb temperature, globe temperature and WBGT |
| `reduce_month.py` | Process hourly meteorology and classify favourable daylight/dark hours |
| `build_annual.py` | Aggregate monthly outputs into annual products |
| `compute_trends.py` | Calculate 1991–2025 grid-cell trends |
| `hour_decade_prob.py` | Build hour × month probability fields for early/recent periods |
| `compute_s3_solar_sensitivity_v2.py` | Recompute the daylight sensitivity using 0° vs −6° solar elevation |
| `make_paper_figures_final_v4.py` | Produce the six main and six supplementary publication figures |

---

## Main outputs

| Figure | Content |
|--------|---------|
| Figure 1 | Conceptual framework + Data ES facility density |
| Figure 2 | Hour × month evolution of thermally favourable conditions in Mediterranean France |
| Figure 3 | Trends in favourable daylight time and Lighting Dependency |
| Figure 4 | Regional exposure of outdoor sports facilities |
| Figure 5 | High-exposure facilities by present-day lighting status |
| Figure 6 | Sport geography, climate exposure and lighting |

Supplementary Figures S1–S6 test threshold, season, daylight definition and trend robustness, and document Data ES structure and regional hour-by-month patterns.

---

## Interpretation

The analysis measures **potential temporal accessibility**, not observed participation.

In particular:

- ERA5-Land does not resolve facility-scale microclimate;
- reconstructed WBGT is a meteorological proxy;
- 28 °C is an analytical threshold, not a universal safety limit;
- Data ES is a present-day infrastructure snapshot;
- lighting presence does not imply nighttime opening or use;
- sport-specific differences primarily reflect the geography of facility provision rather than intrinsic physiological sensitivity.

---

## Licences

- **Code:** MIT (see [LICENSE](LICENSE)).
- **Derived data and figures:** CC BY 4.0 where indicated in the Zenodo record.
- **Original data:** ERA5-Land and Data ES retain their original terms and licences.

Derived climate products contain modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

---

## Citation

If you use this repository, please cite the associated article and Zenodo dataset.

**Article**

> Defrance, D. (2026). *Climate change is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France.* [Journal / DOI to be added]

**Dataset**

> Defrance, D. (2026). *Derived hourly climate and sports-facility data for assessing favourable daylight windows for outdoor recreation in France (1991–2025).* Zenodo. https://doi.org/10.5281/zenodo.22079435

---

## Acknowledgements

Produced by **CosmosClimae** (climae.io).

The author acknowledges the **Copernicus Climate Change Service (C3S)** for ERA5-Land and the **French Ministry responsible for Sports** for the open Data ES national sports-facility inventory.
