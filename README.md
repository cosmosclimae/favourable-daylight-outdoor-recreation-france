Favourable daylight windows for outdoor recreation in France

Code accompanying the study:

Climate change is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France

Dimitri Defrance — CosmosClimae, Montpellier, France

Overview

This repository contains the code used to analyse changes in the temporal accessibility of outdoor recreation across metropolitan France from 1991 to 2025.

The analysis combines:

hourly ERA5-Land meteorological data;

Wet-Bulb Globe Temperature (WBGT);

astronomical solar geometry;

the French Data ES inventory of outdoor sports facilities;

spatial trend analysis; and

regional and sport-specific exposure analyses.

The central metric is the amount of time during which conditions are simultaneously thermally favourable and naturally illuminated.

The main analysis focuses on May–September (MJJAS), with sensitivity analyses for alternative WBGT thresholds, seasonal definitions and natural-light thresholds.

Scientific framework

For each grid cell and hour, two conditions are evaluated:

Thermal favourability, based on WBGT.

Natural-light availability, based on solar elevation.

Their intersection defines favourable daylight time:

[
H_{\mathrm{fav,day}}
]

Favourable hours occurring outside the natural-light window are retained separately as:

[
H_{\mathrm{fav,dark}}
]

A complementary climatic timing indicator is defined as:

[
LD = 100 \times
\frac{H_{\mathrm{fav,dark}}}
{H_{\mathrm{fav,day}} + H_{\mathrm{fav,dark}}}
]

where LD is referred to as Lighting Dependency in the manuscript. It is a climatic timing indicator and does not represent observed electricity use or behavioural dependence on artificial lighting.

Study domain and period

Domain: metropolitan France

Spatial resolution: 0.1°

Period: 1991–2025

Main season: May–September (MJJAS)

Sensitivity season: April–October (AMJJASO)

Local hours analysed: 06:00–23:00

Main WBGT threshold: 28 °C

Sensitivity thresholds: 26, 30 and 32 °C

Main natural-light threshold: solar elevation ≥ −6° (civil twilight)

Sensitivity threshold: solar elevation ≥ 0° (geometric horizon)

Data sources

ERA5-Land

Hourly meteorological data are obtained from the Copernicus Climate Data Store.

Main variables used:

2-m air temperature;

2-m dew-point temperature;

surface solar radiation downwards.

ERA5-Land source data are not redistributed in this repository.

Data ES

Outdoor sports facilities are derived from the French Data ES national inventory maintained by the ministry responsible for Sports.

The analysis uses a present-day snapshot of the inventory. The strict outdoor selection retains facilities explicitly classified as:

découvert;

site naturel;

site naturel aménagé.

Facilities classified as extérieur couvert are excluded from the main analysis.

The resulting analytical sample contains 226,516 outdoor sports facilities across the 13 metropolitan regions.

The original Data ES dataset remains subject to its own terms and licence and is not covered by the software licence of this repository.

WBGT calculation

Relative humidity is reconstructed from air temperature and dew-point temperature.

Natural wet-bulb temperature is estimated using the approximation of Stull (2011).

Black-globe temperature is estimated using the empirical regression of Hajizadeh et al. (2017).

Outdoor WBGT is then calculated as:

[
WBGT = 0.7T_w + 0.2T_g + 0.1T_a
]

The reconstructed WBGT is used as a consistent meteorological heat-stress proxy rather than as an in-situ physiological measurement.

Trend analysis

Annual values are analysed over 1991–2025.

Trend magnitude: Theil–Sen slope

Trend significance: Mann–Kendall-type monotonic trend test

Minimum temporal coverage: 80% of annual values

Trends in favourable daylight time are expressed as:

min day⁻¹ decade⁻¹

Trends in Lighting Dependency are expressed as:

percentage points decade⁻¹

Repository structure

The exact structure may evolve, but the main workflow contains scripts for:

hourly WBGT reconstruction;

solar-elevation calculations;

monthly and annual aggregation;

calculation of favourable daylight and dark hours;

trend analysis;

hour-by-month diagnostics;

Data ES preprocessing and spatial matching;

regional and sport-specific analyses;

sensitivity analyses; and

final figure generation.

The final publication figures can be regenerated with the figure-production script, for example:

python make_paper_figures_final.py --only everything

The processed datasets required to reproduce the analyses and figures are archived separately on Zenodo.

Reproducibility data

Derived datasets associated with the study are archived on Zenodo:

Zenodo: [add DOI / URL]

The Zenodo record contains the processed climate and sports-facility data required to reproduce the analyses without redistributing the full ERA5-Land hourly archive.

Software environment

The analysis is implemented primarily in Python and uses packages including:

NumPy

pandas

xarray

SciPy

Matplotlib

Cartopy

Shapely

PyArrow

For exact package versions, use the environment file supplied with the repository if available.

Figures

The repository generates the six main manuscript figures and six supplementary figures.

Main figures cover:

conceptual framework and Data ES facility density;

hour-by-month evolution of thermally favourable conditions;

trends in favourable daylight time and Lighting Dependency;

regional exposure of outdoor sports facilities;

high exposure by current lighting status;

sport-specific geography, exposure and lighting.

Supplementary figures provide sensitivity and robustness analyses.

Citation

If you use this code, please cite the associated article and the Zenodo dataset.

Article citation:
Defrance, D. Climate change is shrinking favourable daylight windows for outdoor recreation: evidence from sports facilities across France. [journal / DOI to be added]

Dataset citation:
[Zenodo citation to be added]

Licence

The source code in this repository is released under the MIT License. See LICENSE.

This licence applies only to the source code contained in this repository. It does not change or supersede the licences or terms of use of third-party datasets, including ERA5-Land and Data ES.

Contact

Dimitri Defrance
CosmosClimae
Montpellier, France# favourable-daylight-outdoor-recreation-france
