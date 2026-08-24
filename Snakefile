# -*- coding: utf-8 -*-
# Snakefile — Projet « Disappearing Daylight Window » (cible : Cybergeo)
#
# Question : le réchauffement contracte-t-il la fenêtre DIURNE thermiquement
# favorable au sport outdoor en France, et déplace-t-il une part croissante des
# créneaux favorables vers des heures nécessitant un éclairage artificiel ?
#
# Étude OBSERVATIONNELLE, historique, 1991-2025. Pas de CMIP6, pas de futur,
# pas de reconstruction horaire : on garde ça pour le projet méthodo d'après.
#
# Chaîne de traitement :
#   ERA5-Land horaire (mensuel, déjà téléchargé par le pipeline dashboard)
#     → reduce_month   : WBGT horaire + masque solaire → compteurs compacts
#     → build_annual   : empile les mois de saison d'une année
#     → build_decadal  : moyenne climatologique par tranche décennale (figures)
#     → compute_metrics: H_fav_day, H_fav_dark, H_fav_tot, D_light
#     → hour_decade    : P(WBGT<Tc | heure, décennie) + courbes solaires
#     → compute_trends : pente de Sen + Mann-Kendall sur la série annuelle
#     → cross_osm      : croisement tendance × terrains OSM (lit=yes/no)
#
# BRIQUES PHYSIQUES (dans scripts/, réutilisées du dashboard) :
#   WBGT = 0.7·Tw(Stull 2011) + 0.2·Tg(Hajizadeh 2017) + 0.1·Ta   [avec ssrd]
#   La nuit ssrd=0 → Tg sans charge solaire = WBGT d'ombre (correct ici).
#   Masque solaire ASTRONOMIQUE (élévation), pas d'heures fixes :
#     daylight = élévation > 0° ; dark = élévation < -6° (crépuscule civil).
#   Heures en LOCAL (Europe/Paris, DST gérée). Les 4 seuils sont calculés dans
#   la même passe → balayage des seuils sans relire l'horaire.
#
# 2025 = dernière année. 2026 est EXCLU : saison chaude tronquée (ERA5-Land
# s'arrête en 2026-07), ce qui amputerait pile l'épaule aoû-sep porteuse du
# signal et casserait les décennies pleines.
#
# Exemples :
#   snakemake -j 8
#   snakemake -j 8 --config bbox="1.5,42.3,4.9,45.0"   # sous-domaine sud, test
#   snakemake -j 8 compute_trends_MJJAS
#   snakemake -n                                        # dry-run du DAG
#
# Les scripts scripts/*.py sont fournis séparément (à coder ensuite).

import datetime
from pathlib import Path

# ====================================================
# CONFIG (safe defaults)
# ====================================================
PROJECT = str(config.get("project", "Daylight_FR"))

# Entrée : les mensuels ERA5-Land du pipeline dashboard (t2m, d2m, ssrd, u10, v10).
ERA5_MONTHLY = Path(config.get(
    "era5_monthly",
    "/mnt/f/climae_era5land_Dashboard/raw/france/monthly"))

# Sortie : arborescence propre au projet, séparée du dashboard.
DATA_ROOT = Path(config.get("data_root", "/mnt/f/climae")) / PROJECT

# Activation de l'environnement. Par défaut conda (env dédié climae-daylight),
# mais entièrement surchargeable — p.ex. pour un venv façon dashboard :
#   --config activate="source ~/venv_daylight/bin/activate"
CONDA_BASE = str(config.get("conda_base", "~/miniconda3"))
CONDA_ENV  = str(config.get("conda_env", "climae-daylight"))
ACT = str(config.get(
    "activate",
    f"source {CONDA_BASE}/etc/profile.d/conda.sh && conda activate {CONDA_ENV}"))

# Période observationnelle : années pleines uniquement.
YEAR_START = int(config.get("year_start", 1991))
YEAR_END   = int(config.get("year_end", 2025))

# Saison chaude étendue téléchargée/traitée : avril→octobre.
# Les DÉCOUPAGES saisonniers se font en aval depuis le cube (dim mois conservée).
MONTH_START = int(config.get("month_start", 4))
MONTH_END   = int(config.get("month_end", 10))

# Seuils WBGT (°C) — tous calculés dans la même passe.
#   28 = seuil principal (praticabilité effort) ; 26 = récréatif/jeunes ;
#   30/32 = sensibilité haute. 26 en tête permet de voir le mécanisme là où 28
#   ne mord pas encore hors sud.
WBGT_THRESHOLDS = [float(x) for x in config.get("wbgt_thresholds",
                                                [26.0, 28.0, 30.0, 32.0])]
WBGT_MAIN = float(config.get("wbgt_main", 28.0))

TZ_LOCAL = str(config.get("tz_local", "Europe/Paris"))

# Fenêtre d'usage réaliste (heures locales retenues pour tous les comptages).
USE_HOUR_START = int(config.get("use_hour_start", 6))
USE_HOUR_END   = int(config.get("use_hour_end", 23))   # inclus

# Crépuscule civil pour la frontière jour/obscurité (élévation solaire, degrés).
CIVIL_TWILIGHT_DEG = float(config.get("civil_twilight_deg", -6.0))

# Sous-domaine optionnel "lon_min,lat_min,lon_max,lat_max" pour tests rapides.
BBOX = str(config.get("bbox", "")).strip()

# Tranches décennales : fenêtres climatologiques INDÉPENDANTES (le chevauchement
# éventuel est assumé). Contraste principal des figures = première vs dernière.
DECADES = dict(config.get("decades", {
    "1991-2000": [1991, 2000],
    "2001-2010": [2001, 2010],
    "2011-2020": [2011, 2020],
    "2016-2025": [2016, 2025],
}))

# Saisons analytiques : principale + sensibilité (bornes mensuelles incluses).
SEASONS = dict(config.get("seasons", {
    "MJJAS":   [5, 9],    # mai-septembre — principal
    "AMJJASO": [4, 10],   # avril-octobre — sensibilité
}))

# ====================================================
# PATHS
# ====================================================
MONTH_DIR   = DATA_ROOT / "month"        # cubes compacts par (année, mois)
ANNUAL_DIR  = DATA_ROOT / "annual"       # empilement saisonnier par année
DECADAL_DIR = DATA_ROOT / "decadal"      # climatologies décennales
METRIC_DIR  = DATA_ROOT / "metrics"      # H_fav_day/dark/tot, D_light
PROB_DIR    = DATA_ROOT / "hour_decade"  # P(fav|heure) + courbes solaires
TREND_DIR   = DATA_ROOT / "trends"       # Sen + Mann-Kendall
CROSS_DIR   = DATA_ROOT / "cross_dataEs"    # croisement tendance × OSM lit
LOG_DIR     = DATA_ROOT / "logs"

SCRIPTS = Path(workflow.basedir) / "scripts"

# ====================================================
# HELPERS
# ====================================================
YEARS  = [str(y) for y in range(YEAR_START, YEAR_END + 1)]
MONTHS = [f"{m:02d}" for m in range(MONTH_START, MONTH_END + 1)]

THRESH_ARG = ",".join(f"{t:g}" for t in WBGT_THRESHOLDS)

def years_of(label):
    y0, y1 = DECADES[label]
    return [str(y) for y in range(int(y0), int(y1) + 1)]

def annual_inputs_for_decade(wildcards):
    return expand(str(ANNUAL_DIR / "annual_{year}.nc"),
                  year=years_of(wildcards.label))

def month_inputs_for_year(wildcards):
    return expand(str(MONTH_DIR / "month_{year}-{month}.nc"),
                  year=wildcards.year, month=MONTHS)

wildcard_constraints:
    year   = r"\d{4}",
    month  = r"\d{2}",
    label  = r"[0-9]{4}-[0-9]{4}",
    season = r"[A-Z]+",

# ====================================================
# TARGETS
# ====================================================
print(f"[climae/{PROJECT}] {YEAR_START}-{YEAR_END} · mois {MONTH_START}-{MONTH_END} "
      f"· seuils {THRESH_ARG} · {len(YEARS)*len(MONTHS)} tâches reduce_month")
if BBOX:
    print(f"[climae/{PROJECT}] sous-domaine actif : {BBOX}")

FINAL = []
FINAL += expand(str(DECADAL_DIR / "decadal_{label}.nc"), label=list(DECADES))
FINAL += expand(str(METRIC_DIR  / "metrics_{label}.nc"), label=list(DECADES))
FINAL += expand(str(PROB_DIR    / "prob_{label}.nc"),    label=list(DECADES))
FINAL += expand(str(TREND_DIR   / "trends_{season}.nc"), season=list(SEASONS))
FINAL += expand(str(CROSS_DIR   / "cross_{season}.parquet"), season=list(SEASONS))

rule all:
    input:
        FINAL

# ====================================================
# RULES
# ====================================================

# 1) Réduction horaire → compteurs compacts, par (année, mois).
#    Sort, par maille × heure locale × seuil :
#      n_fav_day, n_fav_dark (heures WBGT<seuil, jour / obscurité)
#      n_day, n_dark, n_tot  (dénominateurs pour les probabilités)
#    Ne matérialise jamais le champ horaire complet.
rule reduce_month:
    input:
        ERA5_MONTHLY / "era5land_full_{year}-{month}.nc"
    output:
        MONTH_DIR / "month_{year}-{month}.nc"
    log:
        LOG_DIR / "reduce_month_{year}-{month}.log"
    resources:
        mem_mb = 3000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{MONTH_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/reduce_month.py' \
            --input '{input}' \
            --output '{output}' \
            --tz '{TZ_LOCAL}' \
            --thresholds '{THRESH_ARG}' \
            --use-hours {USE_HOUR_START} {USE_HOUR_END} \
            --civil-twilight {CIVIL_TWILIGHT_DEG} \
            --bbox '{BBOX}' \
            > '{log}' 2>&1 \
        "
        """

# 2) Empilement saisonnier : tous les mois d'une année → un fichier annuel.
#    Conserve la dimension MOIS (les saisons se découpent en aval).
rule build_annual:
    input:
        month_inputs_for_year
    output:
        ANNUAL_DIR / "annual_{year}.nc"
    log:
        LOG_DIR / "build_annual_{year}.log"
    resources:
        mem_mb = 2000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{ANNUAL_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/build_annual.py' \
            --inputs {input} \
            --output '{output}' \
            > '{log}' 2>&1 \
        "
        """

# 3) Climatologie décennale : moyenne des années d'une tranche.
#    Base des figures heure×décennie et des cartes de contraste.
rule build_decadal:
    input:
        annual_inputs_for_decade
    output:
        DECADAL_DIR / "decadal_{label}.nc"
    log:
        LOG_DIR / "build_decadal_{label}.log"
    resources:
        mem_mb = 3000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{DECADAL_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/build_decadal.py' \
            --inputs {input} \
            --output '{output}' \
            --label '{wildcards.label}' \
            > '{log}' 2>&1 \
        "
        """

# 4) Métriques dérivées (heures/jour), par maille × mois :
#    H_fav_day, H_fav_dark, H_fav_tot = day+dark, D_light = dark/tot.
#    H_fav_day est le chiffre-titre ; H_fav_tot départage migration vs perte nette.
rule compute_metrics:
    input:
        DECADAL_DIR / "decadal_{label}.nc"
    output:
        METRIC_DIR / "metrics_{label}.nc"
    log:
        LOG_DIR / "compute_metrics_{label}.log"
    resources:
        mem_mb = 2000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{METRIC_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/compute_metrics.py' \
            --input '{input}' \
            --output '{output}' \
            --wbgt-main {WBGT_MAIN} \
            > '{log}' 2>&1 \
        "
        """

# 5) Pièce maîtresse : P(WBGT<Tc | heure, décennie) + lever/coucher/crépuscule
#    moyens. Montre le glissement de la fenêtre favorable vers les bords du jour.
rule hour_decade:
    input:
        DECADAL_DIR / "decadal_{label}.nc"
    output:
        PROB_DIR / "prob_{label}.nc"
    log:
        LOG_DIR / "hour_decade_{label}.log"
    resources:
        mem_mb = 2000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{PROB_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/hour_decade_prob.py' \
            --input '{input}' \
            --output '{output}' \
            --wbgt-main {WBGT_MAIN} \
            --civil-twilight {CIVIL_TWILIGHT_DEG} \
            > '{log}' 2>&1 \
        "
        """

# 6) Tendances par maille sur la série annuelle 1991-2025 (35 points) :
#    pente de Sen + Mann-Kendall (non-paramétrique, robuste aux canicules).
#    La saison passée en paramètre découpe le cube annuel.
rule compute_trends:
    input:
        expand(str(ANNUAL_DIR / "annual_{year}.nc"), year=YEARS)
    output:
        TREND_DIR / "trends_{season}.nc"
    params:
        m0 = lambda w: SEASONS[w.season][0],
        m1 = lambda w: SEASONS[w.season][1],
    log:
        LOG_DIR / "compute_trends_{season}.log"
    resources:
        mem_mb = 4000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{TREND_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/compute_trends.py' \
            --inputs {input} \
            --output '{output}' \
            --season-months {params.m0} {params.m1} \
            --wbgt-main {WBGT_MAIN} \
            > '{log}' 2>&1 \
        "
        """

# 7) Dernier kilomètre : croise la tendance (ΔH_fav_day, ΔD_light) avec les
#    terrains OSM (leisure=pitch, surface + lit=yes/no/unknown). Caractérise la
#    complétude du tag `lit` par zone AVANT toute lecture d'adaptation.
rule cross_osm:
    input:
        TREND_DIR / "trends_{season}.nc"
    output:
        CROSS_DIR / "cross_{season}.parquet"
    log:
        LOG_DIR / "cross_osm_{season}.log"
    resources:
        mem_mb = 4000
    shell:
        r"""
        bash -lc "set -euo pipefail; \
          mkdir -p '{CROSS_DIR}' '{LOG_DIR}' && \
          {ACT} && \
          python '{SCRIPTS}/cross_data_es_lit.py' \
            --trends '{input}' \
            --output '{output}' \
            --bbox '{BBOX}' \
            > '{log}' 2>&1 \
        "
        """
