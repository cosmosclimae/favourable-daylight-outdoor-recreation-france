#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_paper_figures.py

Figures principales du papier "Disappearing Daylight Window".
France métropolitaine, ERA5-Land horaire, 1991–2025 + Data ES.

Figures principales :
  1. Concept physique + densité des équipements outdoor Data ES
  2. P(WBGT<Tc | heure) en Méditerranée : ancien / récent / différence
  3. Tendances France : H_fav_day + Lighting Dependency (LD)
  4. Distribution régionale de la tendance H_fav_day pondérée par les équipements
  5. Equipements fortement exposés, ventilés par statut d'éclairage
  6. Différences d'exposition et d'éclairage selon les sports (exploratoire)

Suppléments :
  S1. Sensibilité aux seuils WBGT 26/28/30/32 °C
  S2. Sensibilité saisonnière MJJAS vs AMJJASO
  S4. Cartes de significativité des tendances H_fav_day et LD
  S5. Structure / complétude de Data ES
  S6. Heatmaps heure × mois : Nord / Centre / Méditerranée

S3 (soleil 0° vs crépuscule civil -6°) n'est volontairement PAS calculée ici :
elle nécessite une nouvelle branche du pipeline avec civil_twilight_deg=0.

IMPORTANT
---------
- Final submission style: all plotted text is in English; figure-level titles and
  explanatory footers are omitted because this information belongs in captions.
- Les figures 4 et 5 utilisent uniquement les équipements outdoor par défaut.
- "forte exposition" = quintile supérieur de PERTE parmi les mailles climatiques
  occupées par au moins un équipement outdoor, et NON quintile des équipements.
- LD = H_fav_dark / H_fav_tot. La tendance LD est calculée sur les 35 séries
  annuelles, indépendamment de la tendance D_light.
- Le panneau conceptuel de la Figure 1 est SCHEMATIQUE, pas une observation.

Dépendances : numpy, pandas, xarray, scipy, matplotlib, pyarrow, cartopy, shapely.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from scipy.stats import theilslopes, kendalltau

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader


# -----------------------------------------------------------------------------
# Domaine / conventions
# -----------------------------------------------------------------------------
LON_MIN, LON_MAX = -5.5, 10.0
LAT_MIN, LAT_MAX = 41.0, 51.5
GRID_RES = 0.1

# Arborescence réelle du pipeline Daylight_FR.
DEFAULT_ROOT = Path("/mnt/f/climae/Daylight_FR")
DEFAULT_CROSS = DEFAULT_ROOT / "cross_dataEs" / "cross_MJJAS.parquet"
DEFAULT_TRENDS = DEFAULT_ROOT / "trends" / "trends_MJJAS.nc"
DEFAULT_TRENDS_AMJJASO = DEFAULT_ROOT / "trends" / "trends_AMJJASO.nc"
DEFAULT_ANNUAL_DIR = DEFAULT_ROOT / "annual"
DEFAULT_HOUR_OLD = DEFAULT_ROOT / "hour_decade" / "prob_1991-2000.nc"
DEFAULT_HOUR_RECENT = DEFAULT_ROOT / "hour_decade" / "prob_2016-2025.nc"
DEFAULT_OUTDIR = DEFAULT_ROOT / "paper_figures"
DEFAULT_S3_TRENDS = DEFAULT_ROOT / "sensitivity_solar" / "trends_solar_sensitivity_MJJAS.nc"

METRO_REGIONS = {
    "Auvergne-Rhône-Alpes",
    "Bourgogne-Franche-Comté",
    "Bretagne",
    "Centre-Val de Loire",
    "Corse",
    "Grand Est",
    "Hauts-de-France",
    "Île-de-France",
    "Normandie",
    "Nouvelle-Aquitaine",
    "Occitanie",
    "Pays de la Loire",
    "Provence-Alpes-Côte d'Azur",
}


REGION_ABBR = {
    "Auvergne-Rhône-Alpes": "ARA",
    "Bourgogne-Franche-Comté": "BFC",
    "Bretagne": "BRE",
    "Centre-Val de Loire": "CVL",
    "Corse": "COR",
    "Grand Est": "GES",
    "Hauts-de-France": "HDF",
    "Île-de-France": "IDF",
    "Normandie": "NOR",
    "Nouvelle-Aquitaine": "NAQ",
    "Occitanie": "OCC",
    "Pays de la Loire": "PDL",
    "Provence-Alpes-Côte d'Azur": "PACA",
}

MAP_PAD_LON = 0.55
MAP_PAD_LAT = 0.38
CBAR_ROW = 0.060

NATURAL_EARTH_URL = (
    "https://raw.githubusercontent.com/nvkelso/"
    "natural-earth-vector/master/geojson/"
    "ne_10m_admin_0_countries.geojson"
)

OUTDOOR_PATTERN = re.compile(
    r"^(?:d[ée]couvert|site naturel|site naturel am[ée]nag[ée])$",
    flags=re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# Charte graphique publication
# -----------------------------------------------------------------------------
PC = ccrs.PlateCarree()
FRANCE_CRS = ccrs.LambertConformal(
    central_longitude=2.3,
    central_latitude=46.3,
    standard_parallels=(44.0, 49.0),
)

# Palette cohérente : "dégradation" = rouge dans les figures de tendance.
CMAP_LOSS_GAIN = LinearSegmentedColormap.from_list(
    "loss_gain",
    ["#8B1E3F", "#D96C62", "#F7F4EF", "#78A9CF", "#1F5A85"],
)
CMAP_LD = LinearSegmentedColormap.from_list(
    "ld_change",
    ["#2166AC", "#8FBAD6", "#F7F4EF", "#E58B73", "#A61B2B"],
)
CMAP_DENSITY = LinearSegmentedColormap.from_list(
    "density_dataes",
    ["#F3F0E8", "#B8D8D8", "#6BA6A6", "#2C6E73", "#123F43"],
)
CMAP_PROB = LinearSegmentedColormap.from_list(
    "probability",
    ["#F8F4E8", "#D5E7D4", "#8FC5B5", "#3B8C86", "#155E63"],
)
CMAP_DIFF = LinearSegmentedColormap.from_list(
    "probability_change",
    ["#A61B2B", "#E58B73", "#F7F4EF", "#8FBAD6", "#2166AC"],
)

COL_EARLY = "#376B9B"
COL_WARM = "#C85C41"
COL_THRESHOLD = "#7A1F2B"
COL_SOLAR = "#363636"
COL_TWILIGHT = "#777777"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12.0,
    "axes.titlesize": 13.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 12.0,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 11.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "hatch.linewidth": 0.45,
})


def _set_panel_title(ax, text, pad=8):
    """Consistent short panel heading for publication figures."""
    ax.set_title(
        text,
        loc="left",
        pad=pad,
        fontsize=13.5,
        fontweight="semibold",
    )




def _save_figure(fig, output):
    """PNG haute résolution + PDF vectoriel pour le manuscrit.

    Important: preserve the full figure canvas. Using bbox_inches="tight"
    can incorrectly crop Cartopy-only figures after removal of the global
    figure title, leaving only the colour-bar row visible (Fig. 3, S1--S4).
    Layout is therefore controlled explicitly with subplots_adjust/tight_layout
    in each figure function rather than by post-save tight cropping.
    """
    output = Path(output)
    _ensure_dir(output)

    # Force a complete draw before export, which also stabilises Cartopy axes.
    fig.canvas.draw()

    fig.savefig(
        output,
        dpi=450,
        facecolor="white",
    )
    if output.suffix.lower() != ".pdf":
        fig.savefig(
            output.with_suffix(".pdf"),
            facecolor="white",
        )
    plt.close(fig)
    print(f"[figure] -> {output} (+ PDF)")

def _france_geometry():
    """Géométrie Natural Earth de la France, utilisée pour masquer le raster."""
    shp = shpreader.natural_earth(
        resolution="10m",
        category="cultural",
        name="admin_0_countries",
    )
    for rec in shpreader.Reader(shp).records():
        attrs = rec.attributes
        if attrs.get("ADMIN") == "France" or attrs.get("SOVEREIGNT") == "France":
            return rec.geometry
    raise RuntimeError("France introuvable dans Natural Earth.")


def _mask_to_metropolitan_france(lon, lat, z):
    """Masque les cellules hors territoire français dans l'emprise métropolitaine."""
    geom = _france_geometry()
    # léger buffer pour conserver les cellules côtières 0.1°
    geom = geom.buffer(0.06)
    xx, yy = np.meshgrid(np.asarray(lon), np.asarray(lat))
    try:
        from shapely import contains_xy
        inside = contains_xy(geom, xx, yy)
    except Exception:
        from shapely.vectorized import contains
        inside = contains(geom, xx, yy)
    return np.where(inside, np.asarray(z), np.nan)




def _setup_france_map(
    ax,
    title=None,
    admin1=True,
    label_left=True,
    label_bottom=True,
):
    """Fond Cartopy publication avec marge visuelle autour de la métropole."""
    ax.set_extent(
        [
            LON_MIN - MAP_PAD_LON,
            LON_MAX + MAP_PAD_LON,
            LAT_MIN - MAP_PAD_LAT,
            LAT_MAX + MAP_PAD_LAT,
        ],
        crs=PC,
    )

    ax.add_feature(
        cfeature.OCEAN.with_scale("10m"),
        facecolor="#EAF1F5",
        zorder=0,
    )
    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor="#F5F3EE",
        zorder=0,
    )
    ax.coastlines(
        resolution="10m",
        linewidth=0.65,
        color="#303030",
        zorder=7,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("10m"),
        linewidth=0.50,
        edgecolor="#555555",
        zorder=7,
    )

    if admin1:
        admin = cfeature.NaturalEarthFeature(
            category="cultural",
            name="admin_1_states_provinces_lines",
            scale="10m",
            facecolor="none",
        )
        ax.add_feature(
            admin,
            edgecolor="#8B8B8B",
            linewidth=0.28,
            alpha=0.50,
            zorder=6,
        )

    gl = ax.gridlines(
        crs=PC,
        draw_labels=True,
        linewidth=0.25,
        color="#777777",
        alpha=0.28,
        linestyle="--",
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = label_left
    gl.bottom_labels = label_bottom
    # Keep geographic labels horizontal: easier to read and avoids the
    # vertical longitude labels seen in earlier figure exports.
    gl.rotate_labels = False
    gl.xpadding = 5
    gl.ypadding = 5
    gl.xlabel_style = {"size": 10.0, "color": "#555555", "rotation": 0}
    gl.ylabel_style = {"size": 10.0, "color": "#555555", "rotation": 0}

    if title:
        ax.set_title(
            title,
            loc="left",
            pad=7,
            fontsize=13.5,
            weight="bold",
        )

    return ax

def _trend_norm(z, worsening_negative=True):
    """Normalisation centrée sur 0 avec limites robustes et lisibles."""
    z = np.asarray(z, dtype=float)
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return mcolors.Normalize(-1, 1)

    neg = abs(float(np.nanpercentile(finite, 1)))
    pos = abs(float(np.nanpercentile(finite, 99)))
    scale = max(neg, pos, 1e-6)

    # Donne plus de dynamique à la partie réellement utilisée tout en gardant 0.
    if worsening_negative:
        vmin = -max(neg, 0.15 * scale)
        vmax = max(pos, 0.08 * scale)
    else:
        vmin = -max(neg, 0.08 * scale)
        vmax = max(pos, 0.15 * scale)

    if not (vmin < 0 < vmax):
        vmin, vmax = -scale, scale
    return mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)


# -----------------------------------------------------------------------------
# Helpers généraux
# -----------------------------------------------------------------------------
def _as_float(v):
    return float(np.asarray(v).item())


def _ensure_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def _minutes_per_decade(slope_h_per_day_per_decade):
    """h/jour/décennie -> minutes/jour/décennie.

    compute_trends.py écrit déjà slope_hfavday en h/day/decade.
    Il ne faut donc PAS remultiplier par 10.
    """
    return np.asarray(slope_h_per_day_per_decade) * 60.0


def _pp_per_decade(slope_fraction_per_year):
    """fraction/an -> points de pourcentage/décennie."""
    return np.asarray(slope_fraction_per_year) * 100.0 * 10.0


def _filter_domain(df: pd.DataFrame) -> pd.DataFrame:
    out = df[
        pd.to_numeric(df["lon"], errors="coerce").between(LON_MIN, LON_MAX)
        & pd.to_numeric(df["lat"], errors="coerce").between(LAT_MIN, LAT_MAX)
    ].copy()
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    return out


def _filter_outdoor(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre conservateur des équipements explicitement outdoor."""
    if "equip_nature" not in df.columns:
        raise ValueError(
            "La colonne equip_nature est absente. Impossible de distinguer "
            "proprement les équipements outdoor."
        )

    s = df["equip_nature"].fillna("").astype(str)
    mask = s.str.match(OUTDOOR_PATTERN, na=False)
    out = df.loc[mask].copy()

    print(
        f"[Data ES] filtre outdoor : {len(df):,} -> {len(out):,} équipements"
    )
    return out



def load_cross(path: str | Path, outdoor_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(path)
    required = {"lon", "lat", "slope_hfavday"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes absentes de {path}: {sorted(missing)}")

    df = _filter_domain(df)

    # Le domaine spatial élimine normalement l'outre-mer, mais quelques fiches
    # Data ES peuvent porter une région incohérente avec leurs coordonnées.
    # Pour les analyses régionales, on conserve explicitement les 13 régions
    # métropolitaines.
    if "reg_nom" in df.columns:
        reg = df["reg_nom"].fillna("").astype(str).str.strip()
        bad = ~reg.isin(METRO_REGIONS)
        if bad.any():
            print(
                f"[Data ES] régions hors métropole / incohérentes exclues : "
                f"{int(bad.sum())}"
            )
            df = df.loc[~bad].copy()

    if outdoor_only:
        df = _filter_outdoor(df)

    df["slope_hfavday"] = pd.to_numeric(
        df["slope_hfavday"], errors="coerce"
    )
    if "p_hfavday" in df.columns:
        df["p_hfavday"] = pd.to_numeric(
            df["p_hfavday"], errors="coerce"
        )
    return df

def _grid_indices(lon, lat):
    glon = LON_MIN + np.rint((np.asarray(lon) - LON_MIN) / GRID_RES) * GRID_RES
    glat = LAT_MIN + np.rint((np.asarray(lat) - LAT_MIN) / GRID_RES) * GRID_RES
    return np.round(glon, 6), np.round(glat, 6)


def _france_rings(cache: Path):
    """Compatibilité avec les anciennes signatures ; Cartopy gère désormais le fond."""
    return None


def _draw_france(ax, rings=None):
    """Compatibilité ; préférer _setup_france_map sur un GeoAxes Cartopy."""
    return _setup_france_map(ax)


def _season_select(ds: xr.Dataset, months: list[int]):
    if "month" not in ds.coords:
        raise ValueError("Le fichier annuel ne possède pas de coordonnée month.")
    available = set(map(int, ds["month"].values))
    miss = [m for m in months if m not in available]
    if miss:
        raise ValueError(f"Mois absents du fichier annuel: {miss}")
    return ds.sel(month=months)


# -----------------------------------------------------------------------------
# Figure 1 : concept + densité Data ES
# -----------------------------------------------------------------------------

def figure1(cross_path, output, outline_cache=None, outdoor_only=True):
    df = load_cross(cross_path, outdoor_only=outdoor_only)

    fig = plt.figure(figsize=(14.2, 6.55))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, CBAR_ROW],
        width_ratios=[1.05, 1.0],
        hspace=0.16,
        wspace=0.16,
    )

    ax = fig.add_subplot(gs[0, 0])
    axm = fig.add_subplot(gs[0, 1], projection=FRANCE_CRS)
    cax = fig.add_subplot(gs[1, 1])
    blank = fig.add_subplot(gs[1, 0])
    blank.axis("off")

    # A. Schéma conceptuel.
    h = np.linspace(5, 23, 361)

    # Courbe "fraîche" et situation plus chaude. La seconde reste au-dessus
    # du seuil jusque très tard, de sorte que la reprise des conditions
    # favorables survient au voisinage / après le crépuscule.
    wbgt_early = 21.2 + 8.0 * np.exp(-((h - 15.0) / 4.0) ** 2)
    wbgt_warm = 23.1 + 9.4 * np.exp(-((h - 15.2) / 4.5) ** 2)

    threshold = 28.0
    dawn, sunrise, sunset, dusk = 5.5, 6.2, 20.7, 21.4

    ax.axvspan(5, dawn, facecolor="#E9E8EC", alpha=0.78, zorder=0)
    ax.axvspan(dawn, dusk, facecolor="#FFF2C7", alpha=0.52, zorder=0)
    ax.axvspan(dusk, 23, facecolor="#E9E8EC", alpha=0.78, zorder=0)

    ax.plot(
        h, wbgt_early,
        color=COL_EARLY, linewidth=2.2,
        label="Cooler conditions (schematic)", zorder=3
    )
    ax.plot(
        h, wbgt_warm,
        color=COL_WARM, linewidth=2.5,
        label="Warmer conditions (schematic)", zorder=3
    )
    ax.axhline(
        threshold,
        color=COL_THRESHOLD,
        linestyle="--",
        linewidth=1.25,
        label="WBGT threshold = 28 °C",
        zorder=2,
    )

    fav = wbgt_warm < threshold
    daylight = (h >= dawn) & (h <= dusk)

    ax.fill_between(
        h, 20.0, threshold,
        where=fav & daylight,
        color="#7CB7A3", alpha=0.20,
        interpolate=True, zorder=1
    )
    ax.fill_between(
        h, 20.0, threshold,
        where=fav & ~daylight,
        color="#6C6B7B", alpha=0.18,
        interpolate=True, zorder=1
    )

    for x, lab, col, ls in [
        (dawn, "civil dawn", COL_TWILIGHT, ":"),
        (sunrise, "sunrise", COL_SOLAR, "-"),
        (sunset, "sunset", COL_SOLAR, "-"),
        (dusk, "civil dusk", COL_TWILIGHT, ":"),
    ]:
        ax.axvline(x, color=col, linestyle=ls, linewidth=0.9, alpha=0.85)
        ax.text(
            x, 20.15, lab,
            rotation=90, va="bottom", ha="right",
            fontsize=9.0, color=col
        )

    ax.text(
        8.5, 20.55,
        r"$H_{\mathrm{fav,day}}$: favourable + daylight",
        color="#286C59", fontsize=11.6, weight="bold"
    )
    ax.text(
        21.55, 20.55,
        r"$H_{\mathrm{fav,dark}}$",
        color="#565465", fontsize=13.1, weight="bold"
    )
    ax.annotate(
        "Warming shifts the return\nto favourable conditions\ntowards dusk",
        xy=(21.65, 27.4),
        xytext=(18.2, 31.6),
        arrowprops=dict(
            arrowstyle="->",
            color="#6D1F2B",
            linewidth=1.0,
        ),
        fontsize=10.2,
        color="#6D1F2B",
        ha="center",
    )

    ax.set_xlim(5, 23)
    ax.set_ylim(20, 34.0)
    ax.set_xticks(np.arange(6, 24, 3))
    ax.set_xlabel("Local hour")
    ax.set_ylabel("WBGT (°C)")
    ax.grid(axis="y", linewidth=0.4, alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    # B. Densité Data ES.
    glon, glat = _grid_indices(df["lon"].values, df["lat"].values)
    dens = (
        pd.DataFrame({"grid_lon": glon, "grid_lat": glat})
        .value_counts()
        .rename("n")
        .reset_index()
    )

    lons = np.round(
        np.arange(LON_MIN, LON_MAX + GRID_RES / 2, GRID_RES), 6
    )
    lats = np.round(
        np.arange(LAT_MIN, LAT_MAX + GRID_RES / 2, GRID_RES), 6
    )
    z = np.full((len(lats), len(lons)), np.nan)
    ix = {v: i for i, v in enumerate(lons)}
    iy = {v: i for i, v in enumerate(lats)}

    for row in dens.itertuples(index=False):
        if row.grid_lon in ix and row.grid_lat in iy:
            z[iy[row.grid_lat], ix[row.grid_lon]] = row.n

    z = _mask_to_metropolitan_france(lons, lats, z)

    _setup_france_map(
        axm,
        f"b. Outdoor sports facilities (Data ES) "
        f"(n = {len(df):,})",
        label_left=True,
        label_bottom=True,
    )

    vmax = max(5, float(np.nanpercentile(z[np.isfinite(z)], 99)))
    norm = mcolors.LogNorm(vmin=1, vmax=vmax)

    m = axm.pcolormesh(
        lons, lats, z,
        transform=PC,
        shading="nearest",
        cmap=CMAP_DENSITY,
        norm=norm,
        zorder=3,
    )

    cb = fig.colorbar(m, cax=cax, orientation="horizontal")
    cb.set_label(
        "Facilities per 0.1° grid cell (log scale)"
    )

    fig.subplots_adjust(
        left=0.055, right=0.975,
        bottom=0.10, top=0.96,
    )
    _save_figure(fig, output)

def _parse_bbox(text):
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 4:
        raise ValueError("bbox attendue : lon_min,lat_min,lon_max,lat_max")
    return vals



def _regional_hour_month(ds: xr.Dataset, bbox, months=None):
    """
    Moyenne régionale de P_fav sur les seules mailles terrestres françaises.

    Les produits hour_decade contiennent des P_fav=0 sur certaines mailles
    marines. Les inclure dans une moyenne régionale dilue artificiellement
    P(WBGT<Tc|heure). On masque donc :
      1) les cellules sans signal (max P_fav == 0),
      2) les cellules hors polygone de la France métropolitaine,
      3) les cellules hors bbox demandée.
    """
    lo0, la0, lo1, la1 = bbox

    if months is not None:
        available = set(map(int, ds["month"].values))
        missing = [m for m in months if m not in available]
        if missing:
            raise ValueError(f"Mois absents du fichier hour_decade: {missing}")
        ds = ds.sel(month=months)

    sub = ds.where(
        (ds["lon"] >= lo0)
        & (ds["lon"] <= lo1)
        & (ds["lat"] >= la0)
        & (ds["lat"] <= la1),
        drop=True,
    )

    lon = sub["lon"].values
    lat = sub["lat"].values
    xx, yy = np.meshgrid(lon, lat)

    geom = _france_geometry().buffer(0.035)

    try:
        from shapely import contains_xy
        france_mask = contains_xy(geom, xx, yy)
    except Exception:
        from shapely.vectorized import contains
        france_mask = contains(geom, xx, yy)

    france_da = xr.DataArray(
        france_mask,
        dims=("lat", "lon"),
        coords={"lat": sub["lat"], "lon": sub["lon"]},
    )

    # Supprime explicitement les cellules marines codées à 0.
    valid_signal = sub["P_fav"].max(("month", "hour"), skipna=True) > 0
    spatial_mask = france_da & valid_signal

    p = (
        sub["P_fav"]
        .where(spatial_mask)
        .mean(("lat", "lon"), skipna=True)
    )

    solar = xr.Dataset()
    for name in (
        "sunrise_hour",
        "sunset_hour",
        "civil_dawn_hour",
        "civil_dusk_hour",
    ):
        if name in sub:
            solar[name] = (
                sub[name]
                .where(france_da)
                .mean(("lat", "lon"), skipna=True)
            )

    return p, solar


def figure2(hour_old, hour_recent, output, region_bbox, region_name, months=None):
    old = xr.open_dataset(hour_old)
    recent = xr.open_dataset(hour_recent)

    try:
        bbox = _parse_bbox(region_bbox)
        po, so = _regional_hour_month(old, bbox, months=months)
        pr, sr = _regional_hour_month(recent, bbox, months=months)

        po, pr = xr.align(po, pr, join="exact")
        diff = pr - po

        months_v = po["month"].values
        hours = po["hour"].values

        A = po.transpose("month", "hour").values
        B = pr.transpose("month", "hour").values
        D = diff.transpose("month", "hour").values

        # Classes volontairement resserrées près de 1 :
        # avec WBGT<28 °C, la majorité des heures reste favorable.
        prob_bounds = np.array(
            [0.90, 0.94, 0.96, 0.98, 0.99, 0.995, 1.0001]
        )
        prob_cmap = mcolors.ListedColormap(
            ["#7E1F2D", "#C5524B", "#E99C83",
             "#F3D9B1", "#A9D5C5", "#3D8F88"]
        )
        prob_norm = mcolors.BoundaryNorm(
            prob_bounds, prob_cmap.N, clip=True
        )

        diff_bounds = np.array(
            [-0.060, -0.040, -0.030, -0.020,
             -0.010, -0.005, 0.0, 0.005]
        )
        diff_cmap = mcolors.ListedColormap(
            ["#8B1E2D", "#B8323C", "#D85C52",
             "#EB9177", "#F4C8B5", "#F5F1EA", "#7FAFD0"]
        )
        diff_norm = mcolors.BoundaryNorm(
            diff_bounds, diff_cmap.N, clip=True
        )

        fig = plt.figure(figsize=(15.4, 6.0))
        gs = fig.add_gridspec(
            2, 3,
            height_ratios=[1.0, CBAR_ROW],
            hspace=0.25,
            wspace=0.10,
        )

        axes = [
            fig.add_subplot(gs[0, 0]),
            fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[0, 2]),
        ]
        cax_prob = fig.add_subplot(gs[1, 0:2])
        cax_diff = fig.add_subplot(gs[1, 2])

        extent = [
            hours.min() - 0.5, hours.max() + 0.5,
            months_v.min() - 0.5, months_v.max() + 0.5,
        ]

        im0 = axes[0].imshow(
            A, origin="lower", aspect="auto", extent=extent,
            cmap=prob_cmap, norm=prob_norm, interpolation="nearest"
        )
        im1 = axes[1].imshow(
            B, origin="lower", aspect="auto", extent=extent,
            cmap=prob_cmap, norm=prob_norm, interpolation="nearest"
        )
        im2 = axes[2].imshow(
            D, origin="lower", aspect="auto", extent=extent,
            cmap=diff_cmap, norm=diff_norm, interpolation="nearest"
        )

        def draw_solar(ax, solar):
            if "civil_dawn_hour" in solar:
                ax.plot(
                    solar["civil_dawn_hour"].values, months_v,
                    color=COL_TWILIGHT, linewidth=1.0, linestyle="--"
                )
            if "sunrise_hour" in solar:
                ax.plot(
                    solar["sunrise_hour"].values, months_v,
                    color=COL_SOLAR, linewidth=1.3
                )
            if "sunset_hour" in solar:
                ax.plot(
                    solar["sunset_hour"].values, months_v,
                    color=COL_SOLAR, linewidth=1.3
                )
            if "civil_dusk_hour" in solar:
                ax.plot(
                    solar["civil_dusk_hour"].values, months_v,
                    color=COL_TWILIGHT, linewidth=1.0, linestyle="--"
                )

        draw_solar(axes[0], so)
        draw_solar(axes[1], sr)
        draw_solar(axes[2], sr)

        solar_handles = [
            Line2D([0], [0], color=COL_SOLAR, linewidth=1.6),
            Line2D([0], [0], color=COL_TWILIGHT, linewidth=1.3, linestyle="--"),
        ]
        fig.legend(
            solar_handles,
            ["Sunrise / sunset (solar elevation 0°)",
             "Civil dawn / dusk (solar elevation −6°)"],
            loc="upper center", ncol=2, frameon=False,
            bbox_to_anchor=(0.5, 1.0),
        )

        old_lab = old.attrs.get("label", Path(hour_old).stem)
        rec_lab = recent.attrs.get("label", Path(hour_recent).stem)

        axes[0].set_title(f"a. {old_lab}", loc="left")
        axes[1].set_title(f"b. {rec_lab}", loc="left")
        axes[2].set_title(f"c. {rec_lab} − {old_lab}", loc="left")

        month_labels = {
            4: "Apr.", 5: "May", 6: "Jun.",
            7: "Jul.", 8: "Aug.", 9: "Sep.", 10: "Oct."
        }

        for i, ax in enumerate(axes):
            ax.set_xlabel("Local hour", labelpad=4)
            ax.set_xticks(
                np.arange(int(hours.min()), int(hours.max()) + 1, 3)
            )
            ax.set_yticks(months_v)
            if i == 0:
                ax.set_yticklabels(
                    [month_labels.get(int(m), str(int(m))) for m in months_v]
                )
            else:
                ax.set_yticklabels([])
            ax.spines[["top", "right"]].set_visible(False)

        axes[0].set_ylabel("Month")

        cb1 = fig.colorbar(
            im1, cax=cax_prob, orientation="horizontal",
            boundaries=prob_bounds,
            ticks=[0.90, 0.94, 0.96, 0.98, 0.99, 0.995, 1.0],
        )
        cb1.ax.set_xticklabels(
            ["90", "94", "96", "98", "99", "99.5", "100"]
        )
        cb1.set_label(
            r"$P(WBGT < T_c \mid hour)$ (%)"
        )

        cb2 = fig.colorbar(
            im2, cax=cax_diff, orientation="horizontal",
            boundaries=diff_bounds,
            ticks=[-0.06, -0.04, -0.02, -0.01, 0.0, 0.005],
        )
        cb2.set_label("Probability change (0.01 = 1 percentage point)")

        threshold = recent.attrs.get(
            "wbgt_main",
            old.attrs.get("wbgt_main", "?")
        )

        fig.subplots_adjust(
            left=0.06, right=0.975,
            bottom=0.13, top=0.88,
        )
        _save_figure(fig, output)

    finally:
        old.close()
        recent.close()

def _annual_ld(path: Path, months: list[int], wbgt_main: float):
    ds = xr.open_dataset(path)
    try:
        ds = _season_select(ds, months)
        thr = np.asarray(ds["thr"].values, dtype=float)
        ki = int(np.argmin(np.abs(thr - wbgt_main)))
        if abs(thr[ki] - wbgt_main) > 1e-4:
            raise ValueError(f"Seuil {wbgt_main} absent de {path}")

        # Somme du nombre d'heures favorables sur tous les jours de la saison.
        fd = ds["n_fav_day"].isel(thr=ki).sum(("month", "hour"), skipna=True)
        fk = ds["n_fav_dark"].isel(thr=ki).sum(("month", "hour"), skipna=True)
        tot = fd + fk
        ld = xr.where(tot > 0, fk / tot, np.nan)
        year = int(ds.attrs.get("year", Path(path).stem.split("_")[-1]))
        return year, ld.load()
    finally:
        ds.close()


def compute_ld_trends(annual_dir, cache_path, months, wbgt_main, year_start, year_end, force=False):
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        print(f"[LD] cache -> {cache_path}")
        return cache_path

    arrays, years = [], []
    for y in range(year_start, year_end + 1):
        path = Path(annual_dir) / f"annual_{y}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        year, ld = _annual_ld(path, months, wbgt_main)
        years.append(year)
        arrays.append(ld)
        print(f"[LD] {year}")

    ref = arrays[0]
    for a, y in zip(arrays[1:], years[1:]):
        if a.shape != ref.shape or not np.array_equal(a["lat"], ref["lat"]) or not np.array_equal(a["lon"], ref["lon"]):
            raise ValueError(f"Grille annuelle LD différente pour {y}")

    Y = np.asarray(years, dtype=float)
    cube = np.stack([a.values for a in arrays], axis=0)  # year, lat, lon
    nlat, nlon = cube.shape[1:]
    slope = np.full((nlat, nlon), np.nan, dtype=np.float32)
    pval = np.full((nlat, nlon), np.nan, dtype=np.float32)

    # 106x156 ~= 16k pixels : boucle raisonnable et transparente.
    for i in range(nlat):
        for j in range(nlon):
            v = cube[:, i, j]
            ok = np.isfinite(v)
            if ok.sum() < max(10, int(0.8 * len(Y))):
                continue
            yy = Y[ok]
            vv = v[ok]
            if np.allclose(vv, vv[0], equal_nan=True):
                slope[i, j] = 0.0
                pval[i, j] = 1.0
                continue
            slope[i, j] = float(theilslopes(vv, yy)[0])
            pval[i, j] = float(kendalltau(yy, vv, nan_policy="omit").pvalue)

    out = xr.Dataset(
        data_vars={
            "slope_ld": (("lat", "lon"), slope),
            "p_ld": (("lat", "lon"), pval),
        },
        coords={"lat": ref["lat"].values, "lon": ref["lon"].values},
        attrs={
            "definition": "LD = H_fav_dark / H_fav_tot",
            "slope_units": "fraction per year",
            "trend": "Theil-Sen slope; Mann-Kendall p-value via Kendall tau vs time",
            "years": f"{min(years)}-{max(years)}",
            "months": ",".join(map(str, months)),
            "wbgt_main": wbgt_main,
        },
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(cache_path, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    print(f"[LD] tendances -> {cache_path}")
    return cache_path



# -----------------------------------------------------------------------------
# Tendances H_fav_day génériques pour les sensibilités aux seuils
# -----------------------------------------------------------------------------
def _annual_hday(path: Path, months: list[int], wbgt_threshold: float):
    """
    H_fav_day saisonnier moyen, en heures favorables diurnes par jour.

    n_fav_day est un compteur (jour × heure) ; on somme mois × heure puis
    on divise par le nombre total de jours de la saison.
    """
    ds = xr.open_dataset(path)
    try:
        ds = _season_select(ds, months)
        thr = np.asarray(ds["thr"].values, dtype=float)
        ki = int(np.argmin(np.abs(thr - wbgt_threshold)))
        if abs(thr[ki] - wbgt_threshold) > 1e-4:
            raise ValueError(f"Seuil {wbgt_threshold} absent de {path}")

        fav = ds["n_fav_day"].isel(thr=ki).sum(("month", "hour"), skipna=True)
        ndays = ds["n_days"].sum("month", skipna=True)
        hday = xr.where(ndays > 0, fav / ndays, np.nan)

        year = int(ds.attrs.get("year", Path(path).stem.split("_")[-1]))
        return year, hday.load()
    finally:
        ds.close()


def _spatial_trend_cube(arrays, years, slope_scale=1.0):
    """
    Theil-Sen + p Kendall/MK pixel par pixel.

    slope_scale=10 transforme une pente /an en /décennie.
    """
    ref = arrays[0]
    for a, y in zip(arrays[1:], years[1:]):
        if (
            a.shape != ref.shape
            or not np.array_equal(a["lat"], ref["lat"])
            or not np.array_equal(a["lon"], ref["lon"])
        ):
            raise ValueError(f"Grille annuelle différente pour {y}")

    Y = np.asarray(years, dtype=float)
    cube = np.stack([a.values for a in arrays], axis=0)
    nlat, nlon = cube.shape[1:]

    slope = np.full((nlat, nlon), np.nan, dtype=np.float32)
    pval = np.full((nlat, nlon), np.nan, dtype=np.float32)

    nmin = max(10, int(0.8 * len(Y)))

    for i in range(nlat):
        for j in range(nlon):
            v = cube[:, i, j]
            ok = np.isfinite(v)
            if ok.sum() < nmin:
                continue

            yy = Y[ok]
            vv = v[ok]

            if np.allclose(vv, vv[0], equal_nan=True):
                slope[i, j] = 0.0
                pval[i, j] = 1.0
                continue

            slope[i, j] = float(theilslopes(vv, yy)[0]) * slope_scale
            pval[i, j] = float(
                kendalltau(yy, vv, nan_policy="omit").pvalue
            )

    return ref, slope, pval


def compute_hday_trends(
    annual_dir,
    cache_path,
    months,
    wbgt_threshold,
    year_start,
    year_end,
    force=False,
):
    """
    Tendances H_fav_day à un seuil WBGT donné.
    Sortie slope_hfavday en h/jour/décennie pour rester cohérent avec trends_MJJAS.nc.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        print(f"[Hday T{wbgt_threshold:g}] cache -> {cache_path}")
        return cache_path

    arrays, years = [], []
    for y in range(year_start, year_end + 1):
        path = Path(annual_dir) / f"annual_{y}.nc"
        if not path.exists():
            raise FileNotFoundError(path)

        year, hday = _annual_hday(path, months, wbgt_threshold)
        years.append(year)
        arrays.append(hday)

    ref, slope, pval = _spatial_trend_cube(arrays, years, slope_scale=10.0)

    out = xr.Dataset(
        data_vars={
            "slope_hfavday": (("lat", "lon"), slope),
            "p_hfavday": (("lat", "lon"), pval),
        },
        coords={
            "lat": ref["lat"].values,
            "lon": ref["lon"].values,
        },
        attrs={
            "definition": "seasonal mean favourable daylight hours per day",
            "slope_units": "h/day/decade",
            "trend": "Theil-Sen slope; Mann-Kendall p-value via Kendall tau vs time",
            "years": f"{min(years)}-{max(years)}",
            "months": ",".join(map(str, months)),
            "wbgt_threshold": float(wbgt_threshold),
        },
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(
        cache_path,
        encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars},
    )
    print(f"[Hday T{wbgt_threshold:g}] tendances -> {cache_path}")
    return cache_path


def _shared_trend_norm(arrays):
    """Norme commune centrée sur zéro pour plusieurs cartes Hday."""
    vals = []
    for a in arrays:
        x = np.asarray(a, dtype=float)
        vals.append(x[np.isfinite(x)])
    finite = np.concatenate([x for x in vals if x.size])

    neg = abs(float(np.nanpercentile(finite, 1)))
    pos = abs(float(np.nanpercentile(finite, 99)))
    vmax = max(pos, neg * 0.08, 0.05)
    vmin = -max(neg, vmax * 0.15)
    return mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)


# -----------------------------------------------------------------------------
# Figure 3 : tendances Hday + LD
# -----------------------------------------------------------------------------

def _plot_raster_cartopy(
    ax,
    lon,
    lat,
    z,
    title,
    cbar_label,
    cmap,
    worsening_negative=True,
    p=None,
    label_left=True,
):
    z = _mask_to_metropolitan_france(lon, lat, z)
    norm = _trend_norm(z, worsening_negative=worsening_negative)

    _setup_france_map(
        ax,
        title,
        label_left=label_left,
        label_bottom=True,
    )
    m = ax.pcolormesh(
        lon,
        lat,
        z,
        transform=PC,
        shading="nearest",
        cmap=cmap,
        norm=norm,
        zorder=3,
    )

    # La significativité détaillée est en Figure S4.
    # Ici : simple contour discret des zones p < 0.05.
    if p is not None:
        p_masked = _mask_to_metropolitan_france(lon, lat, p)
        sig = np.where(
            np.isfinite(p_masked),
            (p_masked < 0.05).astype(float),
            np.nan,
        )
        try:
            ax.contour(
                lon,
                lat,
                sig,
                levels=[0.5],
                colors="#3C3C3C",
                linewidths=0.45,
                alpha=0.62,
                transform=PC,
                zorder=5,
            )
        except Exception:
            pass

    return m



# Positions approximatives (lon, lat) des étiquettes de régions et de pays.
REGION_LABEL_POS = {
    "HDF": (2.75, 49.95), "NOR": (0.05, 49.05), "IDF": (2.45, 48.72),
    "GES": (5.55, 48.65), "BRE": (-2.95, 48.15), "PDL": (-0.85, 47.40),
    "CVL": (1.70, 47.45), "BFC": (4.95, 47.15), "NAQ": (0.15, 45.30),
    "ARA": (4.55, 45.40), "OCC": (2.25, 43.75), "PACA": (6.15, 44.05),
    "COR": (9.65, 42.95),
}
COUNTRY_LABEL_POS = {
    "United Kingdom": (-1.9, 51.62), "Belgium": (4.75, 50.75),
    "Germany": (8.45, 49.85), "Switzerland": (7.85, 46.85),
    "Italy": (8.75, 45.10), "Spain": (-2.0, 41.75),
}


def _annotate_france_map(ax, regions=True, countries=True, scalebar=True,
                         scalebar_km=200, scalebar_at=(-4.9, 41.25)):
    """Étiquettes de régions (abréviations), noms de pays et barre d'échelle."""
    halo = [pe.withStroke(linewidth=2.6, foreground="white")]
    if regions:
        for abbr, (lo, la) in REGION_LABEL_POS.items():
            ax.text(lo, la, abbr, transform=PC, ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="#262626",
                    path_effects=halo, zorder=12)
    if countries:
        for name, (lo, la) in COUNTRY_LABEL_POS.items():
            ax.text(lo, la, name, transform=PC, ha="center", va="center",
                    fontsize=10.0, style="italic", color="#6B6B6B",
                    path_effects=halo, zorder=12)
    if scalebar:
        lo0, la0 = scalebar_at
        dlon = scalebar_km / (111.32 * math.cos(math.radians(la0)))
        ax.plot([lo0, lo0 + dlon], [la0, la0], transform=PC,
                color="#1E1E1E", linewidth=3.0, solid_capstyle="butt", zorder=13)
        for x in (lo0, lo0 + dlon / 2.0, lo0 + dlon):
            ax.plot([x, x], [la0 - 0.07, la0 + 0.07], transform=PC,
                    color="#1E1E1E", linewidth=1.0, zorder=13)
        ax.text(lo0 + dlon / 2.0, la0 + 0.17, f"{scalebar_km} km",
                transform=PC, ha="center", va="bottom", fontsize=10.0,
                color="#1E1E1E", path_effects=halo, zorder=13)


def figure3(trends_path, ld_trends_path, output, outline_cache=None):
    tr = xr.open_dataset(trends_path)
    ld = xr.open_dataset(ld_trends_path)

    try:
        tr, ld = xr.align(tr, ld, join="exact")

        h = _minutes_per_decade(tr["slope_hfavday"].values)
        p_h = tr["p_hfavday"].values
        l = _pp_per_decade(ld["slope_ld"].values)
        p_l = ld["p_ld"].values
        lon, lat = tr["lon"].values, tr["lat"].values

        fig = plt.figure(figsize=(14.2, 6.65))
        gs = fig.add_gridspec(
            2, 2,
            height_ratios=[1.0, CBAR_ROW],
            hspace=0.15,
            wspace=0.11,
        )

        ax0 = fig.add_subplot(gs[0, 0], projection=FRANCE_CRS)
        ax1 = fig.add_subplot(gs[0, 1], projection=FRANCE_CRS)
        cax0 = fig.add_subplot(gs[1, 0])
        cax1 = fig.add_subplot(gs[1, 1])

        m0 = _plot_raster_cartopy(
            ax0, lon, lat, h,
            "a. Favourable daylight time",
            "min day$^{-1}$ decade$^{-1}$",
            cmap=CMAP_LOSS_GAIN,
            worsening_negative=True,
            p=p_h,
            label_left=True,
        )
        m1 = _plot_raster_cartopy(
            ax1, lon, lat, l,
            "b. Lighting Dependency (LD)",
            "percentage points decade$^{-1}$",
            cmap=CMAP_LD,
            worsening_negative=False,
            p=p_l,
            label_left=False,
        )
        _annotate_france_map(ax0, regions=True, countries=True, scalebar=True)
        _annotate_france_map(ax1, regions=True, countries=True, scalebar=True)

        cb0 = fig.colorbar(
            m0, cax=cax0, orientation="horizontal", extend="both"
        )
        cb0.set_label(
            r"Trend in $H_{fav,day}$ (min day$^{-1}$ decade$^{-1}$)"
        )

        cb1 = fig.colorbar(
            m1, cax=cax1, orientation="horizontal", extend="both"
        )
        cb1.set_label(
            r"Trend in LD (percentage points decade$^{-1}$)"
        )

        fig.subplots_adjust(
            left=0.06, right=0.97,
            bottom=0.12, top=0.96,
        )
        _save_figure(fig, output)

    finally:
        tr.close()
        ld.close()


def figure4(cross_path, output, outdoor_only=True):
    df = load_cross(cross_path, outdoor_only=outdoor_only)

    if "reg_nom" not in df.columns:
        raise KeyError("reg_nom absent du Parquet Data ES")

    df = df.dropna(
        subset=["reg_nom", "slope_hfavday"]
    ).copy()
    df["trend_min_decade"] = _minutes_per_decade(
        df["slope_hfavday"].values
    )

    med = (
        df.groupby("reg_nom")["trend_min_decade"]
        .median()
        .sort_values()
    )
    order = med.index.tolist()

    arrays = [
        df.loc[df["reg_nom"] == r, "trend_min_decade"]
        .dropna().values
        for r in order
    ]
    counts = [len(a) for a in arrays]
    labels = [
        f"{r}  ·  n={n:,}".replace(",", " ")
        for r, n in zip(order, counts)
    ]

    fig, ax = plt.subplots(
        figsize=(11.0, max(6.2, 0.49 * len(order) + 1.8))
    )

    bp = ax.boxplot(
        arrays,
        vert=False,
        showfliers=False,
        whis=(5, 95),
        patch_artist=True,
        widths=0.58,
        medianprops={"color": "#6D1F2B", "linewidth": 1.5},
        whiskerprops={"color": "#777777", "linewidth": 0.75},
        capprops={"color": "#777777", "linewidth": 0.75},
        boxprops={"edgecolor": "#9B4A42", "linewidth": 0.8},
    )
    for box in bp["boxes"]:
        box.set_facecolor("#E9A093")
        box.set_alpha(0.72)

    y = np.arange(1, len(labels) + 1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    nat_med = float(np.nanmedian(df["trend_min_decade"].values))

    ax.axvline(
        0, color="#333333",
        linewidth=0.9, linestyle="--", zorder=0
    )
    ax.axvline(
        nat_med, color="#A65B33",
        linewidth=1.15, linestyle="-", alpha=0.95, zorder=0,
        label="National facility-weighted median"
    )

    xmin = float(np.nanpercentile(df["trend_min_decade"], 0.2))
    xmin = min(xmin, -0.5)
    margin = 0.04 * abs(xmin)
    ax.set_xlim(xmin - margin, max(0.08, margin * 0.5))

    ax.grid(axis="x", linewidth=0.42, alpha=0.21)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.set_xlabel(
        r"Trend in $H_{fav,day}$ (min day$^{-1}$ decade$^{-1}$)"
    )

    ax.legend(frameon=False, loc="lower left", fontsize=10.0)
    fig.tight_layout(rect=(0, 0.01, 1, 0.99))
    _save_figure(fig, output)

def _lighting_status(df: pd.DataFrame) -> pd.Series:
    if "lit_status" in df.columns:
        s = df["lit_status"].fillna("unknown").astype(str).str.lower()
    elif "equip_eclair" in df.columns:
        raw = df["equip_eclair"]
        s = raw.fillna("unknown").astype(str).str.strip().str.lower()
        s = s.replace({
            "oui": "yes", "vrai": "yes", "true": "yes", "1": "yes",
            "non": "no", "faux": "no", "false": "no", "0": "no",
        })
    else:
        return pd.Series("unknown", index=df.index)

    return s.where(s.isin(["yes", "no"]), "unknown")




def figure5(
    cross_path,
    output,
    outdoor_only=True,
    exposure_quantile=0.80,
):
    df = load_cross(cross_path, outdoor_only=outdoor_only)

    if "reg_nom" not in df.columns:
        raise KeyError("reg_nom absent du Parquet Data ES")

    df = df.dropna(
        subset=["reg_nom", "slope_hfavday", "lon", "lat"]
    ).copy()

    glon, glat = _grid_indices(df["lon"].values, df["lat"].values)
    df["grid_lon"] = glon
    df["grid_lat"] = glat
    df["loss_min_decade"] = -_minutes_per_decade(
        df["slope_hfavday"].values
    )
    df["lighting"] = _lighting_status(df)

    cells = (
        df.groupby(["grid_lon", "grid_lat"], as_index=False)
        .agg(loss_min_decade=("loss_min_decade", "median"))
    )
    q = float(
        cells["loss_min_decade"].quantile(exposure_quantile)
    )
    df["high_exposure"] = df["loss_min_decade"] >= q

    total = df.groupby("reg_nom").size().rename("n_total")
    high = (
        df.loc[df["high_exposure"]]
        .groupby(["reg_nom", "lighting"])
        .size()
        .unstack(fill_value=0)
    )
    for col in ("yes", "no", "unknown"):
        if col not in high.columns:
            high[col] = 0

    high = high[["yes", "no", "unknown"]].reindex(
        total.index, fill_value=0
    )

    pct = high.div(total, axis=0) * 100.0
    pct["total_high"] = pct.sum(axis=1)
    pct = pct.sort_values("total_high")

    fig, ax = plt.subplots(
        figsize=(10.8, max(6.2, 0.49 * len(pct) + 1.8))
    )

    left = np.zeros(len(pct))
    y = np.arange(len(pct))

    style = {
        "yes": ("Lit", "#3C8D83"),
        "no": ("Unlit", "#C95A47"),
    }

    handles = []
    labels_leg = []

    for col in ("yes", "no"):
        lab, color = style[col]
        vals = pct[col].values
        bars = ax.barh(
            y, vals, left=left,
            label=lab, color=color,
            edgecolor="white", linewidth=0.45, height=0.66
        )
        for yi, (x0, v) in enumerate(zip(left, vals)):
            if v >= 6.0:
                ax.text(x0 + v / 2.0, yi, f"{v:.1f}%", va="center",
                        ha="center", fontsize=10.0, color="white",
                        fontweight="semibold")
        handles.append(bars[0])
        labels_leg.append(lab)
        left += vals

    # Audit R1 : total affiché pour chaque région (0 % compris) ; les
    # partitions < 4 % (non étiquetables dans la barre) sont détaillées.
    for yi, (val, lit_v, unlit_v) in enumerate(zip(
            pct["total_high"].values, pct["yes"].values, pct["no"].values)):
        txt = f"Total {val:.1f}%"
        if (0 < lit_v < 6.0) or (0 < unlit_v < 6.0):
            txt += f" (lit {lit_v:.1f}%, unlit {unlit_v:.1f}%)"
        ax.text(val + 0.5, yi, txt, va="center", ha="left",
                fontsize=9.8, color="#444444")

    ax.set_yticks(y)
    ax.set_yticklabels(pct.index)

    xmax = max(10.0, float(pct["total_high"].max()) * 1.45)
    ax.set_xlim(0, xmax)

    ax.set_xlabel(
        "Share of all outdoor facilities in region (%)"
    )

    ax.grid(axis="x", linewidth=0.42, alpha=0.20)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.legend(
        handles, labels_leg,
        title="Lighting",
        frameon=False, ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.60, 0.012),
    )

    fig.subplots_adjust(
        left=0.255, right=0.965,
        bottom=0.15, top=0.98,
    )

    print(
        f"[figure5] seuil forte exposition = "
        f"{q:.3f} min/jour/décennie"
    )
    _save_figure(fig, output)


SPORT_PATTERNS = {
    "Football": r"\bfootball\b",
    "Tennis": r"\btennis\b",
    "Rugby": r"\brugby\b",
    "Athlétisme": r"athl[ée]t",
    "Basket-ball": r"basket",
    "Handball": r"handball",
    "Pétanque": r"p[ée]tanque",
    "Équitation": r"[ée]quitation|sport [ée]questre|horse",
}

# English labels used only for plotting; classification keys/regexes remain unchanged.
SPORT_DISPLAY = {
    "Football": "Football (soccer)",
    "Tennis": "Tennis",
    "Rugby": "Rugby",
    "Athlétisme": "Athletics",
    "Basket-ball": "Basketball",
    "Handball": "Handball",
    "Pétanque": "Pétanque (boules)",
    "Équitation": "Equestrian",
}



def _sport_memberships(df: pd.DataFrame, min_n=300):
    if "aps_name" not in df.columns:
        raise KeyError("aps_name absent du Parquet Data ES")

    aps = df["aps_name"].fillna("").astype(str)
    out = {}

    for sport, pattern in SPORT_PATTERNS.items():
        mask = aps.str.contains(pattern, case=False, regex=True, na=False)
        sub = df.loc[mask].copy()
        if len(sub) >= min_n:
            out[sport] = sub

    if not out:
        raise ValueError(
            "Aucune catégorie sportive ne dépasse le seuil minimal "
            f"de {min_n} équipements."
        )
    return out




def figure6(
    cross_path,
    output,
    outdoor_only=True,
    exposure_quantile=0.80,
    sport_min_n=300,
):
    df = load_cross(cross_path, outdoor_only=outdoor_only)
    df = df.dropna(
        subset=["slope_hfavday", "lon", "lat", "reg_nom"]
    ).copy()

    df["trend_min_decade"] = _minutes_per_decade(
        df["slope_hfavday"].values
    )
    df["loss_min_decade"] = -df["trend_min_decade"]
    df["lighting"] = _lighting_status(df)

    glon, glat = _grid_indices(df["lon"].values, df["lat"].values)
    df["grid_lon"] = glon
    df["grid_lat"] = glat

    cells = (
        df.groupby(["grid_lon", "grid_lat"], as_index=False)
        .agg(loss_min_decade=("loss_min_decade", "median"))
    )
    q = float(
        cells["loss_min_decade"].quantile(exposure_quantile)
    )
    df["high_exposure"] = df["loss_min_decade"] >= q

    sports = _sport_memberships(df, min_n=sport_min_n)

    # Ordre des sports : plus forte contraction médiane en premier.
    medians = {
        sport: float(np.nanmedian(sub["trend_min_decade"]))
        for sport, sub in sports.items()
    }
    order = sorted(medians, key=medians.get)

    # -----------------------------------------------------------------
    # A. Quotient de localisation région × sport.
    # LQ = (part du sport dans la région / part de tous les équipements
    #      dans la région). LQ>1 = surreprésentation.
    # -----------------------------------------------------------------
    regions = [
        r for r in METRO_REGIONS
        if r in set(df["reg_nom"].dropna().unique())
    ]
    regions = sorted(regions)

    n_all = len(df)
    n_region = df["reg_nom"].value_counts()

    lq = pd.DataFrame(index=order, columns=regions, dtype=float)

    for sport in order:
        sub = sports[sport]
        n_sport = len(sub)
        counts = sub["reg_nom"].value_counts()

        for region in regions:
            observed_share = counts.get(region, 0) / max(n_sport, 1)
            expected_share = n_region.get(region, 0) / max(n_all, 1)
            lq.loc[sport, region] = (
                observed_share / expected_share
                if expected_share > 0 else np.nan
            )

    # CSV utilisable ensuite comme tableau supplémentaire.
    output = Path(output)
    lq_csv = output.with_name(output.stem + "_location_quotient.csv")
    lq.to_csv(lq_csv, encoding="utf-8-sig")
    print(f"[figure6] table LQ -> {lq_csv}")

    # Log2(LQ) pour une échelle symétrique autour de LQ=1.
    lq_plot = np.log2(
        np.clip(lq.to_numpy(dtype=float), 0.25, 4.0)
    )

    lq_cmap = LinearSegmentedColormap.from_list(
        "lq",
        ["#3C78A8", "#A9C7DD", "#F6F3EC", "#E7A087", "#A93F3A"],
    )
    lq_norm = mcolors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)

    # -----------------------------------------------------------------
    # Layout : heatmap pleine largeur, puis les deux analyses sportives.
    # -----------------------------------------------------------------
    fig = plt.figure(figsize=(15.0, 10.2))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[0.82, 1.18],
        hspace=0.34,
        wspace=0.28,
    )

    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    im = axA.imshow(
        lq_plot,
        aspect="auto",
        cmap=lq_cmap,
        norm=lq_norm,
        interpolation="nearest",
    )

    axA.set_yticks(np.arange(len(order)))
    axA.set_yticklabels([SPORT_DISPLAY.get(x, x) for x in order])

    axA.set_xticks(np.arange(len(regions)))
    axA.set_xticklabels(
        [REGION_ABBR.get(r, r) for r in regions],
        rotation=0,
        fontsize=10.2,
    )
    _set_panel_title(
        axA,
        "a. Regional location quotient (LQ)",
    )
    axA.set_xlabel("Region")
    axA.set_ylabel("Activity")

    cbarA = fig.colorbar(
        im, ax=axA,
        orientation="horizontal",
        pad=0.25, fraction=0.055, shrink=0.72,
        ticks=[-2, -1, 0, 1, 2],
    )
    cbarA.ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    cbarA.set_label(
        "Location quotient (1 = proportional to the national facility network)"
    )

    # -----------------------------------------------------------------
    # B. Distribution de l'exposition.
    # -----------------------------------------------------------------
    arrays = [
        sports[s]["trend_min_decade"].dropna().values
        for s in order
    ]

    bp = axB.boxplot(
        arrays,
        vert=False,
        showfliers=False,
        whis=(5, 95),
        patch_artist=True,
        widths=0.60,
        medianprops={"color": "#6D1F2B", "linewidth": 1.5},
        whiskerprops={"color": "#777777", "linewidth": 0.8},
        capprops={"color": "#777777", "linewidth": 0.8},
        boxprops={"edgecolor": "#9B4A42", "linewidth": 0.8},
    )

    for box in bp["boxes"]:
        box.set_facecolor("#E9A093")
        box.set_alpha(0.72)

    y = np.arange(1, len(order) + 1)
    labels = [
        f"{SPORT_DISPLAY.get(s, s)} · n={len(sports[s]):,}"
        for s in order
    ]
    axB.set_yticks(y)
    axB.set_yticklabels(labels)
    axB.invert_yaxis()

    axB.axvline(
        0, color="#333333", linestyle="--", linewidth=0.9
    )
    xmin = min(
        float(np.nanpercentile(df["trend_min_decade"], 0.2)),
        -0.5,
    )
    axB.set_xlim(xmin - 0.2, 0.08)

    axB.grid(axis="x", linewidth=0.45, alpha=0.22)
    axB.spines[["top", "right", "left"]].set_visible(False)
    axB.tick_params(axis="y", length=0)
    axB.set_xlabel(
        r"Trend in $H_{fav,day}$ (min day$^{-1}$ decade$^{-1}$)"
    )
    _set_panel_title(
        axB,
        "b. Climate exposure by activity",
    )

    # -----------------------------------------------------------------
    # C. Forte exposition × éclairage.
    # -----------------------------------------------------------------
    rows = []
    for sport in order:
        sub = sports[sport]
        total = len(sub)
        high = sub.loc[sub["high_exposure"]]
        status = high["lighting"].value_counts()

        rows.append({
            "sport": sport,
            "yes": 100.0 * status.get("yes", 0) / total,
            "no": 100.0 * status.get("no", 0) / total,
            "unknown": 100.0 * status.get("unknown", 0) / total,
        })

    tab = pd.DataFrame(rows).set_index("sport").reindex(order)
    left = np.zeros(len(tab))
    yy = np.arange(len(tab))

    style = {
        "yes": ("Lit", "#3C8D83"),
        "no": ("Unlit", "#C95A47"),
        "unknown": ("Unknown", "#B7B7B7"),
    }

    handles = []
    labels_leg = []

    segs6 = []
    for col in ("yes", "no"):
        lab, color = style[col]
        vals = tab[col].values

        bars = axC.barh(
            yy, vals, left=left,
            label=lab, color=color,
            edgecolor="white", linewidth=0.45, height=0.64,
        )
        for yi, (x0, v) in enumerate(zip(left, vals)):
            if v >= 4.0:
                axC.text(x0 + v / 2.0, yi, f"{v:.1f}%", va="center",
                         ha="center", fontsize=9.5, color="white",
                         fontweight="semibold")
        handles.append(bars[0])
        labels_leg.append(lab)
        segs6.append(np.asarray(vals, dtype=float))
        left += vals

    # Audit R1 : toutes les partitions sont étiquetées ; les segments < 4 %
    # (trop étroits pour un libellé interne) sont détaillés après le total.
    for yi, tot in enumerate(left):
        lit_v, unlit_v = segs6[0][yi], segs6[1][yi]
        txt = f"{tot:.1f}%"
        if (0 < lit_v < 4.0) or (0 < unlit_v < 4.0):
            txt += f" (lit {lit_v:.1f}%, unlit {unlit_v:.1f}%)"
        axC.text(tot + 0.6, yi, txt, va="center", ha="left",
                 fontsize=9.5, color="#444444")
    axC.set_xlim(0, float(np.nanmax(left)) * 1.55)

    axC.set_yticks(yy)
    axC.set_yticklabels([SPORT_DISPLAY.get(x, x) for x in order])
    axC.invert_yaxis()

    axC.set_xlabel(
        "Share of all facilities in activity (%)"
    )
    _set_panel_title(
        axC,
        "c. High exposure and lighting",
    )
    axC.grid(axis="x", linewidth=0.45, alpha=0.22)
    axC.spines[["top", "right", "left"]].set_visible(False)
    axC.tick_params(axis="y", length=0)

    axC.legend(
        handles, labels_leg,
        frameon=False, ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
    )

    # Reserve explicit headroom for panel a; without this, the title can
    # touch the upper canvas boundary in the publication export.
    fig.subplots_adjust(
        left=0.165, right=0.975,
        bottom=0.10, top=0.94,
    )
    _save_figure(fig, output)


def figureS1(
    annual_dir,
    outdir,
    output,
    months,
    thresholds,
    year_start,
    year_end,
    force=False,
):
    datasets = []
    arrays = []

    for thr in thresholds:
        cache = Path(outdir) / f"hday_trends_MJJAS_T{thr:g}.nc"
        path = compute_hday_trends(
            annual_dir, cache, months, thr,
            year_start, year_end, force=force,
        )
        ds = xr.open_dataset(path)
        datasets.append(ds)
        arrays.append(
            _minutes_per_decade(ds["slope_hfavday"].values)
        )

    try:
        norm = _shared_trend_norm(arrays)

        fig = plt.figure(figsize=(14.0, 10.0))
        gs = fig.add_gridspec(
            3, 2,
            height_ratios=[1.0, 1.0, CBAR_ROW],
            hspace=0.12,
            wspace=0.09,
        )

        axes = [
            fig.add_subplot(gs[r, c], projection=FRANCE_CRS)
            for r in range(2)
            for c in range(2)
        ]
        cax = fig.add_subplot(gs[2, :])

        last = None

        for k, (ax, ds, z, thr) in enumerate(
            zip(axes, datasets, arrays, thresholds)
        ):
            lon = ds["lon"].values
            lat = ds["lat"].values
            z = _mask_to_metropolitan_france(lon, lat, z)

            row = k // 2
            col = k % 2

            panel_title = (
                f"{chr(97 + k)}. WBGT threshold = {thr:g} °C"
            )
            _setup_france_map(
                ax,
                title=None,
                label_left=(col == 0),
                label_bottom=(row == 1),
            )
            _set_panel_title(ax, panel_title)

            last = ax.pcolormesh(
                lon, lat, z,
                transform=PC,
                shading="nearest",
                cmap=CMAP_LOSS_GAIN,
                norm=norm,
                zorder=3,
            )

            p = _mask_to_metropolitan_france(
                lon, lat, ds["p_hfavday"].values
            )
            valid = np.isfinite(z)
            sig_loss = (
                valid & np.isfinite(p)
                & (p < 0.05) & (z < 0)
            )
            share = 100.0 * sig_loss.sum() / max(1, valid.sum())

            ax.text(
                0.02, 0.02,
                f"{share:.0f}% significant contraction",
                transform=ax.transAxes,
                fontsize=9.2,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.84,
                    pad=2.2,
                ),
                zorder=10,
            )

        cb = fig.colorbar(
            last, cax=cax,
            orientation="horizontal", extend="both"
        )
        cb.set_label(
            r"Trend in $H_{fav,day}$ (min day$^{-1}$ decade$^{-1}$)"
        )

        fig.subplots_adjust(
            left=0.065, right=0.965,
            bottom=0.08, top=0.97,
        )
        _save_figure(fig, output)

    finally:
        for ds in datasets:
            ds.close()


def figureS2(trends_mjjas, trends_amjjaso, output):
    a = xr.open_dataset(trends_mjjas)
    b = xr.open_dataset(trends_amjjaso)

    try:
        a, b = xr.align(a, b, join="exact")

        A = _minutes_per_decade(a["slope_hfavday"].values)
        B = _minutes_per_decade(b["slope_hfavday"].values)
        D = B - A

        norm_main = _shared_trend_norm([A, B])

        finite_d = D[np.isfinite(D)]
        dmax = float(np.nanpercentile(np.abs(finite_d), 99))
        dmax = max(dmax, 0.05)
        norm_diff = mcolors.TwoSlopeNorm(
            vmin=-dmax, vcenter=0.0, vmax=dmax
        )

        fig = plt.figure(figsize=(15.5, 6.35))
        gs = fig.add_gridspec(
            2, 3,
            height_ratios=[1.0, CBAR_ROW],
            hspace=0.16,
            wspace=0.10,
        )

        axes = [
            fig.add_subplot(gs[0, i], projection=FRANCE_CRS)
            for i in range(3)
        ]
        cax_main = fig.add_subplot(gs[1, 0:2])
        cax_diff = fig.add_subplot(gs[1, 2])

        lon = a["lon"].values
        lat = a["lat"].values

        im = None
        for i, (ax, z, title) in enumerate(
            zip(
                axes[:2],
                [A, B],
                [
                    "a. MJJAS (May–September)",
                    "b. AMJJASO (April–October)",
                ],
            )
        ):
            _setup_france_map(
                ax, title=None,
                label_left=(i == 0),
                label_bottom=True,
            )
            _set_panel_title(ax, title)
            zz = _mask_to_metropolitan_france(lon, lat, z)
            im = ax.pcolormesh(
                lon, lat, zz,
                transform=PC, shading="nearest",
                cmap=CMAP_LOSS_GAIN,
                norm=norm_main, zorder=3,
            )

        _setup_france_map(
            axes[2],
            title=None,
            label_left=False,
            label_bottom=True,
        )
        _set_panel_title(axes[2], "c. AMJJASO − MJJAS")
        DD = _mask_to_metropolitan_france(lon, lat, D)
        imd = axes[2].pcolormesh(
            lon, lat, DD,
            transform=PC, shading="nearest",
            cmap=CMAP_DIFF,
            norm=norm_diff, zorder=3,
        )

        cb1 = fig.colorbar(
            im, cax=cax_main,
            orientation="horizontal", extend="both"
        )
        cb1.set_label(
            r"Trend in $H_{fav,day}$ (min day$^{-1}$ decade$^{-1}$)"
        )

        cb2 = fig.colorbar(
            imd, cax=cax_diff,
            orientation="horizontal", extend="both"
        )
        cb2.set_label(
            r"Difference (min day$^{-1}$ decade$^{-1}$)"
        )

        fig.subplots_adjust(
            left=0.065, right=0.965,
            bottom=0.10, top=0.96,
        )
        _save_figure(fig, output)

    finally:
        a.close()
        b.close()


# -----------------------------------------------------------------------------
# Figure S3: sensitivity to the definition of natural daylight
# -----------------------------------------------------------------------------
def figureS3(s3_trends_path, output):
    """
    Figure S3 — sensitivity to the definition of natural daylight.

    a) solar elevation >= 0° (geometric horizon)
    b) solar elevation >= -6° (civil twilight; main-paper definition)
    c) difference between the two Theil-Sen slopes

    The input NetCDF must be generated by
    compute_s3_solar_sensitivity.py from hourly ERA5-Land.
    """
    path = Path(s3_trends_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path}\n"
            "Calculer d'abord la branche S3 :\n"
            "  python scripts/compute_s3_solar_sensitivity_v2.py"
        )

    ds = xr.open_dataset(path)

    try:
        required = {
            "slope_hday_solar0",
            "slope_hday_civil_m6",
            "delta_slope_0_minus_m6",
        }
        missing = required - set(ds.data_vars)
        if missing:
            raise KeyError(
                f"Variables S3 absentes : {sorted(missing)}"
            )

        lon = ds["lon"].values
        lat = ds["lat"].values

        # h/day/decade -> min/day/decade
        s0 = ds["slope_hday_solar0"].values * 60.0
        sm6 = ds["slope_hday_civil_m6"].values * 60.0
        delta = ds["delta_slope_0_minus_m6"].values * 60.0

        s0 = _mask_to_metropolitan_france(lon, lat, s0)
        sm6 = _mask_to_metropolitan_france(lon, lat, sm6)
        delta = _mask_to_metropolitan_france(lon, lat, delta)

        # Same scale for the two trend maps.
        norm_main = _shared_trend_norm([s0, sm6])

        # Much tighter scale for the sensitivity map.
        finite_d = delta[np.isfinite(delta)]
        if finite_d.size:
            dmax = float(
                np.nanpercentile(np.abs(finite_d), 99)
            )
        else:
            dmax = 0.05
        dmax = max(dmax, 0.05)

        norm_delta = mcolors.TwoSlopeNorm(
            vmin=-dmax,
            vcenter=0.0,
            vmax=dmax,
        )

        cmap_delta = LinearSegmentedColormap.from_list(
            "solar_definition_difference",
            [
                "#3C78A8",
                "#A9C8DC",
                "#F7F5EF",
                "#E8A18A",
                "#AE413B",
            ],
        )

        # -----------------------------------------------------------------
        # Layout:
        #   row 0 = maps
        #   row 1 = dedicated colorbars
        # Extra top space is deliberately reserved for panel titles.
        # -----------------------------------------------------------------
        fig = plt.figure(figsize=(16.0, 6.85))
        gs = fig.add_gridspec(
            2,
            3,
            height_ratios=[1.0, 0.055],
            hspace=0.19,
            wspace=0.11,
        )

        axes = [
            fig.add_subplot(gs[0, i], projection=FRANCE_CRS)
            for i in range(3)
        ]
        cax_main = fig.add_subplot(gs[1, 0:2])
        cax_delta = fig.add_subplot(gs[1, 2])

        panel_titles = [
            "a. Solar elevation ≥ 0°",
            "b. Solar elevation ≥ −6°",
            "c. Slope difference: 0° − (−6°)",
        ]

        im_main = None
        for i, (ax, z) in enumerate(
            zip(axes[:2], [s0, sm6])
        ):
            _setup_france_map(
                ax,
                title=None,
                label_left=(i == 0),
                label_bottom=True,
            )
            im_main = ax.pcolormesh(
                lon,
                lat,
                z,
                transform=PC,
                shading="nearest",
                cmap=CMAP_LOSS_GAIN,
                norm=norm_main,
                zorder=3,
            )

        _setup_france_map(
            axes[2],
            title=None,
            label_left=False,
            label_bottom=True,
        )
        im_delta = axes[2].pcolormesh(
            lon,
            lat,
            delta,
            transform=PC,
            shading="nearest",
            cmap=cmap_delta,
            norm=norm_delta,
            zorder=3,
        )

        for ax, title in zip(axes, panel_titles):
            _set_panel_title(ax, title)

        # -----------------------------------------------------------------
        # Colorbars: own row, same vertical distance from the maps.
        # -----------------------------------------------------------------
        cb_main = fig.colorbar(
            im_main,
            cax=cax_main,
            orientation="horizontal",
            extend="both",
        )
        cb_main.set_label(
            r"Trend in $H_{fav,day}$ "
            r"(min day$^{-1}$ decade$^{-1}$)",
            labelpad=7,
        )
        cb_main.ax.tick_params(labelsize=8)

        cb_delta = fig.colorbar(
            im_delta,
            cax=cax_delta,
            orientation="horizontal",
            extend="both",
        )
        cb_delta.set_label(
            r"Slope difference 0° − (−6°) "
            r"(min day$^{-1}$ decade$^{-1}$)",
            labelpad=7,
        )
        cb_delta.ax.tick_params(labelsize=8)

        # -----------------------------------------------------------------
        # Compact robustness statistics.
        # Do not report "same sign": near-zero slopes can flip sign without
        # materially changing the spatial pattern, and it weakens the message.
        # -----------------------------------------------------------------
        ok = (
            np.isfinite(s0)
            & np.isfinite(sm6)
            & np.isfinite(delta)
        )

        if np.any(ok):
            x = s0[ok]
            y = sm6[ok]
            d = delta[ok]

            if np.nanstd(x) > 0 and np.nanstd(y) > 0:
                r = float(np.corrcoef(x, y)[0, 1])
                r_txt = f"{r:.3f}"
            else:
                r_txt = "n.d."

            med_abs = float(np.nanmedian(np.abs(d)))
            p95_abs = float(np.nanpercentile(np.abs(d), 95))

            stats = (
                f"Robustesse : r spatial = {r_txt} · "
                f"|écart| médian = {med_abs:.2f} min/jour/décennie · "
                f"P95 = {p95_abs:.2f}"
            )
        else:
            stats = "Robustesse : statistiques indisponibles"

        threshold = ds.attrs.get("wbgt_threshold_C", 28)
        years = ds.attrs.get("years", "1991-2025")

        # Generous external margins so France never touches/crops the figure.
        fig.subplots_adjust(
            left=0.055,
            right=0.975,
            bottom=0.12,
            top=0.93,
        )

        _save_figure(fig, output)

    finally:
        ds.close()


def _significance_classes(slope, p, worsening_positive=False):
    """
    -1 = amélioration significative
     0 = non significatif
    +1 = dégradation significative
    """
    slope = np.asarray(slope, dtype=float)
    p = np.asarray(p, dtype=float)

    out = np.zeros(slope.shape, dtype=float)
    sig = np.isfinite(slope) & np.isfinite(p) & (p < 0.05)

    if worsening_positive:
        out[sig & (slope > 0)] = 1
        out[sig & (slope < 0)] = -1
    else:
        out[sig & (slope < 0)] = 1
        out[sig & (slope > 0)] = -1

    out[~np.isfinite(slope)] = np.nan
    return out




def figureS4(trends_path, ld_trends_path, output):
    tr = xr.open_dataset(trends_path)
    ld = xr.open_dataset(ld_trends_path)

    try:
        tr, ld = xr.align(tr, ld, join="exact")

        lon = tr["lon"].values
        lat = tr["lat"].values

        hcls = _significance_classes(
            tr["slope_hfavday"].values,
            tr["p_hfavday"].values,
            worsening_positive=False,
        )
        lcls = _significance_classes(
            ld["slope_ld"].values,
            ld["p_ld"].values,
            worsening_positive=True,
        )

        cmap = mcolors.ListedColormap(
            ["#4A85B6", "#E7E5E0", "#B23A35"]
        )
        norm = mcolors.BoundaryNorm(
            [-1.5, -0.5, 0.5, 1.5], cmap.N
        )

        fig = plt.figure(figsize=(14.6, 6.7))
        gs = fig.add_gridspec(
            2, 2,
            height_ratios=[1.0, 0.075],
            hspace=0.10,
            wspace=0.16,
        )

        ax0 = fig.add_subplot(gs[0, 0], projection=FRANCE_CRS)
        ax1 = fig.add_subplot(gs[0, 1], projection=FRANCE_CRS)
        lax = fig.add_subplot(gs[1, :])
        lax.axis("off")

        for i, (ax, z, title) in enumerate(
            [
                (ax0, hcls, r"a. $H_{fav,day}$"),
                (ax1, lcls, "b. Lighting Dependency"),
            ]
        ):
            _setup_france_map(
                ax, title=None,
                label_left=(i == 0),
                label_bottom=True,
            )
            _set_panel_title(ax, title)
            zz = _mask_to_metropolitan_france(lon, lat, z)
            ax.pcolormesh(
                lon, lat, zz,
                transform=PC, shading="nearest",
                cmap=cmap, norm=norm, zorder=3,
            )

        legend = [
            Patch(
                facecolor="#B23A35",
                label="Significant deterioration",
            ),
            Patch(
                facecolor="#E7E5E0",
                label=r"Not significant ($p \geq 0.05$)",
            ),
            Patch(
                facecolor="#4A85B6",
                label="Significant improvement",
            ),
        ]
        lax.legend(
            handles=legend,
            loc="center", ncol=3,
            frameon=False,
        )

        fig.subplots_adjust(
            left=0.07, right=0.96,
            bottom=0.09, top=0.96,
        )
        _save_figure(fig, output)

    finally:
        tr.close()
        ld.close()


DATAES_FAMILY_DISPLAY = {
    "Divers équipements Sports de nature": "Miscellaneous nature-sport facilities",
    "Terrain de grands jeux": "Large playing fields",
    "Court de tennis": "Tennis courts",
    "Boulodrome": "Boules grounds",
    "Multisports/City-stades": "Multi-sport / city-stadium courts",
    "Terrain extérieur de petits jeux collectifs": "Outdoor small-team game courts",
    "Equipement équestre": "Equestrian facilities",
    "Site d'activités aquatiques et nautiques": "Aquatic and water-sport sites",
    "Equipement d'athlétisme": "Athletics facilities",
    "Skatepark & vélo Freestyle": "Skateparks & freestyle cycling",
    "Pas de tir": "Shooting ranges",
    "Mur et fronton": "Wall and fronton facilities",
    "Non renseigné": "Not specified",
}


def _dataes_family_display(value):
    """English display label for known Data ES family names; source values are untouched."""
    value = str(value)
    return DATAES_FAMILY_DISPLAY.get(value, value)


def figureS5(cross_path, output, outdoor_only=True):
    df = load_cross(cross_path, outdoor_only=outdoor_only)

    if "reg_nom" not in df.columns:
        raise KeyError("reg_nom absent du Parquet Data ES")

    df = df.dropna(subset=["reg_nom"]).copy()
    df["lighting"] = _lighting_status(df)

    reg_n = df.groupby("reg_nom").size().sort_values()

    lighting = (
        df.groupby(["reg_nom", "lighting"])
        .size()
        .unstack(fill_value=0)
        .reindex(reg_n.index)
    )
    for col in ("yes", "no", "unknown"):
        if col not in lighting.columns:
            lighting[col] = 0

    lighting = lighting[["yes", "no", "unknown"]]
    lighting_pct = (
        lighting.div(lighting.sum(axis=1), axis=0) * 100.0
    )

    family_col = None
    for candidate in ("equip_type_famille", "equip_type_name"):
        if candidate in df.columns:
            family_col = candidate
            break

    fig = plt.figure(figsize=(18.4, 7.7))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.0, 0.075],
        width_ratios=[1.05, 1.05, 1.40],
        hspace=0.30,
        wspace=0.62,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    lax = fig.add_subplot(gs[1, :])
    lax.axis("off")

    y = np.arange(len(reg_n))

    ax0.barh(
        y, reg_n.values,
        color="#5F8F8A", height=0.66
    )
    ax0.set_yticks(y)
    ax0.set_yticklabels(reg_n.index)
    ax0.set_xlabel("Number of outdoor facilities")
    _set_panel_title(ax0, "a. Regional coverage")
    ax0.grid(axis="x", linewidth=0.4, alpha=0.20)
    ax0.spines[["top", "right", "left"]].set_visible(False)
    ax0.tick_params(axis="y", length=0)

    left = np.zeros(len(reg_n))
    style = {
        "yes": ("Lit", "#3C8D83"),
        "no": ("Unlit", "#C95A47"),
        "unknown": ("Unknown", "#B7B7B7"),
    }
    legend_handles = []

    for col in ("yes", "no", "unknown"):
        lab, color = style[col]
        vals = lighting_pct[col].values
        bars = ax1.barh(
            y, vals, left=left,
            color=color, edgecolor="white",
            linewidth=0.35, height=0.66,
            label=lab,
        )
        legend_handles.append(bars[0])
        left += vals

    ax1.set_yticks(y)
    ax1.set_yticklabels([])
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of facilities (%)")
    _set_panel_title(ax1, "b. Lighting status by region")
    ax1.grid(axis="x", linewidth=0.4, alpha=0.20)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    if family_col is not None:
        fam = (
            df[family_col]
            .fillna("Non renseigné")
            .astype(str)
            .value_counts()
            .head(12)
            .sort_values()
        )
        yy = np.arange(len(fam))
        wrapped = [
            textwrap.fill(_dataes_family_display(x), width=25)
            for x in fam.index
        ]

        ax2.barh(
            yy, fam.values,
            color="#8FA8B3", height=0.66
        )
        ax2.set_yticks(yy)
        ax2.set_yticklabels(wrapped, fontsize=9.8)
        ax2.set_xlabel("Number of facilities")
        _set_panel_title(
            ax2,
            "c. Main facility families",
        )
        ax2.grid(axis="x", linewidth=0.4, alpha=0.20)
        ax2.spines[["top", "right", "left"]].set_visible(False)
        ax2.tick_params(axis="y", length=0, pad=3)
    else:
        ax2.axis("off")

    lax.legend(
        legend_handles,
        ["Lit", "Unlit"],
        title="Lighting",
        loc="center",
        ncol=3,
        frameon=False,
    )

    for ax_count in (ax0, ax2):
        ax_count.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
        )
    fig.subplots_adjust(
        left=0.145, right=0.975,
        bottom=0.07, top=0.95,
    )
    _save_figure(fig, output)



DEFAULT_ZONES = [
    ("North", [-5.0, 48.5, 8.0, 51.5]),
    ("Central", [-5.0, 45.0, 8.0, 48.5]),
    ("Mediterranean", [-1.0, 42.0, 7.5, 44.5]),
]


def figureS6(
    hour_old,
    hour_recent,
    output,
    months=None,
    zones=None,
):
    zones = zones or DEFAULT_ZONES

    old = xr.open_dataset(hour_old)
    recent = xr.open_dataset(hour_recent)

    try:
        rows = []

        for name, bbox in zones:
            po, so = _regional_hour_month(
                old, bbox, months=months
            )
            pr, sr = _regional_hour_month(
                recent, bbox, months=months
            )
            po, pr = xr.align(po, pr, join="exact")
            rows.append((name, po, pr, pr - po, so, sr))

        prob_bounds = np.array(
            [0.90, 0.94, 0.96, 0.98, 0.99, 0.995, 1.0001]
        )
        prob_cmap = mcolors.ListedColormap(
            ["#7E1F2D", "#C5524B", "#E99C83",
             "#F3D9B1", "#A9D5C5", "#3D8F88"]
        )
        prob_norm = mcolors.BoundaryNorm(
            prob_bounds, prob_cmap.N, clip=True
        )

        all_diff = np.concatenate(
            [np.ravel(row[3].values) for row in rows]
        )
        all_diff = all_diff[np.isfinite(all_diff)]
        dmin = min(-0.06, float(np.nanpercentile(all_diff, 1)))
        diff_bounds = np.array(
            [dmin, -0.04, -0.03, -0.02,
             -0.01, -0.005, 0.0, 0.005]
        )
        diff_bounds = np.unique(np.sort(diff_bounds))

        diff_cmap = mcolors.ListedColormap(
            ["#8B1E2D", "#B8323C", "#D85C52",
             "#EB9177", "#F4C8B5", "#F5F1EA", "#7FAFD0"][
                : len(diff_bounds) - 1
            ]
        )
        diff_norm = mcolors.BoundaryNorm(
            diff_bounds, diff_cmap.N, clip=True
        )

        nrows = len(rows)
        fig = plt.figure(figsize=(15.0, 3.2 * nrows + 2.1))
        gs = fig.add_gridspec(
            nrows + 1, 3,
            height_ratios=[*([1.0] * nrows), CBAR_ROW],
            hspace=0.32,
            wspace=0.12,
        )

        axes = np.empty((nrows, 3), dtype=object)
        for r in range(nrows):
            for c in range(3):
                axes[r, c] = fig.add_subplot(gs[r, c])

        cax_prob = fig.add_subplot(gs[nrows, 0:2])
        cax_diff = fig.add_subplot(gs[nrows, 2])

        im_prob = None
        im_diff = None

        month_labels = {
            4: "Apr.", 5: "May", 6: "Jun.",
            7: "Jul.", 8: "Aug.", 9: "Sep.", 10: "Oct."
        }

        def draw_solar(ax, solar, months_v):
            if "civil_dawn_hour" in solar:
                ax.plot(
                    solar["civil_dawn_hour"].values, months_v,
                    color=COL_TWILIGHT, linewidth=0.9, linestyle="--"
                )
            if "sunrise_hour" in solar:
                ax.plot(
                    solar["sunrise_hour"].values, months_v,
                    color=COL_SOLAR, linewidth=1.1
                )
            if "sunset_hour" in solar:
                ax.plot(
                    solar["sunset_hour"].values, months_v,
                    color=COL_SOLAR, linewidth=1.1
                )
            if "civil_dusk_hour" in solar:
                ax.plot(
                    solar["civil_dusk_hour"].values, months_v,
                    color=COL_TWILIGHT, linewidth=0.9, linestyle="--"
                )

        for r, (name, po, pr, diff, so, sr) in enumerate(rows):
            months_v = po["month"].values
            hours = po["hour"].values

            extent = [
                hours.min() - 0.5, hours.max() + 0.5,
                months_v.min() - 0.5, months_v.max() + 0.5,
            ]

            A = po.transpose("month", "hour").values
            B = pr.transpose("month", "hour").values
            D = diff.transpose("month", "hour").values

            im_prob = axes[r, 0].imshow(
                A, origin="lower", aspect="auto", extent=extent,
                cmap=prob_cmap, norm=prob_norm, interpolation="nearest"
            )
            axes[r, 1].imshow(
                B, origin="lower", aspect="auto", extent=extent,
                cmap=prob_cmap, norm=prob_norm, interpolation="nearest"
            )
            im_diff = axes[r, 2].imshow(
                D, origin="lower", aspect="auto", extent=extent,
                cmap=diff_cmap, norm=diff_norm, interpolation="nearest"
            )

            draw_solar(axes[r, 0], so, months_v)
            draw_solar(axes[r, 1], sr, months_v)
            draw_solar(axes[r, 2], sr, months_v)

            axes[r, 0].set_ylabel(name, labelpad=10)

            for c in range(3):
                ax = axes[r, c]
                ax.set_yticks(months_v)

                if c == 0:
                    ax.set_yticklabels(
                        [
                            month_labels.get(int(m), str(int(m)))
                            for m in months_v
                        ]
                    )
                else:
                    ax.set_yticklabels([])

                ax.set_xticks(
                    np.arange(int(hours.min()), int(hours.max()) + 1, 3)
                )

                if r == nrows - 1:
                    ax.set_xlabel("Local hour", labelpad=3)
                else:
                    ax.set_xticklabels([])

                ax.spines[["top", "right"]].set_visible(False)

        old_lab = old.attrs.get("label", Path(hour_old).stem)
        rec_lab = recent.attrs.get("label", Path(hour_recent).stem)

        _set_panel_title(axes[0, 0], f"a. {old_lab}")
        _set_panel_title(axes[0, 1], f"b. {rec_lab}")
        _set_panel_title(
            axes[0, 2],
            f"c. {rec_lab} − {old_lab}",
        )

        cb1 = fig.colorbar(
            im_prob, cax=cax_prob, orientation="horizontal",
            boundaries=prob_bounds,
            ticks=[0.90, 0.94, 0.96, 0.98, 0.99, 0.995, 1.0],
        )
        cb1.ax.set_xticklabels(
            ["90", "94", "96", "98", "99", "99.5", "100"]
        )
        cb1.set_label(
            r"$P(WBGT < T_c \mid hour)$ (%)"
        )

        cb2 = fig.colorbar(
            im_diff, cax=cax_diff,
            orientation="horizontal",
            boundaries=diff_bounds,
            ticks=[-0.06, -0.04, -0.02, 0.0],
        )
        cb2.set_label("Probability change (0.01 = 1 percentage point)")

        fig.subplots_adjust(
            left=0.075, right=0.975,
            bottom=0.09, top=0.96,
        )
        _save_figure(fig, output)

    finally:
        old.close()
        recent.close()

def main():
    p = argparse.ArgumentParser(
        description=(
            "Figures principales et supplementary du papier Daylight/WBGT."
        )
    )

    p.add_argument(
        "--cross", default=str(DEFAULT_CROSS),
        help=f"Par défaut : {DEFAULT_CROSS}"
    )
    p.add_argument(
        "--trends", default=str(DEFAULT_TRENDS),
        help=f"Par défaut : {DEFAULT_TRENDS}"
    )
    p.add_argument(
        "--trends-amjjaso", default=str(DEFAULT_TRENDS_AMJJASO),
        help=f"Par défaut : {DEFAULT_TRENDS_AMJJASO}"
    )
    p.add_argument(
        "--annual-dir", default=str(DEFAULT_ANNUAL_DIR),
        help=f"Par défaut : {DEFAULT_ANNUAL_DIR}"
    )
    p.add_argument(
        "--hour-old", default=str(DEFAULT_HOUR_OLD),
        help=f"Par défaut : {DEFAULT_HOUR_OLD}"
    )
    p.add_argument(
        "--hour-recent", default=str(DEFAULT_HOUR_RECENT),
        help=f"Par défaut : {DEFAULT_HOUR_RECENT}"
    )
    p.add_argument(
        "--outdir", default=str(DEFAULT_OUTDIR),
        help=f"Par défaut : {DEFAULT_OUTDIR}"
    )
    p.add_argument(
        "--s3-trends",
        default=str(DEFAULT_S3_TRENDS),
        help=f"Par défaut : {DEFAULT_S3_TRENDS}"
    )

    p.add_argument("--outline-cache", default="")
    p.add_argument(
        "--region-bbox", default="-1.0,42.0,7.5,44.5"
    )
    p.add_argument(
        "--region-name", default="Mediterranean France"
    )
    p.add_argument(
        "--months", nargs="+", type=int,
        default=[5, 6, 7, 8, 9]
    )
    p.add_argument(
        "--thresholds", nargs="+", type=float,
        default=[26.0, 28.0, 30.0, 32.0]
    )
    p.add_argument("--wbgt-main", type=float, default=28.0)
    p.add_argument("--year-start", type=int, default=1991)
    p.add_argument("--year-end", type=int, default=2025)
    p.add_argument(
        "--exposure-quantile", type=float, default=0.80
    )
    p.add_argument(
        "--sport-min-n", type=int, default=300,
        help="Nombre minimum d'équipements pour afficher un sport en Figure 6."
    )

    p.add_argument(
        "--include-all-equipment",
        action="store_true",
        help="Désactive le filtre outdoor. Déconseillé pour le papier."
    )
    p.add_argument("--force-ld", action="store_true")
    p.add_argument(
        "--force-hday",
        action="store_true",
        help="Recalcule les caches de tendance par seuil utilisés dans S1."
    )

    p.add_argument(
        "--only",
        choices=[
            "1", "2", "3", "4", "5", "6",
            "s1", "s2", "s3", "s4", "s5", "s6",
            "supp", "all", "everything",
        ],
        default="all",
        help=(
            "'all' = figures principales 1–6 ; "
            "'supp' = S1–S6 (S3 nécessite le pré-calcul solaire) ; "
            "'everything' = figures 1–6 + S1–S6."
        ),
    )

    a = p.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    outline_cache = (
        Path(a.outline_cache)
        if a.outline_cache
        else outdir / "ne_10m_admin_0_countries.geojson"
    )
    outdoor_only = not a.include_all_equipment

    ld_cache = outdir / "ld_trends_MJJAS.nc"

    # ---- Figures principales
    if a.only in ("1", "all", "everything"):
        figure1(
            a.cross,
            outdir / "Figure1_concept_dataes.png",
            outline_cache,
            outdoor_only,
        )

    if a.only in ("2", "all", "everything"):
        figure2(
            a.hour_old,
            a.hour_recent,
            outdir / "Figure2_hour_month_mediterranean.png",
            a.region_bbox,
            a.region_name,
            months=a.months,
        )

    if a.only in ("3", "all", "everything", "s4", "supp"):
        compute_ld_trends(
            a.annual_dir,
            ld_cache,
            a.months,
            a.wbgt_main,
            a.year_start,
            a.year_end,
            force=a.force_ld,
        )

    if a.only in ("3", "all", "everything"):
        figure3(
            a.trends,
            ld_cache,
            outdir / "Figure3_trends_france.png",
            outline_cache,
        )

    if a.only in ("4", "all", "everything"):
        figure4(
            a.cross,
            outdir / "Figure4_regions.png",
            outdoor_only,
        )

    if a.only in ("5", "all", "everything"):
        figure5(
            a.cross,
            outdir / "Figure5_exposure_lighting.png",
            outdoor_only,
            a.exposure_quantile,
        )

    if a.only in ("6", "all", "everything"):
        figure6(
            a.cross,
            outdir / "Figure6_sports.png",
            outdoor_only=outdoor_only,
            exposure_quantile=a.exposure_quantile,
            sport_min_n=a.sport_min_n,
        )

    # ---- Supplementary
    if a.only in ("s1", "supp", "everything"):
        figureS1(
            a.annual_dir,
            outdir,
            outdir / "FigureS1_thresholds.png",
            a.months,
            a.thresholds,
            a.year_start,
            a.year_end,
            force=a.force_hday,
        )

    if a.only in ("s2", "supp", "everything"):
        figureS2(
            a.trends,
            a.trends_amjjaso,
            outdir / "FigureS2_season_sensitivity.png",
        )

    if a.only in ("s3", "supp", "everything"):
        s3_path = Path(a.s3_trends)
        if s3_path.exists():
            figureS3(
                s3_path,
                outdir / "FigureS3_solar_definition.png",
            )
        elif a.only == "s3":
            raise FileNotFoundError(
                f"{s3_path}\n"
                "Calculer d'abord :\n"
                "  python scripts/compute_s3_solar_sensitivity.py"
            )
        else:
            print(
                f"[S3] pré-calcul absent -> figure ignorée : {s3_path}\n"
                "     lancer : python scripts/compute_s3_solar_sensitivity.py"
            )

    if a.only in ("s4", "supp", "everything"):
        figureS4(
            a.trends,
            ld_cache,
            outdir / "FigureS4_significance.png",
        )

    if a.only in ("s5", "supp", "everything"):
        figureS5(
            a.cross,
            outdir / "FigureS6_DataES_quality.png",
            outdoor_only=outdoor_only,
        )

    if a.only in ("s6", "supp", "everything"):
        figureS6(
            a.hour_old,
            a.hour_recent,
            outdir / "FigureS5_zones_hour_month.png",
            months=a.months,
        )


if __name__ == "__main__":
    main()
