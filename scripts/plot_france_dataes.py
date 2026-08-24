#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_france_dataes.py

Carte France métropolitaine de la tendance de H_fav_day à partir des sorties
cross_DataES (Parquet).

Le script :
- filtre strictement la métropole / domaine climatique ;
- reconstruit la grille 0,1° utilisée pour l'appariement ;
- agrège la tendance par cellule ;
- produit une carte MJJAS ou AMJJASO ;
- indique les cellules où la tendance est significative (p < 0.05) ;
- produit aussi une carte de densité d'équipements si demandé.

Exemple :
python plot_france_dataes.py \
  --input /mnt/f/climae/Daylight_FR/cross_dataEs/cross_MJJAS.parquet \
  --output /mnt/f/climae/Daylight_FR/figures/map_MJJAS.png \
  --title "Mai–septembre (MJJAS)"
"""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Domaine exact du produit France utilisé dans le pipeline.
LON_MIN = -5.5
LON_MAX = 10.0
LAT_MIN = 41.0
LAT_MAX = 51.5
RES = 0.1

NATURAL_EARTH_FRANCE = (
    "https://raw.githubusercontent.com/nvkelso/"
    "natural-earth-vector/master/geojson/"
    "ne_10m_admin_0_countries.geojson"
)


def france_outline():
    """
    Télécharge le contour Natural Earth et renvoie les anneaux correspondant
    à la France, uniquement dans le domaine métropolitain.
    Retourne [] si le réseau n'est pas disponible.
    """
    try:
        with urlopen(NATURAL_EARTH_FRANCE, timeout=20) as r:
            obj = json.load(r)
    except Exception as exc:
        print(f"[map] contour France indisponible : {exc}")
        return []

    feat = None
    for f in obj["features"]:
        p = f.get("properties", {})
        if (
            p.get("ADMIN") == "France"
            or p.get("SOVEREIGNT") == "France"
            or p.get("NAME") == "France"
        ):
            feat = f
            break

    if feat is None:
        return []

    geom = feat["geometry"]
    coords = geom["coordinates"]
    rings = []

    if geom["type"] == "Polygon":
        polygons = [coords]
    elif geom["type"] == "MultiPolygon":
        polygons = coords
    else:
        return []

    for poly in polygons:
        if not poly:
            continue
        exterior = np.asarray(poly[0], dtype=float)
        if exterior.ndim != 2 or exterior.shape[1] < 2:
            continue

        x = exterior[:, 0]
        y = exterior[:, 1]

        # Ne garder que les polygones qui intersectent le domaine métropolitain.
        if (
            x.max() >= LON_MIN
            and x.min() <= LON_MAX
            and y.max() >= LAT_MIN
            and y.min() <= LAT_MAX
        ):
            rings.append(exterior[:, :2])

    return rings


def nearest_grid(values, origin):
    return origin + np.rint((values - origin) / RES) * RES


def prepare_grid(df):
    required = {
        "lon", "lat",
        "slope_hfavday", "p_hfavday",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Colonnes manquantes : " + ", ".join(sorted(missing))
        )

    # Important : retire outre-mer et tout équipement hors du domaine climatique.
    df = df[
        df["lon"].between(LON_MIN, LON_MAX)
        & df["lat"].between(LAT_MIN, LAT_MAX)
    ].copy()

    for c in ["lon", "lat", "slope_hfavday", "p_hfavday"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(
        subset=["lon", "lat", "slope_hfavday", "p_hfavday"]
    )

    df["grid_lon"] = nearest_grid(df["lon"].to_numpy(), LON_MIN)
    df["grid_lat"] = nearest_grid(df["lat"].to_numpy(), LAT_MIN)

    # Tous les équipements d'une cellule doivent avoir reçu la même valeur
    # climatique ; la médiane évite toute influence d'éventuels doublons.
    g = (
        df.groupby(["grid_lat", "grid_lon"], as_index=False)
        .agg(
            slope_hfavday=("slope_hfavday", "median"),
            p_hfavday=("p_hfavday", "median"),
            n_equipment=("slope_hfavday", "size"),
        )
    )

    lons = np.round(
        np.arange(LON_MIN, LON_MAX + RES / 2, RES), 6
    )
    lats = np.round(
        np.arange(LAT_MIN, LAT_MAX + RES / 2, RES), 6
    )

    slope = np.full((len(lats), len(lons)), np.nan)
    pval = np.full_like(slope, np.nan)
    density = np.full_like(slope, np.nan)

    ix = {
        round(float(v), 6): i
        for i, v in enumerate(lons)
    }
    iy = {
        round(float(v), 6): i
        for i, v in enumerate(lats)
    }

    for row in g.itertuples(index=False):
        x = ix.get(round(float(row.grid_lon), 6))
        y = iy.get(round(float(row.grid_lat), 6))

        if x is None or y is None:
            continue

        slope[y, x] = row.slope_hfavday
        pval[y, x] = row.p_hfavday
        density[y, x] = row.n_equipment

    return df, g, lons, lats, slope, pval, density


def draw_outline(ax):
    for ring in france_outline():
        ax.plot(ring[:, 0], ring[:, 1], linewidth=0.9)


def plot_map(input_path, output_path, title, density_output=None):
    df = pd.read_parquet(input_path)

    df, g, lons, lats, slope, pval, density = prepare_grid(df)

    fig, ax = plt.subplots(figsize=(8.0, 8.6))

    im = ax.imshow(
        slope,
        origin="lower",
        extent=[
            lons.min() - RES / 2,
            lons.max() + RES / 2,
            lats.min() - RES / 2,
            lats.max() + RES / 2,
        ],
        interpolation="nearest",
        aspect="equal",
    )

    # Cellules significatives : petit marqueur au centre de la maille.
    yy, xx = np.where((pval < 0.05) & np.isfinite(slope))
    if len(xx):
        ax.scatter(
            lons[xx],
            lats[yy],
            s=2.5,
            alpha=0.35,
            linewidths=0,
        )

    draw_outline(ax)

    cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    cb.set_label("Tendance des heures favorables diurnes")

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)

    ax.text(
        0.01,
        0.01,
        (
            f"{len(df):,} équipements métropolitains · "
            f"{len(g):,} mailles avec équipement\n"
            "Points : tendance significative (p < 0,05)"
        ).replace(",", " "),
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )

    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[map] carte tendance → {output_path}")

    if density_output:
        fig, ax = plt.subplots(figsize=(8.0, 8.6))

        dens_log = np.where(
            np.isfinite(density),
            np.log10(density + 1),
            np.nan,
        )

        im = ax.imshow(
            dens_log,
            origin="lower",
            extent=[
                lons.min() - RES / 2,
                lons.max() + RES / 2,
                lats.min() - RES / 2,
                lats.max() + RES / 2,
            ],
            interpolation="nearest",
            aspect="equal",
        )

        draw_outline(ax)

        cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
        cb.set_label("log10(nombre d'équipements + 1)")

        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Densité des équipements sportifs Data ES")

        fig.tight_layout()

        density_output = Path(density_output)
        density_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(density_output, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"[map] carte densité → {density_output}")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--title", default="MJJAS")
    p.add_argument("--density-output", default="")

    a = p.parse_args()

    plot_map(
        a.input,
        a.output,
        a.title,
        density_output=a.density_output.strip() or None,
    )


if __name__ == "__main__":
    main()
