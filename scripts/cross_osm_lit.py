#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cross_osm_lit.py — étape 7, dernier kilomètre (hors chemin lourd).

Croise la tendance (ΔH_fav_day, ΔD_light) avec les terrains OpenStreetMap
(leisure=pitch), en récupérant surface (grass/artificial_turf/…) et
lit=yes/no/unknown, puis échantillonne la grille de tendance au centroïde de
chaque terrain.

IMPORTANT : la complétude du tag `lit` est très lacunaire et biaisée (sud rural
sous-tagué). Le script sort explicitement un statut lit normalisé incluant
'unknown' — ne JAMAIS traiter unknown comme no. La caractérisation de
complétude par zone se fait en aval sur la colonne lit_status.

Deux sources possibles :
  --osm-file FICHIER   lit un extrait local (gpkg/geojson) déjà filtré pitch
  (sinon)              requête osmnx (nécessite réseau + osmnx installé)
"""

import argparse
import numpy as np
import pandas as pd
import xarray as xr


def _normalize_lit(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "unknown"
    s = str(v).strip().lower()
    if s in ("yes", "1", "true"):
        return "yes"
    if s in ("no", "0", "false"):
        return "no"
    return "unknown"


def load_pitches_osmnx(bbox):
    import osmnx as ox
    tags = {"leisure": "pitch"}
    if bbox:
        lo_min, la_min, lo_max, la_max = [float(x) for x in bbox.split(",")]
        gdf = ox.features_from_bbox((lo_min, la_min, lo_max, la_max), tags)
    else:
        gdf = ox.features_from_place("France", tags)
    return gdf


def load_pitches_file(path):
    import geopandas as gpd
    return gpd.read_file(path)


def sample_grid(tr, lons, lats):
    """Échantillonne la tendance au plus proche voisin pour des points."""
    grid_lat = tr["lat"].values
    grid_lon = tr["lon"].values
    ii = np.abs(grid_lat[None, :] - lats[:, None]).argmin(axis=1)
    jj = np.abs(grid_lon[None, :] - lons[:, None]).argmin(axis=1)
    out = {}
    for v in ("slope_hfavday", "p_hfavday", "slope_dlight", "p_dlight"):
        arr = tr[v].values
        out[v] = arr[ii, jj]
    return out


def cross_osm(trends_path, output, bbox, osm_file):
    tr = xr.open_dataset(trends_path)
    if osm_file:
        gdf = load_pitches_file(osm_file)
    else:
        gdf = load_pitches_osmnx(bbox)

    geom = gdf.geometry
    cent = geom.centroid
    lons = np.asarray(cent.x, dtype=np.float64)
    lats = np.asarray(cent.y, dtype=np.float64)

    surface = gdf["surface"] if "surface" in gdf.columns else pd.Series(
        [None] * len(gdf))
    lit = gdf["lit"] if "lit" in gdf.columns else pd.Series([None] * len(gdf))

    df = pd.DataFrame(dict(
        lon=lons, lat=lats,
        surface=[None if pd.isna(s) else str(s) for s in surface],
        lit_status=[_normalize_lit(v) for v in lit],
    ))
    samp = sample_grid(tr, lons, lats)
    for k, v in samp.items():
        df[k] = v
    tr.close()

    df.to_parquet(output, index=False)
    n = len(df)
    share = df["lit_status"].value_counts(normalize=True).to_dict()
    print(f"[cross_osm] {n} terrains · lit {share} → {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trends", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bbox", default="")
    p.add_argument("--osm-file", default="")
    a = p.parse_args()
    cross_osm(a.trends, a.output, a.bbox.strip(), a.osm_file.strip())


if __name__ == "__main__":
    main()
