#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
cross_data_es_lit.py — croise les tendances climatiques avec Data ES.

Si --data-es-file n'est pas fourni, le script utilise par défaut :
    /mnt/f/climae/Daylight_FR/data/data_es_complet.csv

Si ce fichier n'existe pas, il télécharge automatiquement l'export CSV
officiel Data ES (Ministère des Sports / data.education.gouv.fr).

La sortie conserve les principales métadonnées Data ES et ajoute :
    slope_hfavday, p_hfavday, slope_dlight, p_dlight
"""

import argparse
import csv
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import xarray as xr


DEFAULT_DATA_ES = Path("/mnt/f/climae/Daylight_FR/data/data_es_complet.csv")

DATA_ES_URL = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "data-es-recensement-des-equipements-sportifs-et-lieux-de-pratique-complet/"
    "exports/csv?use_labels=true"
)


# Alias entre les libellés de l'export Data ES (use_labels=true)
# et les noms techniques utilisés dans le pipeline.
DATA_ES_LABEL_ALIASES = {
    "Numéro de l'équipement sportif": "equip_numero",
    "Numéro de l'installation sportive": "inst_numero",
    "Nom de l'équipement sportif": "equip_nom",
    "Nom de l'installation sportive": "inst_nom",
    "Type d'équipement sportif": "equip_type_name",
    "Famille d'équipement sportif": "equip_type_famille",
    "Activités": "aps_name",
    "Nature de l'équipement sportif": "equip_nature",
    "Nature du sol": "equip_sol",
    "Eclairage de l'aire d'évolution": "equip_eclair",
    "Equipement d'accès libre": "equip_acc_libre",
    "Ouverture exclusivement saisonnière": "equip_saison",
    "Longitude": "equip_x",
    "Latitude": "equip_y",
    "Département Code": "dep_code",
    "Département Code Complet": "dep_code_filled",
    "Département Nom": "dep_nom",
    "Région Code": "reg_code",
    "Région Nom": "reg_nom",
}


KEEP_COLUMNS = [
    "equip_numero",
    "inst_numero",
    "equip_nom",
    "inst_nom",
    "equip_type_name",
    "equip_type_famille",
    "aps_name",
    "equip_nature",
    "equip_sol",
    "equip_eclair",
    "equip_acc_libre",
    "equip_ouv_public_bool",
    "equip_saison",
    "equip_x",
    "equip_y",
    "dep_code",
    "dep_code_filled",
    "dep_nom",
    "reg_code",
    "reg_nom",
]


def _normalize_bool_status(v):
    if v is None or pd.isna(v):
        return "unknown"

    if isinstance(v, (bool, np.bool_)):
        return "yes" if bool(v) else "no"

    s = str(v).strip().lower()

    if s in ("yes", "oui", "1", "true", "vrai"):
        return "yes"
    if s in ("no", "non", "0", "false", "faux"):
        return "no"

    return "unknown"


def download_data_es(path, refresh=False):
    path = Path(path)

    if path.exists() and not refresh:
        print(f"[cross_data_es] cache Data ES : {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".part")

    if tmp.exists():
        tmp.unlink()

    print(f"[cross_data_es] téléchargement Data ES → {path}")

    try:
        urlretrieve(DATA_ES_URL, tmp)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    return path


def _detect_csv_sep(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(65536)

    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ";"


def load_data_es(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Fichier Data ES introuvable : {path}")

    suffix = path.suffix.lower()

    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)

    if suffix in (".csv", ".txt"):
        sep = _detect_csv_sep(path)
        return pd.read_csv(
            path,
            sep=sep,
            low_memory=False,
            encoding="utf-8-sig",
        )

    if suffix in (".geojson", ".json", ".gpkg", ".shp"):
        import geopandas as gpd

        gdf = gpd.read_file(path)
        df = pd.DataFrame(gdf.drop(columns="geometry", errors="ignore"))

        if "equip_x" not in df.columns or "equip_y" not in df.columns:
            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs(4326)

            cent = gdf.geometry.centroid
            df["equip_x"] = cent.x
            df["equip_y"] = cent.y

        return df

    raise ValueError(
        f"Format non pris en charge : {suffix}. "
        "Utiliser CSV, Parquet, GeoJSON, GPKG ou SHP."
    )


def _filter_bbox(df, bbox):
    if not bbox:
        return df

    lo_min, la_min, lo_max, la_max = [float(x) for x in bbox.split(",")]

    return df[
        df["lon"].between(lo_min, lo_max)
        & df["lat"].between(la_min, la_max)
    ].copy()


def _filter_outdoor(df):
    if "equip_nature" not in df.columns:
        raise ValueError(
            "--outdoor-only demandé mais equip_nature est absent."
        )

    s = (
        df["equip_nature"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    keep = (
        s.str.contains("découvert", regex=False)
        | s.str.contains("decouvert", regex=False)
        | s.str.contains("plein air", regex=False)
        | s.str.contains("extérieur", regex=False)
        | s.str.contains("exterieur", regex=False)
    )

    return df.loc[keep].copy()


def prepare_data_es(df, bbox="", outdoor_only=False):
    # L'API Data ES peut renvoyer soit les noms techniques, soit les libellés
    # humains selon l'option d'export. On harmonise ici les deux schémas.
    rename = {
        src: dst
        for src, dst in DATA_ES_LABEL_ALIASES.items()
        if src in df.columns and dst not in df.columns
    }

    if rename:
        df = df.rename(columns=rename)
        print(
            f"[cross_data_es] schéma Data ES libellé détecté : "
            f"{len(rename)} colonnes normalisées"
        )

    required = {"equip_x", "equip_y"}

    if not required.issubset(df.columns):
        print("[cross_data_es] colonnes disponibles :")
        print(", ".join(map(str, df.columns)))
        raise ValueError(
            "Coordonnées Data ES introuvables : ni equip_x/equip_y "
            "ni Longitude/Latitude."
        )

    cols = [c for c in KEEP_COLUMNS if c in df.columns]
    df = df[cols].copy()

    df["lon"] = pd.to_numeric(df["equip_x"], errors="coerce")
    df["lat"] = pd.to_numeric(df["equip_y"], errors="coerce")

    n0 = len(df)


    df = df[
        df["lon"].between(-180, 180)
        & df["lat"].between(-90, 90)
    ].copy()

    ngeo = len(df)

    df = _filter_bbox(df, bbox)

    if outdoor_only:
        df = _filter_outdoor(df)

    if "equip_sol" in df.columns:
        df["surface"] = df["equip_sol"]
    else:
        df["surface"] = None

    if "equip_eclair" in df.columns:
        df["lit_status"] = [
            _normalize_bool_status(v) for v in df["equip_eclair"]
        ]
    else:
        df["lit_status"] = "unknown"

    print(
        f"[cross_data_es] {n0} lignes, "
        f"{ngeo} géolocalisées, "
        f"{len(df)} après filtres"
    )

    return df


def sample_grid(tr, lons, lats):
    grid_lat = tr["lat"].values
    grid_lon = tr["lon"].values

    ii = np.abs(grid_lat[None, :] - lats[:, None]).argmin(axis=1)
    jj = np.abs(grid_lon[None, :] - lons[:, None]).argmin(axis=1)

    out = {}

    for v in ("slope_hfavday", "p_hfavday", "slope_dlight", "p_dlight"):
        if v not in tr:
            raise KeyError(f"Variable {v!r} absente du fichier trends.")
        arr = tr[v].values
        out[v] = arr[ii, jj]

    return out


def cross_data_es(
    trends_path,
    output,
    data_es_file="",
    bbox="",
    outdoor_only=False,
    refresh=False,
):
    if data_es_file:
        data_path = Path(data_es_file)
    else:
        data_path = download_data_es(DEFAULT_DATA_ES, refresh=refresh)

    tr = xr.open_dataset(trends_path)

    try:
        raw = load_data_es(data_path)

        df = prepare_data_es(
            raw,
            bbox=bbox,
            outdoor_only=outdoor_only,
        )

        # ---------------------------------------------------------
        # Filtre automatique sur le domaine réel du fichier trends
        # ---------------------------------------------------------
        lon_min = float(tr.lon.min())
        lon_max = float(tr.lon.max())
        lat_min = float(tr.lat.min())
        lat_max = float(tr.lat.max())

        n_before = len(df)

        df = df[
            df["lon"].between(lon_min, lon_max)
            & df["lat"].between(lat_min, lat_max)
        ].copy()

        print(
            f"[cross_data_es] filtre domaine climat : "
            f"{n_before} → {len(df)} équipements "
            f"(lon {lon_min:.2f}–{lon_max:.2f}, "
            f"lat {lat_min:.2f}–{lat_max:.2f})"
        )

        if len(df) == 0:
            raise ValueError(
                "Aucun équipement Data ES dans le domaine climatique."
            )

        lons = df["lon"].to_numpy(dtype=np.float64)
        lats = df["lat"].to_numpy(dtype=np.float64)

        samp = sample_grid(tr, lons, lats)

        for k, v in samp.items():
            df[k] = v

    finally:
        tr.close()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.suffix.lower() in (".parquet", ".pq"):
        df.to_parquet(output, index=False)

    elif output.suffix.lower() == ".csv":
        df.to_csv(output, index=False)

    else:
        raise ValueError(
            "La sortie doit être .parquet ou .csv"
        )

    share = (
        df["lit_status"]
        .value_counts(normalize=True, dropna=False)
        .to_dict()
    )

    print(
        f"[cross_data_es] {len(df)} équipements · "
        f"éclairage {share} → {output}"
    )

def main():
    p = argparse.ArgumentParser()

    p.add_argument("--trends", required=True)
    p.add_argument("--output", required=True)

    p.add_argument(
        "--data-es-file",
        default="",
        help=(
            "Snapshot Data ES local. "
            f"Par défaut : {DEFAULT_DATA_ES} "
            "(téléchargé automatiquement s'il est absent)."
        ),
    )

    p.add_argument(
        "--refresh-data-es",
        action="store_true",
        help="Retélécharge le snapshot Data ES par défaut.",
    )

    p.add_argument(
        "--bbox",
        default="",
        help="Optionnel : lon_min,lat_min,lon_max,lat_max",
    )

    p.add_argument(
        "--outdoor-only",
        action="store_true",
        help="Ne conserve que les équipements explicitement de plein air.",
    )

    a = p.parse_args()

    cross_data_es(
        a.trends,
        a.output,
        data_es_file=a.data_es_file.strip(),
        bbox=a.bbox.strip(),
        outdoor_only=a.outdoor_only,
        refresh=a.refresh_data_es,
    )


if __name__ == "__main__":
    main()
