#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_annual.py — étape 2.
Empile les cubes mensuels d'une année le long de la dimension 'month'.

Les coordonnées lat/lon sont normalisées avant concaténation afin d'éviter
qu'un bruit numérique dans les coordonnées ERA5-Land ne provoque un
xr.concat(join="outer") et ne double artificiellement la grille.
"""

import argparse
import numpy as np
import xarray as xr


GRID_DECIMALS = 6


def normalize_grid(ds, filename):
    """Normalise et vérifie la grille spatiale."""

    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise ValueError(f"lat/lon absents dans {filename}")

    lat = np.round(
        ds["lat"].values.astype(np.float64),
        GRID_DECIMALS
    )
    lon = np.round(
        ds["lon"].values.astype(np.float64),
        GRID_DECIMALS
    )

    ds = ds.assign_coords(lat=lat, lon=lon)

    # Convention ERA5-Land :
    # latitude décroissante, longitude croissante
    ds = ds.sortby("lat", ascending=False)
    ds = ds.sortby("lon", ascending=True)

    # Après arrondissement, aucune coordonnée ne doit être dupliquée
    if np.unique(ds["lat"].values).size != ds.sizes["lat"]:
        raise ValueError(
            f"Latitudes dupliquées après normalisation dans {filename}"
        )

    if np.unique(ds["lon"].values).size != ds.sizes["lon"]:
        raise ValueError(
            f"Longitudes dupliquées après normalisation dans {filename}"
        )

    return ds


def build_annual(inputs, output):

    months = []
    ndays = []
    parts = []

    lat_ref = None
    lon_ref = None
    year_ref = None

    for f in sorted(inputs):

        ds = xr.open_dataset(f)
        ds = normalize_grid(ds, f)

        year = int(ds.attrs["year"])
        month = int(ds.attrs["month"])

        if year_ref is None:
            year_ref = year
        elif year != year_ref:
            raise ValueError(
                f"Année incohérente : {f} contient {year}, "
                f"attendu {year_ref}"
            )

        # Première grille = grille canonique de l'année
        if lat_ref is None:

            lat_ref = ds["lat"].values.copy()
            lon_ref = ds["lon"].values.copy()

            print(
                f"[build_annual] grille référence : "
                f"{len(lat_ref)} × {len(lon_ref)}"
            )

        else:

            if (
                ds.sizes["lat"] != len(lat_ref)
                or ds.sizes["lon"] != len(lon_ref)
            ):
                raise ValueError(
                    f"Dimensions de grille différentes dans {f}: "
                    f"{ds.sizes['lat']} × {ds.sizes['lon']} "
                    f"au lieu de "
                    f"{len(lat_ref)} × {len(lon_ref)}"
                )

            if not np.array_equal(ds["lat"].values, lat_ref):
                raise ValueError(
                    f"Coordonnées latitude différentes dans {f}"
                )

            if not np.array_equal(ds["lon"].values, lon_ref):
                raise ValueError(
                    f"Coordonnées longitude différentes dans {f}"
                )

        months.append(month)
        ndays.append(int(ds["n_days"].values))

        parts.append(
            ds.drop_vars("n_days")
        )

    # Ordre chronologique
    order = np.argsort(months)

    months = [months[i] for i in order]
    ndays = [ndays[i] for i in order]
    parts = [parts[i] for i in order]

    # IMPORTANT :
    # join="exact" interdit maintenant toute union silencieuse
    # de coordonnées spatiales.
    out = xr.concat(
        parts,
        dim="month",
        join="exact"
    )

    out = out.assign_coords(
        month=("month", months)
    )

    out["n_days"] = (
        ("month",),
        np.array(ndays, dtype=np.int32)
    )

    out.attrs["year"] = year_ref
    out.attrs["months"] = ",".join(
        f"{m:02d}" for m in months
    )

    # Supprime les attributs hérités du premier mois
    # qui n'ont plus de sens au niveau annuel.
    out.attrs.pop("month", None)
    out.attrs.pop("n_days", None)

    enc = {
        v: {
            "zlib": True,
            "complevel": 4
        }
        for v in out.data_vars
    }

    out.to_netcdf(
        output,
        encoding=enc
    )

    for ds in parts:
        ds.close()

    print(
        f"[build_annual] {year_ref} · "
        f"mois {months} · "
        f"grille {out.sizes['lat']} × {out.sizes['lon']} "
        f"→ {output}"
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--inputs",
        nargs="+",
        required=True
    )

    p.add_argument(
        "--output",
        required=True
    )

    a = p.parse_args()

    build_annual(
        a.inputs,
        a.output
    )


if __name__ == "__main__":
    main()