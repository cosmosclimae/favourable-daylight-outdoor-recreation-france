#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_decadal.py — étape 3. Moyenne les cubes annuels d'une tranche décennale
(fenêtre climatologique). Compteurs moyens par mois × heure × seuil.
"""

import argparse
import numpy as np
import xarray as xr


def build_decadal(inputs, output, label):
    years, parts, ndays_ref = [], [], None
    lat_ref = None
    lon_ref = None

    for f in sorted(inputs):
        ds = xr.open_dataset(f)

        years.append(int(ds.attrs["year"]))

        if lat_ref is None:
            lat_ref = ds["lat"].values.copy()
            lon_ref = ds["lon"].values.copy()
        else:
            if (
                ds.sizes["lat"] != len(lat_ref)
                or ds.sizes["lon"] != len(lon_ref)
            ):
                raise ValueError(f"Dimensions de grille différentes dans {f}")

            if not np.allclose(
                ds["lat"].values, lat_ref,
                atol=1e-6, rtol=0
            ):
                raise ValueError(f"Grille latitude différente dans {f}")

            if not np.allclose(
                ds["lon"].values, lon_ref,
                atol=1e-6, rtol=0
            ):
                raise ValueError(f"Grille longitude différente dans {f}")

            ds = ds.assign_coords(
                lat=lat_ref,
                lon=lon_ref
            )

        if ndays_ref is None:
            ndays_ref = ds["n_days"]

        parts.append(ds.drop_vars("n_days"))

    stack = xr.concat(
        parts,
        dim="year",
        join="exact"
    )

    mean = stack.mean(dim="year")
    mean["n_days"] = ndays_ref

    mean.attrs["label"] = label
    mean.attrs["years"] = ",".join(str(y) for y in sorted(years))
    mean.attrs["n_years"] = len(years)

    enc = {
        v: {"zlib": True, "complevel": 4}
        for v in mean.data_vars
    }

    mean.to_netcdf(output, encoding=enc)

    for ds in parts:
        ds.close()

    print(
        f"[build_decadal] {label} · "
        f"{len(years)} ans {years} → {output}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--label", required=True)
    a = p.parse_args()
    build_decadal(a.inputs, a.output, a.label)


if __name__ == "__main__":
    main()

