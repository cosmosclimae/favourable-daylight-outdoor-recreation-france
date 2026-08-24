#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_metrics.py — étape 4. Depuis un cube décennal, dérive par maille × mois
× seuil (en HEURES/JOUR) :

    H_fav_day  = Σ_heures n_fav_day  / n_days   (chiffre-titre : fenêtre diurne)
    H_fav_dark = Σ_heures n_fav_dark / n_days
    H_fav_tot  = H_fav_day + H_fav_dark
    D_light    = H_fav_dark / H_fav_tot         (dépendance à l'éclairage)

H_fav_tot départage migration (tot ≈ constant, la fenêtre glisse vers le noir)
et perte nette (tot chute). D_light sature (dénominateur nocturne ~figé) : il
accompagne H_fav_day, il ne le remplace pas.
"""

import argparse
import numpy as np
import xarray as xr


def compute_metrics(input_path, output, wbgt_main):
    ds = xr.open_dataset(input_path)
    ndays = ds["n_days"]                                    # (month,)
    fav_day = ds["n_fav_day"].sum("hour") / ndays          # (lat,lon,month,thr)
    fav_dark = ds["n_fav_dark"].sum("hour") / ndays
    fav_tot = fav_day + fav_dark
    d_light = xr.where(fav_tot > 0, fav_dark / fav_tot, np.nan)

    out = xr.Dataset(
        data_vars=dict(
            H_fav_day=fav_day.astype("float32"),
            H_fav_dark=fav_dark.astype("float32"),
            H_fav_tot=fav_tot.astype("float32"),
            D_light=d_light.astype("float32"),
        ),
        attrs=dict(ds.attrs, wbgt_main=wbgt_main,
                   units="hours_per_day (H_*) ; fraction (D_light)"),
    )
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    out.to_netcdf(output, encoding=enc)
    ds.close()
    lab = out.attrs.get("label", "?")
    print(f"[compute_metrics] {lab} → {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--wbgt-main", type=float, default=28.0)
    a = p.parse_args()
    compute_metrics(a.input, a.output, a.wbgt_main)


if __name__ == "__main__":
    main()
