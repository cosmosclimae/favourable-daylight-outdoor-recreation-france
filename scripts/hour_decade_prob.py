#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hour_decade_prob.py — étape 5, pièce maîtresse.

Depuis un cube décennal, calcule P(WBGT < seuil principal | heure locale),
par maille × mois × heure, et les heures locales moyennes de lever/coucher et
de crépuscule civil (à superposer). Montre le glissement de la fenêtre
favorable vers les bords du jour, décennie après décennie.

    P_fav(h) = (n_fav_day + n_fav_dark) / n_tot   au seuil principal
"""

import argparse
import numpy as np
import xarray as xr

from solar import event_local_hours, CIVIL_TWILIGHT_DEG


def hour_decade(input_path, output, wbgt_main, twilight):
    ds = xr.open_dataset(input_path)
    ki = int(np.argmin(np.abs(ds["thr"].values - wbgt_main)))
    fav = ds["n_fav_day"].isel(thr=ki) + ds["n_fav_dark"].isel(thr=ki)
    p_fav = xr.where(ds["n_tot"] > 0, fav / ds["n_tot"], np.nan)  # (lat,lon,month,hour)

    lat = ds["lat"].values
    lon = ds["lon"].values
    months = ds["month"].values
    year_ref = int(str(ds.attrs.get("years", "2000")).split(",")[-1])

    # heures solaires moyennes par mois (lever/coucher 0° et crépuscule civil)
    sr = np.full((lat.size, lon.size, months.size), np.nan, np.float32)
    ss = np.full_like(sr, np.nan)
    cdawn = np.full_like(sr, np.nan)
    cdusk = np.full_like(sr, np.nan)
    for mi, m in enumerate(months):
        ev = event_local_hours(year_ref, int(m), lat, lon,
                               tz=ds.attrs.get("tz", "Europe/Paris"),
                               elevations=(0.0, twilight))
        sr[:, :, mi], ss[:, :, mi] = ev[0.0]
        cdawn[:, :, mi], cdusk[:, :, mi] = ev[twilight]

    out = xr.Dataset(
        data_vars=dict(
            P_fav=p_fav.astype("float32"),
            sunrise_hour=(("lat", "lon", "month"), sr),
            sunset_hour=(("lat", "lon", "month"), ss),
            civil_dawn_hour=(("lat", "lon", "month"), cdawn),
            civil_dusk_hour=(("lat", "lon", "month"), cdusk),
        ),
        coords=dict(lat=lat, lon=lon, month=months, hour=ds["hour"].values),
        attrs=dict(ds.attrs, wbgt_main=wbgt_main,
                   civil_twilight_deg=twilight),
    )
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    out.to_netcdf(output, encoding=enc)
    ds.close()
    print(f"[hour_decade] {out.attrs.get('label','?')} seuil {wbgt_main} → {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--wbgt-main", type=float, default=28.0)
    p.add_argument("--civil-twilight", type=float, default=CIVIL_TWILIGHT_DEG)
    a = p.parse_args()
    hour_decade(a.input, a.output, a.wbgt_main, a.civil_twilight)


if __name__ == "__main__":
    main()
