#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reduce_month.py — étape 1 du pipeline daylight.

Lit un mensuel ERA5-Land horaire (t2m, d2m, ssrd), calcule le WBGT horaire au
soleil et le masque solaire astronomique, puis RÉDUIT en compteurs compacts —
sans jamais matérialiser le champ horaire complet en sortie.

Sortie month_{year}-{month}.nc, dims (lat, lon, hour, thr) :
    n_fav_day (…,hour,thr)  heures WBGT<seuil ET lumière naturelle
    n_fav_dark(…,hour,thr)  heures WBGT<seuil ET obscurité (éclairage requis)
    n_day (…,hour)          heures de lumière naturelle (dénominateur)
    n_dark(…,hour)          heures d'obscurité
    n_tot (…,hour)          total d'heures à cette heure locale (≈ nb de jours)
+ scalaire n_days (jours du mois).

Les compteurs sont par HEURE LOCALE (Europe/Paris, DST) → la figure
heure×décennie et toutes les métriques se dérivent de ce cube.
"""

import argparse
import calendar
import numpy as np
import pandas as pd
import xarray as xr

from physics import calc_rh, calc_wbgt
from solar import solar_elevation, daylight_mask


# --- E/S -------------------------------------------------------------------

def _pick(ds, names):
    for n in names:
        if n in ds.variables:
            return n
    raise KeyError(f"aucune de ces variables trouvée : {names}")


def load_era5land(path, bbox=""):
    ds = xr.open_dataset(path)

    aliases = {
        "time": ["valid_time", "time"],
        "lat":  ["latitude", "lat"],
        "lon":  ["longitude", "lon"],
        "t2m":  ["t2m", "2t", "2m_temperature"],
        "d2m":  ["d2m", "2d", "2m_dewpoint_temperature"],
        "ssrd": ["ssrd", "surface_solar_radiation_downwards"],
        "u10":  ["u10", "10u", "10m_u_component_of_wind"],
        "v10":  ["v10", "10v", "10m_v_component_of_wind"],
        "sp":   ["sp", "surface_pressure"],
    }

    rename = {}

    for target, candidates in aliases.items():
        src = next((n for n in candidates if n in ds.variables), None)

        # time/lat/lon peuvent être des coords
        if src is None:
            src = next((n for n in candidates if n in ds.coords), None)

        if src is not None and src != target:
            rename[src] = target

    ds = ds.rename(rename)

    required = ["time", "lat", "lon", "t2m", "d2m", "ssrd"]
    missing = [v for v in required if v not in ds.variables and v not in ds.coords]

    if missing:
        raise KeyError(
            f"Variables manquantes : {missing}. "
            f"Variables disponibles : {list(ds.variables)}"
        )

    if bbox:
        lo_min, la_min, lo_max, la_max = [float(x) for x in bbox.split(",")]

        ds = ds.sel(lon=slice(lo_min, lo_max))

        lat_asc = bool(ds.lat[0] < ds.lat[-1])

        ds = ds.sel(
            lat=slice(la_min, la_max)
            if lat_asc
            else slice(la_max, la_min)
        )

    return ds


def deaccumulate_ssrd(ssrd, times):
    """ERA5-Land : ssrd est accumulé depuis 00 UTC ; la remise à zéro intervient au pas
    de 01 UTC (cumul de la 1re heure) et la valeur de 00 UTC est le cumul des 24 h
    précédentes. Flux(t) = acc(t) - acc(t-1), sauf à 01 UTC où flux = acc(t).
    Le 1er pas du fichier (00 UTC, sans antécédent) est neutralisé (nuit).
    Même convention que deaccum_generic (pipeline dashboard) et
    compute_s3_solar_sensitivity.py. Correctif déc. 2026 : l'ancienne version
    groupait par jour UTC et attribuait au pas de 00 UTC le cumul de toute la
    veille ; ce pas (01 h CET / 02 h CEST) est hors fenêtre 06-23 h, donc sans
    effet sur les comptages publiés."""
    hour = pd.DatetimeIndex(times).hour.to_numpy()
    flux = np.empty_like(ssrd, dtype=np.float32)
    flux[0] = ssrd[0] if hour[0] == 1 else 0.0
    flux[1:] = ssrd[1:] - ssrd[:-1]
    flux[hour == 1] = ssrd[hour == 1]
    flux /= 3600.0                      # J/m² accumulés sur l'heure → W/m²
    np.clip(flux, 0.0, None, out=flux)  # bruit numérique
    return flux


# --- réduction -------------------------------------------------------------

def reduce_month(path, out, tz, thresholds, use_hours, twilight, bbox):
    ds = load_era5land(path, bbox)
    times = pd.DatetimeIndex(ds["time"].values)
    if times.tz is None:
        times_utc = times.tz_localize("UTC")
    else:
        times_utc = times.tz_convert("UTC")
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    Y, X = lat.size, lon.size
    year = int(times[0].year)
    month = int(times[0].month)
    ndays = calendar.monthrange(year, month)[1]

    # champs horaires (T,Y,X), float32
    t2m = ds["t2m"].values.astype(np.float32) - 273.15
    d2m = ds["d2m"].values.astype(np.float32) - 273.15
    ssrd = ds["ssrd"].values.astype(np.float32)
    ds.close()

    rh = calc_rh(t2m, d2m).astype(np.float32)
    rsds = deaccumulate_ssrd(ssrd, times_utc)
    del ssrd
    wbgt = calc_wbgt(t2m, rh, rsds).astype(np.float32)
    del t2m, d2m, rh, rsds

    elev = solar_elevation(times_utc, lat, lon)              # (T,Y,X)
    is_light = daylight_mask(elev, twilight)                 # (T,Y,X) bool
    del elev

    # heure locale (Europe/Paris, DST) — dépend du temps seul
    local_hour = times_utc.tz_convert(tz).hour.to_numpy()

    hours = list(range(use_hours[0], use_hours[1] + 1))
    thr = np.asarray(thresholds, dtype=np.float32)
    H, K = len(hours), thr.size

    n_fav_day = np.zeros((Y, X, H, K), dtype=np.int32)
    n_fav_dark = np.zeros((Y, X, H, K), dtype=np.int32)
    n_day = np.zeros((Y, X, H), dtype=np.int32)
    n_dark = np.zeros((Y, X, H), dtype=np.int32)
    n_tot = np.zeros((Y, X, H), dtype=np.int32)

    for hi, h in enumerate(hours):
        sel = np.where(local_hour == h)[0]
        if sel.size == 0:
            continue
        light = is_light[sel]                                # (n,Y,X)
        n_tot[:, :, hi] = sel.size
        nd = light.sum(axis=0)
        n_day[:, :, hi] = nd
        n_dark[:, :, hi] = sel.size - nd
        w = wbgt[sel]                                        # (n,Y,X)
        for ki in range(K):
            fav = w < thr[ki]
            fd = np.logical_and(fav, light).sum(axis=0)
            n_fav_day[:, :, hi, ki] = fd
            n_fav_dark[:, :, hi, ki] = np.logical_and(fav, ~light).sum(axis=0) \
                if True else 0
            # équivalent explicite : total favorable − favorable de jour
            n_fav_dark[:, :, hi, ki] = fav.sum(axis=0) - fd

    out_ds = xr.Dataset(
        data_vars=dict(
            n_fav_day=(("lat", "lon", "hour", "thr"), n_fav_day),
            n_fav_dark=(("lat", "lon", "hour", "thr"), n_fav_dark),
            n_day=(("lat", "lon", "hour"), n_day),
            n_dark=(("lat", "lon", "hour"), n_dark),
            n_tot=(("lat", "lon", "hour"), n_tot),
        ),
        coords=dict(lat=lat, lon=lon, hour=hours, thr=thr),
        attrs=dict(year=year, month=month, n_days=ndays, tz=tz,
                   civil_twilight_deg=twilight,
                   thresholds=",".join(f"{t:g}" for t in thresholds)),
    )
    out_ds["n_days"] = ((), np.int32(ndays))
    enc = {v: {"zlib": True, "complevel": 4} for v in out_ds.data_vars}
    out_ds.to_netcdf(out, encoding=enc)
    print(f"[reduce_month] {year}-{month:02d} · {Y}x{X} mailles · "
          f"{len(times)} pas · {ndays} j · seuils {list(thr)} → {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tz", default="Europe/Paris")
    p.add_argument("--thresholds", default="26,28,30,32")
    p.add_argument("--use-hours", nargs=2, type=int, default=[6, 23])
    p.add_argument("--civil-twilight", type=float, default=-6.0)
    p.add_argument("--bbox", default="")
    a = p.parse_args()
    thr = [float(x) for x in a.thresholds.split(",")]
    reduce_month(a.input, a.output, a.tz, thr, a.use_hours,
                 a.civil_twilight, a.bbox.strip())


if __name__ == "__main__":
    main()
