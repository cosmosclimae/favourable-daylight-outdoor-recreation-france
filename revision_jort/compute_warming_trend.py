#!/usr/bin/env python3
"""compute_warming_trend.py — révision JORT (R2, commentaire L572).

Tendance 1991-2025 du réchauffement en saison chaude (MJJAS) sur la France
métropolitaine et le domaine méditerranéen, à partir des MÊMES mensuels
ERA5-Land horaires que le pipeline (era5land_full_{year}-{month}.nc).

Variables annuelles (moyennes MJJAS sur les mailles du masque) :
  t2m_mean   : température moyenne à 2 m (°C)
  tmax_mean  : moyenne des maxima journaliers de T2m (jour LOCAL Europe/Paris)
  wbgt_max   : moyenne des maxima journaliers de WBGT (même formulation)
Tendance : Theil-Sen + Mann-Kendall (même estimateur que compute_trends.py).

Usage (depuis le dossier du projet, env climae-daylight activé) :
  python revision_jort/compute_warming_trend.py \
      --era5 /mnt/f/climae_era5land_Dashboard/raw/france/monthly \
      --mask revision_jort/mask_france_0p1.nc \
      --out  /mnt/f/climae/Daylight_FR/revision_jort
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from physics import calc_rh, calc_wbgt          # noqa: E402
from reduce_month import load_era5land  # noqa: E402

MED = (-1.0, 42.0, 7.5, 44.5)


def deaccumulate_ssrd_era5land(ssrd, times_utc):
    """Convention ERA5-Land : la valeur à 01 UTC = 1re heure du jour ; à 00 UTC = cumul
    des 24 h précédentes. Flux(t) = acc(t) - acc(t-1), sauf à 01 UTC où flux = acc(t).
    (Même convention que compute_s3_solar_sensitivity.py.)"""
    hour = pd.DatetimeIndex(times_utc).hour.to_numpy()
    flux = np.empty_like(ssrd, dtype=np.float32)
    flux[1:] = ssrd[1:] - ssrd[:-1]
    flux[0] = ssrd[0] if hour[0] == 1 else np.nan
    flux[hour == 1] = ssrd[hour == 1]
    if hour[0] != 1:                       # 1er pas sans antécédent : copie du suivant
        flux[0] = flux[1]
    np.clip(flux, 0.0, None, out=flux)
    return flux / 3600.0


def theil_sen_mk(years, y):
    T = len(years)
    iu, ju = np.triu_indices(T, 1)
    dv = y[ju] - y[iu]
    slope = np.median(dv / (years[ju] - years[iu]))
    S = np.sign(dv).sum()
    var_s = T * (T - 1) * (2 * T + 5) / 18
    z = (S - np.sign(S)) / np.sqrt(var_s) if S != 0 else 0.0
    return slope, 2 * norm.sf(abs(z))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--era5", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--years", nargs=2, type=int, default=[1991, 2025])
    p.add_argument("--months", nargs=2, type=int, default=[5, 9])
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    mk = xr.open_dataset(a.mask)["france"].values.astype(bool)
    cache = out / "warming_cache"
    cache.mkdir(exist_ok=True)
    rows, cell = [], {}
    for year in range(a.years[0], a.years[1] + 1):
        cf = cache / f"year_{year}.npz"
        if cf.exists():                       # reprise : année déjà calculée
            z = np.load(cf, allow_pickle=True)
            rows.extend(list(z["rows"]))
            print(f"[warming] {year} (cache)", flush=True)
            continue
        acc = {"t2m": [], "tmax": [], "wmax": [], "w": []}
        for month in range(a.months[0], a.months[1] + 1):
            f = Path(a.era5) / f"era5land_full_{year}-{month:02d}.nc"
            ds = load_era5land(f)
            times = pd.DatetimeIndex(ds["time"].values)
            times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
            lat, lon = ds["lat"].values, ds["lon"].values
            t2m = ds["t2m"].values.astype(np.float32) - 273.15
            d2m = ds["d2m"].values.astype(np.float32) - 273.15
            rs = deaccumulate_ssrd_era5land(ds["ssrd"].values.astype(np.float32), times)
            ds.close()
            wbgt = calc_wbgt(t2m, calc_rh(t2m, d2m), rs).astype(np.float32)
            day = times.tz_convert("Europe/Paris").normalize()
            days = np.unique(day)
            tmax = np.stack([np.nanmax(t2m[day == d], axis=0) for d in days])
            wmax = np.stack([np.nanmax(wbgt[day == d], axis=0) for d in days])
            # on ne garde que les jours du mois (le 1er jour local peut être incomplet)
            keep = np.array([pd.Timestamp(d).month == month for d in days])
            acc["t2m"].append(np.nanmean(t2m, axis=0) * t2m.shape[0])
            acc["w"].append(t2m.shape[0])
            acc["tmax"].append(tmax[keep])
            acc["wmax"].append(wmax[keep])
        t2m_y = np.nansum(acc["t2m"], axis=0) / np.sum(acc["w"])
        tmax_y = np.nanmean(np.concatenate(acc["tmax"]), axis=0)
        wmax_y = np.nanmean(np.concatenate(acc["wmax"]), axis=0)
        LON, LAT = np.meshgrid(lon, lat)
        med = mk & (LON >= MED[0]) & (LON <= MED[2]) & (LAT >= MED[1]) & (LAT <= MED[3])
        for name, m in (("France", mk), ("Mediterranean", med)):
            rows.append(dict(year=year, region=name,
                             t2m_mean=float(np.nanmean(t2m_y[m])),
                             tmax_mean=float(np.nanmean(tmax_y[m])),
                             wbgt_max_mean=float(np.nanmean(wmax_y[m]))))
        np.savez_compressed(cf, rows=np.array(rows[-2:], dtype=object),
                            t2m=t2m_y, tmax=tmax_y, wbgt_max=wmax_y)
        print(f"[warming] {year} ok", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "F_warming_series_MJJAS.csv", index=False)
    summ = []
    for (reg), g in df.groupby("region"):
        yrs = g["year"].values.astype(float)
        for v in ("t2m_mean", "tmax_mean", "wbgt_max_mean"):
            s, pv = theil_sen_mk(yrs, g[v].values)
            summ.append(dict(region=reg, variable=v, slope_per_decade=round(s * 10, 3),
                             change_1991_2025=round(s * 34, 2), p_value=pv,
                             mean_1991_2000=round(g[v].values[:10].mean(), 2),
                             mean_2016_2025=round(g[v].values[-10:].mean(), 2)))
    pd.DataFrame(summ).to_csv(out / "F_warming_trend_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
