#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_trends.py — étape 6. Tendances par maille sur la série ANNUELLE (35
points) d'une saison : pente de Theil-Sen (robuste) + test de Mann-Kendall
(non-paramétrique, insensible aux valeurs caniculaires extrêmes).

Deux variables suivies au seuil principal :
    H_fav_day  (fenêtre diurne favorable, h/jour)  → pente en h/jour/décennie
    D_light    (dépendance à l'éclairage, fraction) → pente par décennie

Sortie trends_{season}.nc, dims (lat, lon) :
    slope_hfavday, p_hfavday, slope_dlight, p_dlight, n_years
"""

import argparse
import numpy as np
import xarray as xr
from scipy.stats import norm


def _season_series(inputs, m0, m1, wbgt_main):
    """Renvoie years (Y,), Hday (T,Y,X), Dlight (T,Y,X) pour la saison."""
    years, hday, dlight = [], [], []
    for f in sorted(inputs):
        ds = xr.open_dataset(f)
        ki = int(np.argmin(np.abs(ds["thr"].values - wbgt_main)))
        msel = (ds["month"] >= m0) & (ds["month"] <= m1)
        sub = ds.sel(month=ds["month"][msel])
        ndays = float(sub["n_days"].sum("month").values)
        fav_day = sub["n_fav_day"].isel(thr=ki).sum(("hour", "month"))
        fav_dark = sub["n_fav_dark"].isel(thr=ki).sum(("hour", "month"))
        fav_tot = fav_day + fav_dark
        hday.append((fav_day / ndays).astype("float32").values)
        dl = xr.where(fav_tot > 0, fav_dark / fav_tot, np.nan)
        dlight.append(dl.astype("float32").values)
        years.append(int(ds.attrs["year"]))
        ds.close()
    order = np.argsort(years)
    years = np.array(years)[order]
    hday = np.stack([hday[i] for i in order], axis=0)
    dlight = np.stack([dlight[i] for i in order], axis=0)
    return years, hday, dlight


def theil_sen_mk(years, data):
    """Theil-Sen (par an) et p Mann-Kendall, vectorisés sur (Y,X).
    data : (T,Y,X). Renvoie slope_per_year (Y,X), p (Y,X)."""
    T = years.size
    iu, ju = np.triu_indices(T, k=1)                       # paires i<j
    dt = (years[ju] - years[iu]).astype(np.float64)        # (P,)
    dv = data[ju] - data[iu]                               # (P,Y,X)
    # pente de Sen : médiane des pentes par paire
    slopes = dv / dt[:, None, None]
    slope = np.nanmedian(slopes, axis=0)                   # (Y,X)
    # statistique S de Mann-Kendall
    S = np.nansum(np.sign(dv), axis=0)                     # (Y,X)
    var_s = T * (T - 1.0) * (2.0 * T + 5.0) / 18.0         # sans corr. de rang
    z = np.zeros_like(S, dtype=np.float64)
    pos = S > 0
    neg = S < 0
    z[pos] = (S[pos] - 1.0) / np.sqrt(var_s)
    z[neg] = (S[neg] + 1.0) / np.sqrt(var_s)
    p = 2.0 * norm.sf(np.abs(z))
    # mailles sans données (mer) → NaN
    allnan = np.all(~np.isfinite(data), axis=0)
    slope[allnan] = np.nan
    p[allnan] = np.nan
    return slope.astype("float32"), p.astype("float32")


def compute_trends(inputs, output, m0, m1, wbgt_main):
    years, hday, dlight = _season_series(inputs, m0, m1, wbgt_main)
    ref = xr.open_dataset(sorted(inputs)[0])
    lat, lon = ref["lat"].values, ref["lon"].values
    ref.close()

    s_h, p_h = theil_sen_mk(years, hday)
    s_d, p_d = theil_sen_mk(years, dlight)

    out = xr.Dataset(
        data_vars=dict(
            slope_hfavday=(("lat", "lon"), s_h * 10.0),    # /an → /décennie
            p_hfavday=(("lat", "lon"), p_h),
            slope_dlight=(("lat", "lon"), s_d * 10.0),
            p_dlight=(("lat", "lon"), p_d),
        ),
        coords=dict(lat=lat, lon=lon),
        attrs=dict(season_months=f"{m0}-{m1}", wbgt_main=wbgt_main,
                   n_years=int(years.size),
                   units="slope in h/day/decade (hfavday) ; /decade (dlight)"),
    )
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    out.to_netcdf(output, encoding=enc)
    print(f"[compute_trends] saison {m0}-{m1} · {years.size} ans → {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--season-months", nargs=2, type=int, required=True)
    p.add_argument("--wbgt-main", type=float, default=28.0)
    a = p.parse_args()
    compute_trends(a.inputs, a.output, a.season_months[0], a.season_months[1],
                   a.wbgt_main)


if __name__ == "__main__":
    main()
