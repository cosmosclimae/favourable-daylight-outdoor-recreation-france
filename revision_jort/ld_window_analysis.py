#!/usr/bin/env python3
"""Révision JORT (audit A1/A5) : tendances absolues H_fav,day, H_fav,dark et LD,
fenêtre 06-23 h vs 04-23 h. Les heures 04 et 05 sont thermiquement favorables
dans 100 % des mailles-heures 1991-2025 (WBGT max 25.8 °C, early_hours/), donc
elles s'ajoutent comme heures favorables, classées jour/nuit par l'élévation
solaire (> -6°) au même instant UTC que dans reduce_month.py.
Usage : python ld_window_analysis.py <Daylight_FR> <sortie>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from solar import solar_elevation
from scipy.stats import norm

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
MED_BBOX = (-1.0, 42.0, 7.5, 44.5)

def ts_mk(years, data):
    T = years.size; iu, ju = np.triu_indices(T, k=1)
    dt = (years[ju]-years[iu]).astype(float); dv = data[ju]-data[iu]
    shp = (-1,)+(1,)*(data.ndim-1)
    slope = np.nanmedian(dv/dt.reshape(shp), axis=0)
    S = np.nansum(np.sign(dv), axis=0); var = T*(T-1.0)*(2*T+5.0)/18.0
    z = np.where(S>0,(S-1)/np.sqrt(var),np.where(S<0,(S+1)/np.sqrt(var),0.0))
    return slope, 2*norm.sf(np.abs(z))

mk = xr.open_dataset(Path(__file__).with_name("mask_france_0p1.nc"))
fr = mk.france.values.astype(bool)
years, rec = [], {t: {k: [] for k in ("D","K","cD","cK")} for t in (26.0, 28.0)}
for f in sorted((ROOT/"annual").glob("annual_*.nc")):
    ds = xr.open_dataset(f).sel(month=slice(5, 9)); y = int(ds.attrs["year"])
    nd = float(ds.n_days.sum()); lat, lon = ds.lat.values, ds.lon.values
    days = pd.date_range(f"{y}-05-01", f"{y}-09-30", freq="D")
    loc = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in (4, 5)]).tz_localize("Europe/Paris")
    light = solar_elevation(loc.tz_convert("UTC").tz_localize(None), lat, lon) > -6.0
    cD = light.sum(0)/nd; cK = (~light).sum(0)/nd
    for t in rec:
        rec[t]["D"].append((ds.n_fav_day.sel(thr=t).sum(("month","hour"))/nd).values)
        rec[t]["K"].append((ds.n_fav_dark.sel(thr=t).sum(("month","hour"))/nd).values)
        rec[t]["cD"].append(cD); rec[t]["cK"].append(cK)
    years.append(y); ds.close()
years = np.array(years)
LON, LAT = np.meshgrid(lon, lat)
med = fr & (LON>=MED_BBOX[0]) & (LON<=MED_BBOX[2]) & (LAT>=MED_BBOX[1]) & (LAT<=MED_BBOX[3])
rep, rows = {}, []
for t, r in rec.items():
    D, K, cD, cK = (np.stack(r[k]) for k in ("D","K","cD","cK"))
    win = {"06-23": (D, K), "04-23": (D+cD, K+cK)}
    for w, (d, k) in win.items():
        ld = 100*k/(d+k)
        for name, arr, unit in (("Hfav_day", d, 600), ("Hfav_dark", k, 600), ("LD", ld, 10)):
            s, p = ts_mk(years, arr); sc = s*unit
            rep[f"{w}_thr{t:g}_{name}_cell_median_trend"] = float(np.nanmedian(sc[fr]))
            rep[f"{w}_thr{t:g}_{name}_cell_mean_trend"] = float(np.nanmean(sc[fr]))
            rep[f"{w}_thr{t:g}_{name}_share_sig_pct"] = float(100*np.mean(p[fr] < 0.05))
            for reg, m in (("France", fr), ("Med", med)):
                ser = np.nanmean(arr[:, m], 1); ss, pp = ts_mk(years, ser[:, None])
                rep[f"{w}_thr{t:g}_{name}_{reg}_series_trend"] = float(ss[0]*unit)
                rep[f"{w}_thr{t:g}_{name}_{reg}_series_p"] = float(pp[0])
                rep[f"{w}_thr{t:g}_{name}_{reg}_mean_1991_2000"] = float(ser[:10].mean())
                rep[f"{w}_thr{t:g}_{name}_{reg}_mean_2016_2025"] = float(ser[-10:].mean())
            if name == "LD": globals()[f"ld_{w}_{t:g}"] = sc
    a, b = globals()[f"ld_06-23_{t:g}"][fr], globals()[f"ld_04-23_{t:g}"][fr]; ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
    rep[f"thr{t:g}_LDtrend_corr_06vs04"] = float(np.corrcoef(a, b)[0, 1])
    rep[f"thr{t:g}_LDtrend_diff_median_04minus06"] = float(np.nanmedian(b-a))
    rep[f"thr{t:g}_LDtrend_diff_maxabs"] = float(np.nanmax(np.abs(b-a)))
    dD = np.stack(r["cD"])[:, fr].mean(1)
    rep[f"added_light_h_per_day_France_min_max"] = [float(dD.min()), float(dD.max())]
rep["units"] = "Hfav: min/day/decade; LD: percentage points/decade; means: h/day or %"
(OUT/"G_ld_window_report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
