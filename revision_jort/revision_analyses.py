#!/usr/bin/env python3
"""Analyses complémentaires pour la révision JORT (JORTOUR-D-26-00795).

Lit les sorties existantes du pipeline (annual/, trends/, cross_dataEs/, hour_decade/)
et produit :
  A. série annuelle 1991-2025 de H_fav,day (France, Méditerranée), tous seuils
  B. tendance du créneau du soir 17-21 h (heure légale) et du matin 06-09 h
  C. sensibilité du seuil de haute exposition (75e, 80e, 90e percentiles)
  D. conversion des différences de probabilité de la Fig. 2 en jours/mois
Usage : python revision_analyses.py <dossier Daylight_FR> <dossier sortie> <ne10.geojson>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm
from shapely import contains_xy
from shapely.geometry import shape

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
NE = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

MED_BBOX = (-1.0, 42.0, 7.5, 44.5)
OUTDOOR = r"^(?:d[ée]couvert|site naturel|site naturel am[ée]nag[ée])$"
METRO_REGIONS = {
    "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté", "Bretagne",
    "Centre-Val de Loire", "Corse", "Grand Est", "Hauts-de-France",
    "Île-de-France", "Normandie", "Nouvelle-Aquitaine", "Occitanie",
    "Pays de la Loire", "Provence-Alpes-Côte d'Azur",
}
report = {}


def france_mask(lon, lat):
    gj = json.loads(NE.read_text())
    geom = next(shape(f["geometry"]) for f in gj["features"]
                if f["properties"].get("ADMIN") == "France")
    geom = geom.buffer(0.06)
    xx, yy = np.meshgrid(lon, lat)
    return contains_xy(geom, xx, yy)


def theil_sen_mk(years, data):
    """Même estimateur que compute_trends.py (Sen + MK sans correction de rang)."""
    T = years.size
    iu, ju = np.triu_indices(T, k=1)
    dt = (years[ju] - years[iu]).astype(float)
    dv = data[ju] - data[iu]
    shp = (-1,) + (1,) * (data.ndim - 1)
    slope = np.nanmedian(dv / dt.reshape(shp), axis=0)
    S = np.nansum(np.sign(dv), axis=0)
    var_s = T * (T - 1.0) * (2.0 * T + 5.0) / 18.0
    z = np.where(S > 0, (S - 1) / np.sqrt(var_s),
                 np.where(S < 0, (S + 1) / np.sqrt(var_s), 0.0))
    return slope, 2.0 * norm.sf(np.abs(z))


# ---------------------------------------------------------------- A + B
files = sorted((ROOT / "annual").glob("annual_*.nc"))
years, hday, slots = [], [], {"evening_17_21": [], "morning_06_09": []}
for f in files:
    ds = xr.open_dataset(f)
    sub = ds.sel(month=slice(5, 9))
    nd = float(sub["n_days"].sum())
    fav = sub["n_fav_day"].sum("month")                       # (lat,lon,hour,thr)
    hday.append((fav.sum("hour") / nd).values)                 # (lat,lon,thr) h/j
    slots["evening_17_21"].append((fav.sel(hour=slice(17, 21)).sum("hour") / nd).values)
    slots["morning_06_09"].append((fav.sel(hour=slice(6, 9)).sum("hour") / nd).values)
    years.append(int(ds.attrs["year"]))
    lat, lon, thr = ds.lat.values, ds.lon.values, ds.thr.values
    ds.close()
years = np.array(years)
hday = np.stack(hday)                                          # (T,lat,lon,thr)
mask = france_mask(lon, lat)
LON, LAT = np.meshgrid(lon, lat)
med = mask & (LON >= MED_BBOX[0]) & (LON <= MED_BBOX[2]) & (LAT >= MED_BBOX[1]) & (LAT <= MED_BBOX[3])
report["n_cells_france"] = int(mask.sum())
report["n_cells_med"] = int(med.sum())

rows = []
for ki, t in enumerate(thr):
    for name, m in (("France", mask), ("Mediterranean", med)):
        series = hday[:, m, ki].mean(axis=1)
        s, p = theil_sen_mk(years, series[:, None])
        for y, v in zip(years, series):
            rows.append(dict(region=name, thr=float(t), year=int(y), H_fav_day_h=float(v)))
        report[f"series_slope_{name}_{t:g}_min_per_decade"] = float(s[0] * 600)
        report[f"series_p_{name}_{t:g}"] = float(p[0])
        report[f"series_mean_1991_2000_{name}_{t:g}_h"] = float(series[:10].mean())
        report[f"series_mean_2016_2025_{name}_{t:g}_h"] = float(series[-10:].mean())
pd.DataFrame(rows).to_csv(OUT / "A_annual_series_Hfavday.csv", index=False)

# vérification : la pente par maille recalculée doit coïncider avec trends_MJJAS.nc
k28 = int(np.argmin(np.abs(thr - 28)))
s_cell, p_cell = theil_sen_mk(years, hday[..., k28])
tr = xr.open_dataset(ROOT / "trends" / "trends_MJJAS.nc")
diff = np.abs(s_cell * 10 - tr.slope_hfavday.values)[mask]   # fichier en h/jour/décennie
report["check_max_abs_diff_slope_vs_trendsfile_min_dec"] = float(np.nanmax(diff) * 60)
report["france_cell_slope_p80_loss_min_dec"] = float(np.nanpercentile(-s_cell[mask]*600, 80))
report["france_cell_slope_max_loss_min_dec"] = float(np.nanmax(-s_cell[mask]*600))
report["season_hours_lost_1991_2025_maxcell"] = float(np.nanmax(-s_cell[mask])*34*153)
report["season_hours_lost_1991_2025_med_mean"] = float(np.nanmean(-s_cell[med])*34*153)

for slot, arr in slots.items():
    arr = np.stack(arr)[..., k28]
    s, p = theil_sen_mk(years, arr)
    s_min = s * 600                                             # min/jour/décennie
    sm = s_min[mask]
    report[f"{slot}_cell_median_min_dec"] = float(np.nanmedian(sm))
    report[f"{slot}_cell_p05_min_dec"] = float(np.nanpercentile(sm, 5))
    report[f"{slot}_share_sig_loss_pct"] = float(100 * np.mean((sm < 0) & (p[mask] < 0.05)))
    report[f"{slot}_share_any_gain_pct"] = float(100 * np.mean(sm > 0))
    report[f"{slot}_med_mean_min_dec"] = float(np.nanmean(s_min[med]))
    report[f"{slot}_france_mean_min_dec"] = float(np.nanmean(sm))
    sm_series_fr = arr[:, mask].mean(axis=1)
    sm_series_med = arr[:, med].mean(axis=1)
    for nm, se in (("France", sm_series_fr), ("Mediterranean", sm_series_med)):
        ss, pp = theil_sen_mk(years, se[:, None])
        report[f"{slot}_series_{nm}_min_dec"] = float(ss[0] * 600)
        report[f"{slot}_series_{nm}_p"] = float(pp[0])
        report[f"{slot}_series_{nm}_mean_h_1991_2000"] = float(se[:10].mean())
        report[f"{slot}_series_{nm}_mean_h_2016_2025"] = float(se[-10:].mean())
    np.save(OUT / f"B_{slot}_slope_min_dec.npy", np.where(mask, s_min, np.nan))
    np.save(OUT / f"B_{slot}_p.npy", np.where(mask, p, np.nan))

# full-day share in the 17-21 slot
total_slope = s_cell * 600
report["fullday_france_mean_min_dec"] = float(np.nanmean(total_slope[mask]))
report["fullday_med_mean_min_dec"] = float(np.nanmean(total_slope[med]))

# ---------------------------------------------------------------- C
df = pd.read_parquet(ROOT / "cross_dataEs" / "cross_MJJAS.parquet")
df = df[df["equip_nature"].fillna("").str.match(OUTDOOR, case=False)]
df = df[df["lon"].between(-5.5, 10.0) & df["lat"].between(41.0, 51.5)]
df = df[df["reg_nom"].isin(METRO_REGIONS)].dropna(subset=["slope_hfavday"]).copy()
report["n_outdoor_facilities"] = int(len(df))
df["loss"] = -df["slope_hfavday"] * 60   # fichier en h/jour/décennie
df["gx"] = np.round(df["lon"] / 0.1).astype(int)
df["gy"] = np.round(df["lat"] / 0.1).astype(int)
cells = df.groupby(["gx", "gy"])["loss"].median()
report["facility_median_trend_min_dec"] = float(-df["loss"].median())
report["regional_median_trend_min_dec"] = (-df.groupby("reg_nom")["loss"].median()).round(2).to_dict()
lit = df["lit_status"].astype(str).str.lower()
sens = []
for q in (0.75, 0.80, 0.90):
    thr_q = float(cells.quantile(q))
    hi = df["loss"] >= thr_q
    g = df.assign(hi=hi, lit=lit).groupby("reg_nom")
    tab = pd.DataFrame({
        "share_high_pct": 100 * g["hi"].mean(),
        "high_lit_pct": 100 * g.apply(lambda x: (x.hi & (x.lit == "yes")).mean(), include_groups=False),
        "high_unlit_pct": 100 * g.apply(lambda x: (x.hi & (x.lit == "no")).mean(), include_groups=False),
    }).round(1)
    tab["quantile"] = q
    tab["threshold_min_dec"] = round(thr_q, 2)
    sens.append(tab.reset_index())
    top = tab.sort_values("share_high_pct", ascending=False).index[:3].tolist()
    report[f"q{int(q*100)}_threshold_min_dec"] = round(thr_q, 2)
    report[f"q{int(q*100)}_top3_regions"] = top
    report[f"q{int(q*100)}_national_share_high_pct"] = round(100 * hi.mean(), 1)
pd.concat(sens).to_csv(OUT / "C_high_exposure_percentile_sensitivity.csv", index=False)

# ---------------------------------------------------------------- D
p0 = xr.open_dataset(ROOT / "hour_decade" / "prob_1991-2000.nc")
p1 = xr.open_dataset(ROOT / "hour_decade" / "prob_2016-2025.nc")
d = (p1["P_fav"] - p0["P_fav"]).where(xr.DataArray(med, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}))
dm = d.mean(("lat", "lon"))                                    # (month,hour)
ndays = {4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31}
dd = dm.to_pandas()
dd.to_csv(OUT / "D_fig2_mediterranean_prob_difference.csv")
days = dd.mul(pd.Series(ndays), axis=0)
days.round(2).to_csv(OUT / "D_fig2_difference_in_days_per_month.csv")
report["fig2_min_prob_diff"] = float(dd.values.min())
mi = np.unravel_index(np.argmin(dd.values), dd.shape)
report["fig2_min_at_month_hour"] = [int(dd.index[mi[0]]), int(dd.columns[mi[1]])]
report["fig2_min_in_days_per_month"] = float(days.values.min())
jul_aug = days.loc[[7, 8], 14:17]
report["fig2_julaug_14_17_mean_days_per_month"] = float(jul_aug.values.mean())

(OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps(report, indent=2, ensure_ascii=False))
