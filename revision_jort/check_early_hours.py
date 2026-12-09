#!/usr/bin/env python3
"""Sensibilité fenêtre 06-23 h : le WBGT dépasse-t-il le seuil aux heures locales 04-05 ?
Si jamais, n_fav_day(04-05) = n_day(04-05) (purement astronomique, identique chaque année)
et les tendances de H_fav,day sont inchangées par l'extension de la fenêtre."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from physics import calc_rh, calc_wbgt          # noqa: E402
from solar import solar_elevation               # noqa: E402
from reduce_month import load_era5land          # noqa: E402
from compute_warming_trend import deaccumulate_ssrd_era5land  # noqa: E402

era5, mask_path, out, y0, y1 = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
mk = xr.open_dataset(mask_path)["france"].values.astype(bool)
out.mkdir(parents=True, exist_ok=True)
for year in range(y0, y1 + 1):
    f_out = out / f"early_{year}.csv"
    if f_out.exists():
        continue
    rows = []
    for month in range(5, 10):
        ds = load_era5land(Path(era5) / f"era5land_full_{year}-{month:02d}.nc")
        t = pd.DatetimeIndex(ds["time"].values).tz_localize("UTC")
        lh = t.tz_convert("Europe/Paris").hour.to_numpy()
        rs = deaccumulate_ssrd_era5land(ds["ssrd"].values.astype(np.float32), t)
        sel = np.isin(lh, [4, 5, 6])
        ta = ds["t2m"].values[sel].astype(np.float32) - 273.15
        td = ds["d2m"].values[sel].astype(np.float32) - 273.15
        w = calc_wbgt(ta, calc_rh(ta, td), rs[sel])
        elev = solar_elevation(t[sel], ds["lat"].values, ds["lon"].values)
        ds.close()
        for h in (4, 5, 6):
            m = lh[sel] == h
            wh = np.where(mk[None], w[m], np.nan)
            light = (elev[m] > -6.0) & mk[None]
            rows.append(dict(year=year, month=month, hour=h,
                             wbgt_max=float(np.nanmax(wh)),
                             n_cellhours_ge28=int(np.nansum(wh >= 28.0)),
                             n_cellhours_ge26=int(np.nansum(wh >= 26.0)),
                             n_light_cellhours=int(light.sum())))
    pd.DataFrame(rows).to_csv(f_out, index=False)
    print(f"[early] {year} max04-05={max(r['wbgt_max'] for r in rows if r['hour'] < 6):.1f}", flush=True)
