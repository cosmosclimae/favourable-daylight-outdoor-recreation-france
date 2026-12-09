#!/usr/bin/env python3
"""Durée du jour, crépuscule civil et midi solaire (heure légale d'été) selon la latitude.
Algorithme NOAA (même famille que solar.py du pipeline). Pas de donnée externe."""
import numpy as np
import pandas as pd


def sun_events(lat, lon, doy, utc_offset_h):
    g = 2 * np.pi / 365 * (doy - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    phi = np.radians(lat)
    noon_min = 720 - 4 * lon - eqt + 60 * utc_offset_h

    def half_arc(elev_deg):
        c = (np.sin(np.radians(elev_deg)) - np.sin(phi) * np.sin(decl)) / (np.cos(phi) * np.cos(decl))
        return np.degrees(np.arccos(np.clip(c, -1, 1))) * 4  # minutes
    h0 = half_arc(-0.833)
    h6 = half_arc(-6.0)
    return dict(solar_noon_h=noon_min / 60, sunset_h=(noon_min + h0) / 60,
                civil_dusk_h=(noon_min + h6) / 60, day_length_h=2 * h0 / 60,
                civil_twilight_evening_min=h6 - h0)


rows = []
for doy, label in ((172, "21 June"), (227, "15 August")):
    for lat in (0, 10, 20, 30, 37.4, 43.6, 48.4, 50.8, 55, 60):
        e = sun_events(lat, 0.0, doy, 0)
        rows.append(dict(date=label, lat=lat, day_length_h=round(e["day_length_h"], 2),
                         evening_civil_twilight_min=round(e["civil_twilight_evening_min"], 1)))
lat_tab = pd.DataFrame(rows)

cities = {  # lon, lat ; offset = heure légale d'été (UTC+2 en France/Espagne)
    "Brest": (-4.49, 48.39), "Strasbourg": (7.75, 48.58), "Montpellier": (3.88, 43.61),
    "Nice": (7.27, 43.70), "Lille": (3.06, 50.63), "Seville": (-5.98, 37.39),
    "A Coruna": (-8.41, 43.36),
}
crows = []
for doy, label in ((172, "21 June"), (227, "15 August")):
    for c, (lo, la) in cities.items():
        e = sun_events(la, lo, doy, 2)
        f = lambda h: f"{int(h)}:{int(round((h % 1) * 60)):02d}"
        crows.append(dict(date=label, city=c, solar_noon_CEST=f(e["solar_noon_h"]),
                          sunset_CEST=f(e["sunset_h"]), civil_dusk_CEST=f(e["civil_dusk_h"]),
                          day_length_h=round(e["day_length_h"], 2)))
city_tab = pd.DataFrame(crows)
lat_tab.to_csv("out/E_daylength_by_latitude.csv", index=False)
city_tab.to_csv("out/E_cities_solar_times_CEST.csv", index=False)
print(lat_tab.to_string(index=False)); print(); print(city_tab.to_string(index=False))
