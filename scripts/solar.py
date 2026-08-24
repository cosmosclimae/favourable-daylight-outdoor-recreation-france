# -*- coding: utf-8 -*-
"""
solar.py — position solaire astronomique (algorithme NOAA), sans dépendance
externe (pas de pvlib). Précision < ~0.5°, largement suffisante pour une
frontière à −6° (crépuscule civil) au pas horaire.

C'est LA pièce qui fait le papier : le « jour » n'est PAS un créneau horaire
fixe mais l'élévation solaire réelle, qui raccourcit en épaule (sep-oct).

Convention :
    daylight  (lumière naturelle) : élévation > CIVIL_TWILIGHT_DEG (−6°)
    dark      (éclairage requis)  : élévation ≤ CIVIL_TWILIGHT_DEG
La borne à −6° (et non au coucher géométrique 0°) laisse honnêtement jouer au
crépuscule civil sans projecteurs.
"""

import numpy as np
import pandas as pd

CIVIL_TWILIGHT_DEG = -6.0


def _solar_geometry(times_utc):
    """gamma, équation du temps (min), déclinaison (rad) — vecteurs (T,)."""
    idx = pd.DatetimeIndex(times_utc)
    doy = idx.dayofyear.to_numpy().astype(np.float64)
    hod = (idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
           + idx.second.to_numpy() / 3600.0)
    g = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hod - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075
                       + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918
            - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return hod, eqtime, decl


def solar_elevation(times_utc, lat, lon):
    """Élévation solaire (degrés), tableau (T, Y, X) float32.

    times_utc : DatetimeIndex UTC (T,)
    lat, lon  : vecteurs 1D (Y,), (X,) en degrés (lon est positif).
    """
    hod, eqtime, decl = _solar_geometry(times_utc)          # (T,)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)

    minutes = hod * 60.0                                    # (T,)
    # temps solaire vrai (min) : dépend du temps et de la longitude
    tst = minutes[:, None] + eqtime[:, None] + 4.0 * lon[None, :]   # (T,X)
    ha = np.deg2rad(tst / 4.0 - 180.0)                      # angle horaire (T,X)

    lat_r = np.deg2rad(lat)
    sin_dec = np.sin(decl)[:, None, None]                  # (T,1,1)
    cos_dec = np.cos(decl)[:, None, None]
    sin_lat = np.sin(lat_r)[None, :, None]                 # (1,Y,1)
    cos_lat = np.cos(lat_r)[None, :, None]
    cos_ha = np.cos(ha)[:, None, :]                        # (T,1,X)

    cos_zen = sin_lat * sin_dec + cos_lat * cos_dec * cos_ha   # (T,Y,X)
    np.clip(cos_zen, -1.0, 1.0, out=cos_zen)
    elev = 90.0 - np.rad2deg(np.arccos(cos_zen))
    return elev.astype(np.float32)


def daylight_mask(elev, twilight_deg=CIVIL_TWILIGHT_DEG):
    """Masque booléen 'lumière naturelle' (élévation > seuil crépusculaire)."""
    return elev > twilight_deg


def event_local_hours(year, month, lat, lon, tz="Europe/Paris",
                      elevations=(0.0, CIVIL_TWILIGHT_DEG)):
    """Heures locales moyennes (jour milieu de mois) de lever/coucher pour
    chaque angle d'élévation demandé, tableaux (Y, X) en heures décimales.

    Renvoie un dict {angle: (rise_hh, set_hh)} avec rise_hh/set_hh (Y,X).
    Utilisé pour superposer les courbes solaires sur la figure heure×décennie.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    mid = pd.Timestamp(year=int(year), month=int(month), day=15)
    # géométrie au midi solaire du jour milieu de mois
    _, eqtime, decl = _solar_geometry(pd.DatetimeIndex([mid + pd.Timedelta(hours=12)]))
    eqtime = float(eqtime[0])
    decl = float(decl[0])
    # décalage horaire local (CEST = +2 sur la saison chaude), robuste via pandas
    off = pd.Timestamp(mid, tz=tz).utcoffset().total_seconds() / 3600.0

    lat_r = np.deg2rad(lat)[:, None]                       # (Y,1)
    lon_b = lon[None, :]                                   # (1,X)
    out = {}
    for e0 in elevations:
        cos_h = ((np.sin(np.deg2rad(e0)) - np.sin(lat_r) * np.sin(decl))
                 / (np.cos(lat_r) * np.cos(decl)))
        cos_h = np.clip(cos_h, -1.0, 1.0)                  # (Y,1) → broadcast
        H_deg = np.rad2deg(np.arccos(cos_h))               # demi-arc diurne (Y,1)
        # temps solaire (h) : lever = 12 − H/15 ; coucher = 12 + H/15
        rise_tst = 12.0 - H_deg / 15.0
        set_tst = 12.0 + H_deg / 15.0
        # tst = utc_min + eqtime + 4*lon ⇒ utc_h = tst_h − (eqtime + 4*lon)/60
        corr = (eqtime + 4.0 * lon_b) / 60.0               # (1,X)
        rise_local = (rise_tst - corr) + off               # (Y,X)
        set_local = (set_tst - corr) + off
        out[e0] = (np.broadcast_to(rise_local, (lat.size, lon.size)).astype(np.float32),
                   np.broadcast_to(set_local, (lat.size, lon.size)).astype(np.float32))
    return out
