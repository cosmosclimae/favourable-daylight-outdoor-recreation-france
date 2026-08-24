# -*- coding: utf-8 -*-
"""
physics.py — briques WBGT, identiques à la méthode standard CosmosClimae
(reprises verbatim du pipeline dashboard pour garantir la cohérence).

    WBGT = 0.7·Tw(Stull 2011) + 0.2·Tg(Hajizadeh 2017) + 0.1·Ta

Le proxy de globe de Hajizadeh ne dépend que de (ssrd, Ta, RH) : pas de vent.
La nuit ssrd=0 → Tg = 1.184·Ta − 0.0789·RH − 2.739, soit un WBGT d'ombre,
ce qui est la quantité correcte pour les heures sans charge solaire.
"""

import numpy as np


def sat_vapour_pressure(t_c):
    """Pression de vapeur saturante (hPa), formulation de Bolton."""
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def calc_rh(t_c, td_c):
    """Humidité relative (%) à partir de T et point de rosée."""
    return np.clip(100.0 * sat_vapour_pressure(td_c) / sat_vapour_pressure(t_c),
                   0.0, 100.0)


def calc_tw_stull(t_c, rh):
    """Température du thermomètre mouillé, Stull (2011)."""
    return (t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t_c + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh) - 4.686035)


def calc_tg_proxy(t_c, rh, rsds):
    """Proxy de température de globe, Hajizadeh et al. (2017).
    rsds en W/m². Sans terme infrarouge descendant (strd) : nuit sous-estimée
    en absolu mais sans charge solaire — ce qui est correct pour ce papier."""
    return 0.01498 * rsds + 1.184 * t_c - 0.0789 * rh - 2.739


def calc_wbgt(t_c, rh, rsds):
    """WBGT extérieur = 0.7 Tw + 0.2 Tg + 0.1 Ta (°C)."""
    return (0.7 * calc_tw_stull(t_c, rh)
            + 0.2 * calc_tg_proxy(t_c, rh, rsds)
            + 0.1 * t_c)
