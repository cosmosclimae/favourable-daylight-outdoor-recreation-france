#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_s3_solar_sensitivity.py

Exact sensitivity of H_fav_day to the definition of natural light:
  A) solar elevation >=  0 deg
  B) solar elevation >= -6 deg (civil twilight; main definition)

Reads original hourly ERA5-Land files and computes the exact hourly
intersection WBGT < threshold AND solar elevation criterion.

Default outputs:
  /mnt/f/climae/Daylight_FR/sensitivity_solar/annual/annual_solar_YYYY.nc
  /mnt/f/climae/Daylight_FR/sensitivity_solar/trends_solar_sensitivity_MJJAS.nc
"""

from __future__ import annotations

import argparse
import calendar
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import kendalltau, theilslopes


DEFAULT_RAW_TEMPLATE = (
    "/mnt/f/climae_era5land_Dashboard/raw/france/monthly/"
    "era5land_full_{year}-{month:02d}.nc"
)
DEFAULT_ROOT = Path("/mnt/f/climae/Daylight_FR")
DEFAULT_OUTROOT = DEFAULT_ROOT / "sensitivity_solar"
DEFAULT_MAIN_TRENDS = DEFAULT_ROOT / "trends" / "trends_MJJAS.nc"

DEFAULT_MONTHS = [5, 6, 7, 8, 9]
DEFAULT_THRESHOLD = 28.0
DEFAULT_YEAR_START = 1991
DEFAULT_YEAR_END = 2025


def _normalise_dataset(ds: xr.Dataset) -> xr.Dataset:
    rename = {}

    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        rename["valid_time"] = "time"
    elif "time" not in ds.coords and "time" not in ds.dims:
        raise ValueError(f"Aucune coordonnée temporelle: {list(ds.coords)}")

    if "latitude" in ds.coords or "latitude" in ds.dims:
        rename["latitude"] = "lat"
    elif "lat" not in ds.coords and "lat" not in ds.dims:
        raise ValueError(f"Aucune latitude: {list(ds.coords)}")

    if "longitude" in ds.coords or "longitude" in ds.dims:
        rename["longitude"] = "lon"
    elif "lon" not in ds.coords and "lon" not in ds.dims:
        raise ValueError(f"Aucune longitude: {list(ds.coords)}")

    if rename:
        ds = ds.rename(rename)

    if "number" in ds.dims and ds.sizes["number"] == 1:
        ds = ds.isel(number=0, drop=True)

    if "expver" in ds.dims:
        if ds.sizes["expver"] == 1:
            ds = ds.isel(expver=0, drop=True)
        else:
            merged = {}
            for name, da in ds.data_vars.items():
                if "expver" not in da.dims:
                    merged[name] = da
                    continue
                out = da.isel(expver=0)
                for k in range(1, ds.sizes["expver"]):
                    out = out.combine_first(da.isel(expver=k))
                merged[name] = out
            coords = {
                k: v for k, v in ds.coords.items()
                if k != "expver"
            }
            ds = xr.Dataset(merged, coords=coords, attrs=ds.attrs)

    # ERA5 / ERA5-Land naming aliases.
    # Some archives use ECMWF short names (2t, 2d, 10u, 10v),
    # while newer CDS exports often expose t2m, d2m, u10, v10.
    aliases = {}
    if "t2m" not in ds.data_vars and "2t" in ds.data_vars:
        aliases["2t"] = "t2m"
    if "d2m" not in ds.data_vars and "2d" in ds.data_vars:
        aliases["2d"] = "d2m"
    if "u10" not in ds.data_vars and "10u" in ds.data_vars:
        aliases["10u"] = "u10"
    if "v10" not in ds.data_vars and "10v" in ds.data_vars:
        aliases["10v"] = "v10"

    if aliases:
        ds = ds.rename(aliases)

    required = {"t2m", "d2m", "ssrd"}
    missing = required - set(ds.data_vars)
    if missing:
        raise ValueError(
            f"Variables absentes après normalisation: {sorted(missing)} ; "
            f"disponibles={list(ds.data_vars)}"
        )

    ds = ds.sortby("lon")
    ds = ds.sortby("lat", ascending=False)
    ds = ds.assign_coords(
        lat=np.round(ds["lat"].values.astype(float), 6),
        lon=np.round(ds["lon"].values.astype(float), 6),
    )
    return ds


def _relative_humidity(t2m_k, d2m_k):
    ta = t2m_k - 273.15
    td = d2m_k - 273.15
    es = 6.112 * np.exp((17.67 * ta) / (ta + 243.5))
    e = 6.112 * np.exp((17.67 * td) / (td + 243.5))
    rh = 100.0 * e / es
    return xr.where(rh < 1.0, 1.0, xr.where(rh > 100.0, 100.0, rh))


def _wet_bulb_stull(ta_c, rh):
    return (
        ta_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(ta_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )


def _globe_hajizadeh(ssrd_wm2, ta_c, rh):
    return (
        0.01498 * ssrd_wm2
        + 1.184 * ta_c
        - 0.0789 * rh
        - 2.739
    )


def _deaccumulate_ssrd_pipeline(ssrd_accum, time_dim="time"):
    da = ssrd_accum
    hour = da[time_dim].dt.hour

    diff = da.diff(time_dim)
    diff = xr.concat([da.isel({time_dim: 0}), diff], dim=time_dim)
    flux_jm2 = xr.where(hour == 1, da, diff)

    if da.sizes[time_dim] > 1:
        first_hour = int(hour.isel({time_dim: 0}).values)
        if first_hour == 0:
            second = flux_jm2.isel({time_dim: 1})
            first = second.expand_dims(
                {time_dim: [da[time_dim].values[0]]}
            )
            flux_jm2 = xr.concat(
                [first, flux_jm2.isel({time_dim: slice(1, None)})],
                dim=time_dim,
            )

    return flux_jm2.clip(min=0.0) / 3600.0


def _ssrd_to_wm2(ds, mode):
    ssrd = ds["ssrd"]
    units = str(ssrd.attrs.get("units", "")).lower().replace(" ", "")

    if mode == "pipeline":
        return _deaccumulate_ssrd_pipeline(ssrd)
    if mode == "hourly_accum":
        return ssrd.clip(min=0.0) / 3600.0
    if mode == "already_wm2":
        return ssrd.clip(min=0.0)
    if mode == "auto":
        if "w" in units and "m-2" in units:
            return ssrd.clip(min=0.0)
        return _deaccumulate_ssrd_pipeline(ssrd)

    raise ValueError(mode)


def _compute_wbgt(ds, ssrd_mode):
    ta = ds["t2m"] - 273.15
    rh = _relative_humidity(ds["t2m"], ds["d2m"])
    tw = _wet_bulb_stull(ta, rh)
    ssrd_wm2 = _ssrd_to_wm2(ds, ssrd_mode)
    tg = _globe_hajizadeh(ssrd_wm2, ta, rh)
    return 0.7 * tw + 0.2 * tg + 0.1 * ta


def _julian_day(times):
    t_ns = np.asarray(times).astype("datetime64[ns]").astype("int64")
    return t_ns.astype(np.float64) / (86400.0 * 1e9) + 2440587.5


def solar_elevation_noaa(times, lat, lon):
    """Geometric NOAA solar elevation, output (time, lat, lon), degrees."""
    times = np.asarray(times).astype("datetime64[ns]")
    jd = _julian_day(times)
    T = (jd - 2451545.0) / 36525.0

    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    ecc = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)

    mrad = np.deg2rad(M)
    C = (
        np.sin(mrad) * (1.914602 - T * (0.004817 + 0.000014 * T))
        + np.sin(2 * mrad) * (0.019993 - 0.000101 * T)
        + np.sin(3 * mrad) * 0.000289
    )

    true_long = L0 + C
    omega = 125.04 - 1934.136 * T
    app_long = (
        true_long
        - 0.00569
        - 0.00478 * np.sin(np.deg2rad(omega))
    )

    mean_obliq = (
        23.0
        + (
            26.0
            + (
                21.448
                - T * (46.815 + T * (0.00059 - T * 0.001813))
            ) / 60.0
        ) / 60.0
    )
    obliq = mean_obliq + 0.00256 * np.cos(np.deg2rad(omega))

    decl = np.arcsin(
        np.sin(np.deg2rad(obliq))
        * np.sin(np.deg2rad(app_long))
    )

    y = np.tan(np.deg2rad(obliq) / 2.0) ** 2
    l0rad = np.deg2rad(L0)

    eqtime = 4.0 * np.rad2deg(
        y * np.sin(2 * l0rad)
        - 2 * ecc * np.sin(mrad)
        + 4 * ecc * y * np.sin(mrad) * np.cos(2 * l0rad)
        - 0.5 * y * y * np.sin(4 * l0rad)
        - 1.25 * ecc * ecc * np.sin(2 * mrad)
    )

    day_floor = times.astype("datetime64[D]")
    minute_utc = (
        (times - day_floor)
        .astype("timedelta64[s]")
        .astype(np.float64)
        / 60.0
    )

    lat_rad = np.deg2rad(np.asarray(lat, dtype=float))[None, :, None]
    lon3 = np.asarray(lon, dtype=float)[None, None, :]

    tst = (
        minute_utc[:, None, None]
        + eqtime[:, None, None]
        + 4.0 * lon3
    ) % 1440.0

    ha = tst / 4.0 - 180.0
    ha = np.where(ha < -180.0, ha + 360.0, ha)
    ha = np.deg2rad(ha)

    decl3 = decl[:, None, None]

    cosz = (
        np.sin(lat_rad) * np.sin(decl3)
        + np.cos(lat_rad) * np.cos(decl3) * np.cos(ha)
    )
    cosz = np.clip(cosz, -1.0, 1.0)

    return (
        90.0 - np.rad2deg(np.arccos(cosz))
    ).astype(np.float32)


def _monthly_counts(path, threshold, ssrd_mode, chunk_hours):
    ds0 = xr.open_dataset(path)
    try:
        ds = _normalise_dataset(ds0)[["t2m", "d2m", "ssrd"]]

        lat = ds["lat"].values.astype(float)
        lon = ds["lon"].values.astype(float)
        times = ds["time"].values

        nlat, nlon = len(lat), len(lon)
        count0 = np.zeros((nlat, nlon), dtype=np.int32)
        countm6 = np.zeros_like(count0)

        land = np.isfinite(ds["t2m"].isel(time=0).values)
        wbgt = _compute_wbgt(ds, ssrd_mode)

        for i0 in range(0, len(times), chunk_hours):
            i1 = min(len(times), i0 + chunk_hours)

            w = np.asarray(
                wbgt.isel(time=slice(i0, i1)).values,
                dtype=np.float32,
            )
            elev = solar_elevation_noaa(
                times[i0:i1], lat, lon
            )

            fav = np.isfinite(w) & (w < threshold)

            count0 += np.sum(
                fav & (elev >= 0.0),
                axis=0,
                dtype=np.int32,
            )
            countm6 += np.sum(
                fav & (elev >= -6.0),
                axis=0,
                dtype=np.int32,
            )

        return lat, lon, land, count0, countm6
    finally:
        ds0.close()


def compute_annual(
    year,
    months,
    raw_template,
    output,
    threshold,
    ssrd_mode,
    chunk_hours,
):
    sum0 = summ6 = None
    lat_ref = lon_ref = land_ref = None
    n_days = 0

    for month in months:
        path = Path(
            raw_template.format(year=year, month=month)
        )
        if not path.exists():
            raise FileNotFoundError(path)

        print(f"[S3 annual] {year}-{month:02d}")

        lat, lon, land, c0, cm6 = _monthly_counts(
            path,
            threshold=threshold,
            ssrd_mode=ssrd_mode,
            chunk_hours=chunk_hours,
        )

        if sum0 is None:
            lat_ref = lat
            lon_ref = lon
            land_ref = land
            sum0 = np.zeros_like(c0, dtype=np.int32)
            summ6 = np.zeros_like(cm6, dtype=np.int32)
        else:
            if (
                c0.shape != sum0.shape
                or not np.array_equal(lat, lat_ref)
                or not np.array_equal(lon, lon_ref)
            ):
                raise ValueError(
                    f"Grille différente pour {year}-{month:02d}"
                )

        sum0 += c0
        summ6 += cm6
        n_days += calendar.monthrange(year, month)[1]

    h0 = sum0.astype(np.float32) / float(n_days)
    hm6 = summ6.astype(np.float32) / float(n_days)

    h0[~land_ref] = np.nan
    hm6[~land_ref] = np.nan

    out = xr.Dataset(
        data_vars={
            "hday_solar0": (
                ("lat", "lon"),
                h0,
                {"units": "h day-1"},
            ),
            "hday_civil_m6": (
                ("lat", "lon"),
                hm6,
                {"units": "h day-1"},
            ),
            "delta_hday_0_minus_m6": (
                ("lat", "lon"),
                h0 - hm6,
                {"units": "h day-1"},
            ),
        },
        coords={"lat": lat_ref, "lon": lon_ref},
        attrs={
            "year": int(year),
            "months": ",".join(map(str, months)),
            "n_days": int(n_days),
            "wbgt_threshold_C": float(threshold),
            "solar_definitions_deg": "0,-6",
            "ssrd_mode": ssrd_mode,
        },
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(
        output,
        encoding={
            v: {"zlib": True, "complevel": 4, "dtype": "float32"}
            for v in out.data_vars
        },
    )
    print(f"[S3 annual] -> {output}")


def _trend_cube(cube, years):
    years = np.asarray(years, dtype=float)
    nlat, nlon = cube.shape[1:]

    slope = np.full((nlat, nlon), np.nan, dtype=np.float32)
    pval = np.full((nlat, nlon), np.nan, dtype=np.float32)
    nmin = max(10, int(0.8 * len(years)))

    for i in range(nlat):
        for j in range(nlon):
            v = cube[:, i, j]
            ok = np.isfinite(v)
            if ok.sum() < nmin:
                continue

            vv = v[ok]
            yy = years[ok]

            if np.allclose(vv, vv[0], equal_nan=True):
                slope[i, j] = 0.0
                pval[i, j] = 1.0
                continue

            slope[i, j] = float(theilslopes(vv, yy)[0]) * 10.0
            pval[i, j] = float(
                kendalltau(yy, vv, nan_policy="omit").pvalue
            )

    return slope, pval


def compute_trends(
    annual_dir,
    output,
    year_start,
    year_end,
    threshold,
    months,
):
    years = []
    cube0 = []
    cubem6 = []
    ref = None

    for year in range(year_start, year_end + 1):
        path = Path(annual_dir) / f"annual_solar_{year}.nc"
        if not path.exists():
            raise FileNotFoundError(path)

        ds = xr.open_dataset(path)
        try:
            a = ds["hday_solar0"].load()
            b = ds["hday_civil_m6"].load()

            if ref is None:
                ref = a
            elif (
                a.shape != ref.shape
                or not np.array_equal(a["lat"], ref["lat"])
                or not np.array_equal(a["lon"], ref["lon"])
            ):
                raise ValueError(f"Grille S3 différente pour {year}")

            years.append(year)
            cube0.append(a.values)
            cubem6.append(b.values)
        finally:
            ds.close()

    cube0 = np.stack(cube0, axis=0)
    cubem6 = np.stack(cubem6, axis=0)

    slope0, p0 = _trend_cube(cube0, years)
    slopem6, pm6 = _trend_cube(cubem6, years)
    slope_delta_direct, p_delta_direct = _trend_cube(
        cube0 - cubem6,
        years,
    )

    out = xr.Dataset(
        data_vars={
            "slope_hday_solar0": (
                ("lat", "lon"), slope0,
                {"units": "h day-1 decade-1"},
            ),
            "p_hday_solar0": (("lat", "lon"), p0),
            "slope_hday_civil_m6": (
                ("lat", "lon"), slopem6,
                {"units": "h day-1 decade-1"},
            ),
            "p_hday_civil_m6": (("lat", "lon"), pm6),
            "delta_slope_0_minus_m6": (
                ("lat", "lon"), slope0 - slopem6,
                {"units": "h day-1 decade-1"},
            ),
            "slope_delta_hday_direct": (
                ("lat", "lon"), slope_delta_direct,
                {"units": "h day-1 decade-1"},
            ),
            "p_delta_hday_direct": (
                ("lat", "lon"), p_delta_direct,
            ),
        },
        coords={
            "lat": ref["lat"].values,
            "lon": ref["lon"].values,
        },
        attrs={
            "years": f"{year_start}-{year_end}",
            "months": ",".join(map(str, months)),
            "wbgt_threshold_C": float(threshold),
            "main_light_definition_deg": -6.0,
            "sensitivity_light_definition_deg": 0.0,
            "slope_units": "h/day/decade",
        },
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(
        output,
        encoding={
            v: {"zlib": True, "complevel": 4}
            for v in out.data_vars
        },
    )
    print(f"[S3 trends] -> {output}")
    return output


def validate_against_main(s3_trends, main_trends):
    if not Path(main_trends).exists():
        print(
            f"[S3 validation] tendances principales absentes: {main_trends}"
        )
        return

    a = xr.open_dataset(s3_trends)
    b = xr.open_dataset(main_trends)

    try:
        x, y = xr.align(
            a["slope_hday_civil_m6"],
            b["slope_hfavday"],
            join="inner",
        )

        d = (x - y).values * 60.0
        ok = np.isfinite(d)

        if not np.any(ok):
            print("[S3 validation] aucune maille commune valide.")
            return

        mae = float(np.nanmean(np.abs(d[ok])))
        rmse = float(np.sqrt(np.nanmean(d[ok] ** 2)))
        p95 = float(np.nanpercentile(np.abs(d[ok]), 95))
        mx = float(np.nanmax(np.abs(d[ok])))

        print(
            "[S3 validation -6° vs main] "
            f"MAE={mae:.3f}, RMSE={rmse:.3f}, "
            f"P95={p95:.3f}, max={mx:.3f} min/jour/décennie"
        )

        if rmse > 0.25:
            warnings.warn(
                "RMSE > 0.25 min/jour/décennie entre la recomputation -6° "
                "et la branche principale. Vérifier la convention SSRD avant "
                "d'interpréter Figure S3.",
                RuntimeWarning,
            )
    finally:
        a.close()
        b.close()


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--raw-template",
        default=DEFAULT_RAW_TEMPLATE,
    )
    p.add_argument(
        "--outroot",
        default=str(DEFAULT_OUTROOT),
    )
    p.add_argument(
        "--main-trends",
        default=str(DEFAULT_MAIN_TRENDS),
    )
    p.add_argument(
        "--months",
        nargs="+",
        type=int,
        default=DEFAULT_MONTHS,
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )
    p.add_argument(
        "--year-start",
        type=int,
        default=DEFAULT_YEAR_START,
    )
    p.add_argument(
        "--year-end",
        type=int,
        default=DEFAULT_YEAR_END,
    )
    p.add_argument(
        "--chunk-hours",
        type=int,
        default=168,
    )
    p.add_argument(
        "--ssrd-mode",
        choices=[
            "pipeline",
            "hourly_accum",
            "already_wm2",
            "auto",
        ],
        default="pipeline",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--trends-only", action="store_true")

    a = p.parse_args()

    outroot = Path(a.outroot)
    annual_dir = outroot / "annual"
    annual_dir.mkdir(parents=True, exist_ok=True)

    if not a.trends_only:
        for year in range(a.year_start, a.year_end + 1):
            output = annual_dir / f"annual_solar_{year}.nc"

            if output.exists() and not a.force:
                print(f"[S3 annual] cache -> {output}")
                continue

            compute_annual(
                year=year,
                months=a.months,
                raw_template=a.raw_template,
                output=output,
                threshold=a.threshold,
                ssrd_mode=a.ssrd_mode,
                chunk_hours=a.chunk_hours,
            )

    trend_path = outroot / "trends_solar_sensitivity_MJJAS.nc"

    compute_trends(
        annual_dir=annual_dir,
        output=trend_path,
        year_start=a.year_start,
        year_end=a.year_end,
        threshold=a.threshold,
        months=a.months,
    )

    validate_against_main(trend_path, a.main_trends)

    print("")
    print("[S3] terminé")
    print(f"[S3] {trend_path}")
    print(
        "[S3] puis: python scripts/make_paper_figures_v10_with_s3.py --only s3"
    )


if __name__ == "__main__":
    main()
