import numpy as np
import pandas as pd
import xarray as xr
import netCDF4
import pyproj
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

pd.set_option("display.max_columns", None)
pd.set_option("display.min_rows", 10)
pd.set_option("display.width", 0)


def interpolate_ml_to_height(ncfile, varname, Iy, Ix, target_height, times, t_start, t_end):
    g = 9.81
    R = 287.058

    ap = ncfile.variables["ap"][:]
    b = ncfile.variables["b"][:]
    ps = ncfile.variables["surface_air_pressure"][t_start:t_end, 0, Iy, Ix]
    tair = ncfile.variables["air_temperature_ml"][t_start:t_end, :, Iy, Ix]
    qair = ncfile.variables["specific_humidity_ml"][t_start:t_end, :, Iy, Ix]
    var_ml = ncfile.variables[varname][t_start:t_end, :, Iy, Ix]

    nl = len(ap)
    nt = len(times)

    t_virt = tair * (1 + 0.61 * qair)

    ap_half = [0.0]
    b_half = [1.0]
    for (ak, bk) in zip(ap[::-1], b[::-1]):
        ap_half.append(2 * ak - ap_half[-1])
        b_half.append(2 * bk - b_half[-1])
    ap_half = np.array(ap_half)[::-1]
    b_half = np.array(b_half)[::-1]

    result = np.zeros(nt)

    for t in range(nt):
        p_half = ap_half + b_half * ps[t]

        z_half = np.zeros(nl + 1)
        z_half[-1] = 0.0
        for k in range(nl - 1, 0, -1):
            z_half[k] = z_half[k + 1] + (R * t_virt[t, k] / g) * np.log(p_half[k + 1] / p_half[k])

        z_full = np.zeros(nl)
        for k in range(nl - 1, 0, -1):
            z_full[k] = 0.5 * (z_half[k + 1] + z_half[k])
        z_full[0] = z_half[1] + (R * t_virt[t, 0] / g) * np.log(2)

        idx_above = np.searchsorted(-z_full, -target_height) - 1
        idx_below = idx_above + 1

        idx_above = max(0, min(idx_above, nl - 2))
        idx_below = idx_above + 1

        z_above, z_below = z_full[idx_above], z_full[idx_below]
        weight = (target_height - z_below) / (z_above - z_below)
        result[t] = var_ml[t, idx_below] + weight * (var_ml[t, idx_above] - var_ml[t, idx_below])

    return result


def interpolate_angles(a1, a2, weight):
    """Interpolate between angles a1 and a2. weight=0 gives a1, weight=1 gives a2."""
    a1_rad = np.radians(a1)
    a2_rad = np.radians(a2)
    x = (1 - weight) * np.cos(a1_rad) + weight * np.cos(a2_rad)
    y = (1 - weight) * np.sin(a1_rad) + weight * np.sin(a2_rad)
    return np.degrees(np.arctan2(y, x)) % 360


def distance(origin, destination):
    """
    Calculate the Haversine distance in km.
    origin/destination: (lat, lon) tuples
    """
    lat1, lon1 = origin
    lat2, lon2 = destination
    radius = 6371  # km

    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) * np.sin(dlat / 2) +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
         np.sin(dlon / 2) * np.sin(dlon / 2))
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return radius * c


def get_grid_rotation(ncfile, Ix, Iy):
    """
    Calculate local grid rotation (alpha) at a single point.
    """
    lat = ncfile.variables["latitude"][:]
    lon = ncfile.variables["longitude"][:]

    # Use neighboring points to compute rotation
    j, i = Iy, Ix
    j1, j2 = (j - 1, j) if j == lat.shape[0] - 1 else (j, j + 1)
    i1, i2 = (i - 1, i) if i == lat.shape[1] - 1 else (i, i + 1)

    dlatykm = distance((lat[j1, i1], lon[j1, i1]), (lat[j2, i1], lon[j1, i1]))
    dlonykm = distance((lat[j1, i1], lon[j1, i1]), (lat[j1, i1], lon[j2, i1]))

    alpha = np.arctan2(dlatykm, dlonykm) * 180 / np.pi - 90
    return alpha


def get_xy_indices(LAT, LON, ncfile):
    crs = pyproj.CRS.from_cf(
        {
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": [63.3, 63.3],
            "longitude_of_central_meridian": 15.0,
            "latitude_of_projection_origin": 63.3,
            "earth_radius": 6371000.0,
        }
    )
    # Transformer to project from EPSG:4326 (WGS:84) to our lambert_conformal_conic
    proj = pyproj.Proj.from_crs(4326, crs, always_xy=True)
    # Compute projected coordinates of lat/lon point
    X, Y = proj.transform(LON, LAT)

    # Find nearest neighbour
    x = ncfile.variables["x"][:]
    y = ncfile.variables["y"][:]
    Ix = np.argmin(np.abs(x - X))
    Iy = np.argmin(np.abs(y - Y))

    return Ix, Iy


def get_latest_archive(max_days_back=3):
    now = datetime.now(timezone.utc)
    current_hour = (now.hour // 6) * 6
    check_time = now.replace(hour=current_hour, minute=0, second=0, microsecond=0)

    max_attempts = max_days_back * 4

    for _ in range(max_attempts):
        year = check_time.strftime('%Y')
        month = check_time.strftime('%m')
        day = check_time.strftime('%d')
        hour = check_time.strftime('%H')

        url = f"https://thredds.met.no/thredds/dodsC/meps25epsarchive/{year}/{month}/{day}/meps_det_2_5km_{year}{month}{day}T{hour}Z.nc"

        try:
            ncfile = netCDF4.Dataset(url, "r")
            ds = xr.open_dataset(url)
            return ncfile, ds, url
        except OSError:
            check_time -= timedelta(hours=6)

    return None, None, None


def get_forecast_meps_data(LAT, LON, TIMEZONE, HOURS, FEATURES, save_path: str | None = None):
    """
    Fetch the latest MEPS forecast from MET Norway THREDDS for a single point.
    """

    FEATURES = list(FEATURES)

    # GET LATEST ARCHIVE (only archive contains all needed variables)
    ncfile, xr_ds, URL = get_latest_archive(max_days_back=3)

    # FIND CORRECT XY INDICES
    Ix, Iy = get_xy_indices(LAT, LON, ncfile)

    # FIND CORRECT TIME SLICE
    now_utc = datetime.now(timezone.utc)
    times_raw = ncfile.variables["time"][:]
    times = [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in times_raw]

    # Filter: only future timestamps, limited to HOURS
    future_indices = [i for i, t in enumerate(times) if t >= now_utc][:HOURS]
    if not future_indices:
        raise ValueError("No future timestamps available in forecast")

    t_start, t_end = future_indices[0], future_indices[-1] + 1
    times_filtered = times[t_start:t_end]
    times_local = [dt.astimezone(ZoneInfo(TIMEZONE)) for dt in times_filtered]
    times_dt = [dt.strftime('%Y-%m-%d %H:%M:%S%z') for dt in times_local]

    # START DF
    df = pd.DataFrame({
        "time": times_dt
    })

    # GET WIND COMPONENTS
    WIND_FEATURES = [
        "WS10",
        "WS80",
        "WS120",
        "WS_HUB",
        "WD10",
        "WD80",
        "WD120",
        "WD_HUB",
    ]
    if any(item in WIND_FEATURES for item in FEATURES):
        W10x = ncfile.variables["x_wind_10m"][t_start:t_end, 0, Iy, Ix]
        W10y = ncfile.variables["y_wind_10m"][t_start:t_end, 0, Iy, Ix]
        Wx = ncfile.variables["x_wind_z"][t_start:t_end, :, Iy, Ix]
        Wy = ncfile.variables["y_wind_z"][t_start:t_end, :, Iy, Ix]
        W80x = Wx[:, 0]
        W120x = Wx[:, 1]
        W80y = Wy[:, 0]
        W120y = Wy[:, 1]

        # GET WIND SPEEDS
        if "WS10" in FEATURES:
            WS10 = np.sqrt(W10x ** 2 + W10y ** 2)
            df["WS10"] = WS10
        if "WS80" in FEATURES:
            WS80 = np.sqrt(W80x ** 2 + W80y ** 2)
            df["WS80"] = WS80
        if "WS120" in FEATURES:
            WS120 = np.sqrt(W120x ** 2 + W120y ** 2)
            df["WS120"] = WS120
        if "WS_HUB" in FEATURES:
            WS_HUB = WS120 * 0.925 + WS80 * 0.075
            df["WS_HUB"] = WS_HUB

        # GET WIND DIRECTIONS
        alpha = get_grid_rotation(ncfile, Ix, Iy)
        if "WD10" in FEATURES:
            WD10 = (180 + alpha + 90 - np.arctan2(W10y, W10x) * 180 / np.pi) % 360
            df["WD10"] = WD10
        if "WD80" in FEATURES:
            WD80 = (180 + alpha + 90 - np.arctan2(W80y, W80x) * 180 / np.pi) % 360
            df["WD80"] = WD80
        if "WD120" in FEATURES:
            WD120 = (180 + alpha + 90 - np.arctan2(W120y, W120x) * 180 / np.pi) % 360
            df["WD120"] = WD120
        if "WD_HUB" in FEATURES:
            WD_HUB = interpolate_angles(WD80, WD120, 0.925)
            df["WD_HUB"] = WD_HUB

    # GET TEMPERATURES
    if any(item in ["TEMP80", "TEMP120", "TEMP_HUB"] for item in FEATURES):
        TEMP80 = ncfile.variables["air_temperature_z"][t_start:t_end, 0, Iy, Ix]
        TEMP120 = ncfile.variables["air_temperature_z"][t_start:t_end, 1, Iy, Ix]
        TEMP_HUB = TEMP120 * 0.925 + TEMP80 * 0.075
        if "TEMP80" in FEATURES:
            df["TEMP80"] = TEMP80
        if "TEMP120" in FEATURES:
            df["TEMP120"] = TEMP120
        if "TEMP_HUB" in FEATURES:
            df["TEMP_HUB"] = TEMP_HUB

    # GET RELATIVE HUMIDITIES
    if any(item in ["RH80", "RH120", "RH_HUB"] for item in FEATURES):
        RH80 = ncfile.variables["relative_humidity_z"][t_start:t_end, 0, Iy, Ix]
        RH120 = ncfile.variables["relative_humidity_z"][t_start:t_end, 1, Iy, Ix]
        RH_HUB = RH120 * 0.925 + RH80 * 0.075
        if "RH80" in FEATURES:
            df["RH80"] = RH80
        if "RH120" in FEATURES:
            df["RH120"] = RH120
        if "RH_HUB" in FEATURES:
            df["RH_HUB"] = RH_HUB

    # GET WIND GUSTS
    if "WSG10" in FEATURES:
        WSG10 = ncfile.variables["wind_speed_of_gust"][t_start:t_end, 0, Iy, Ix]
        df["WSG10"] = WSG10

    # GET ATMOSPHERIC BOUNDARY LAYER HEIGHT
    if "ABL_H" in FEATURES:
        ABL_H = ncfile.variables["atmosphere_boundary_layer_thickness"][t_start:t_end, 0, Iy, Ix]
        df["ABL_H"] = ABL_H

    # GET RAINFALL
    if "RAINFALL" in FEATURES:
        RAINFALL = ncfile.variables["rainfall_amount"][t_start:t_end, 0, Iy, Ix]
        df["RAINFALL"] = RAINFALL

    # GET SNOWFALL
    if "SNOWFALL" in FEATURES:
        SNOWFALL = ncfile.variables["snowfall_amount"][t_start:t_end, 0, Iy, Ix]
        df["SNOWFALL"] = SNOWFALL

    # GET SURFACE DOWNWELLING SHORTWAVE
    if "SWDN" in FEATURES:
        SWDN = ncfile.variables["surface_downwelling_shortwave_flux_in_air"][t_start:t_end, 0, Iy, Ix]
        df["SWDN"] = SWDN

    # GET TURBULENCE
    if any(item in ["TKE_HUB", "TI_HUB"] for item in FEATURES):
        TKE_HUB = interpolate_ml_to_height(ncfile, "turbulent_kinetic_energy_ml", Iy, Ix, 117.0,
                                           times_filtered, t_start, t_end)
        TI_HUB = np.sqrt(2 * TKE_HUB) / WS_HUB
        if "TKE_HUB" in FEATURES:
            df["TKE_HUB"] = TKE_HUB
        if "TI_HUB" in FEATURES:
            df["TI_HUB"] = TI_HUB

    missing_features = [item for item in FEATURES if item not in df.columns]
    if len(missing_features) > 0:
        print(f"WARNING: NOT ALL REQUESTED FEATURES WERE OBTAINED IN MET WEATHER FORECAST")

    if save_path is not None:
        df.to_csv(save_path, index=False)
        print(f"MET forecast saved to {save_path}")

    return df

if __name__ == "__main__":

    LAT, LON = 50.00, 10.00
    FEATURES = [
        "WS10",
        "WS80",
        "WS120",
        "WD10",
        "WD80",
        "WD120",
        "TEMP80",
        "TEMP120",
        "RH80",
        "RH120",
        "ABL_H",        # atmospheric boundary layer
        "RAINFALL",
        "SNOWFALL",
        "WSG10",        # wind gust speed at 10m
        "SWDN"          # surface downwelling short-wave flux
    ]
    df = get_forecast_meps_data(
        LAT=LAT,
        LON=LON,
        TIMEZONE="UTC",
        HOURS=49,
        FEATURES=FEATURES,
        save_path="FORECASTS_WEATHER/meps_forecast_latest.csv"
    )

    print("\nFirst few rows:")
    print(df.head(10))
    print("\nColumns:", df.columns.tolist())