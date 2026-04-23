import os
from datetime import datetime
from zoneinfo import ZoneInfo

import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry


# The shared 8 variables
ECMWF_8 = [
    "wind_speed_100m", "wind_direction_100m", "precipitation",
    "temperature_2m", "snowfall", "relative_humidity_2m",
    "rain", "surface_pressure"
]


def _client(cache_name: str = ".cache_openmeteo", expire_after: int = 1800):
    cache_session = requests_cache.CachedSession(cache_name, expire_after=expire_after)
    session = retry(cache_session, retries=5, backoff_factor=60)
    return openmeteo_requests.Client(session=session)


def _save_csv_if_requested(df: pd.DataFrame, save_path: str | None):
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Saved: {save_path}")


def get_ecmwf_ifs_archive(
    latitude: float,
    longitude: float,
    start_date: str,   # "YYYY-MM-DD" inclusive
    end_date: str,     # "YYYY-MM-DD" exclusive
    timezone: str = "UTC",
    cell_selection: str = "land",
    save_path: str | None = None
) -> pd.DataFrame:
    """
    Hourly ECMWF-IFS archive for a date window (end exclusive).
    Columns: location_id, time, ECMWF_8 (same names for archive & forecast).
    """
    client = _client(".cache_openmeteo_archive")
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": timezone,
        "cell_selection": cell_selection,
        "hourly": ECMWF_8,
        "models": "ecmwf_ifs",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    response = client.weather_api(url, params=params)[0]
    hourly = response.Hourly()

    # Build local-time index; end exclusive
    t_index = pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True).tz_convert(timezone),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True).tz_convert(timezone),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    )

    data = {"time": t_index}
    for i, var in enumerate(ECMWF_8):
        data[var] = hourly.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data).sort_values("time").reset_index(drop=True)
    df.insert(0, "location_id", f"{latitude:.5f},{longitude:.5f}")

    # Defensive slice to requested window
    start_ts = pd.Timestamp(start_date, tz=ZoneInfo(timezone))
    end_ts = pd.Timestamp(end_date, tz=ZoneInfo(timezone))
    df = df[(df["time"] >= start_ts) & (df["time"] < end_ts)].reset_index(drop=True)

    _save_csv_if_requested(df, save_path)
    return df


def get_ecmwf_ifs_forecast(latitude, longitude, timezone="UTC", cell_selection="land", hours=49, save_path=None,
                           filename_prefix="ecmwf_ifs_forecast"):
    tz = ZoneInfo(timezone)

    # Ask ECMWF endpoint for at least x hours from now
    params = {
        "latitude": latitude, "longitude": longitude, "timezone": timezone,
        "cell_selection": cell_selection, "hourly": ECMWF_8,
        "wind_speed_unit": "kmh", "precipitation_unit": "mm",
        "forecast_hours": hours
    }

    cache = requests_cache.CachedSession(".cache_openmeteo_ecmwf", expire_after=1800)
    client = openmeteo_requests.Client(session=retry(cache, retries=5, backoff_factor=60))

    resp = client.weather_api("https://api.open-meteo.com/v1/ecmwf", params=params)[0]
    h = resp.Hourly()

    t = pd.date_range(
        start=pd.to_datetime(h.Time(), unit="s", utc=True).tz_convert(timezone),
        end=pd.to_datetime(h.TimeEnd(), unit="s", utc=True).tz_convert(timezone),
        freq=pd.Timedelta(seconds=h.Interval()),
        inclusive="left"
    )

    data = {"time": t}
    for i, var in enumerate(ECMWF_8):
        data[var] = h.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data)

    df.insert(0, "location_id", f"{latitude:.5f},{longitude:.5f}")

    if save_path is None:
        save_path = f"{filename_prefix}_{datetime.now(tz).strftime('%Y%m%d_%H%M')}_next{hours}h.csv"
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":

    # Example: archive window (end exclusive)
    lat = 50.00
    lon = 10.00
    tz = "UTC"

    get_historical_data = False
    if get_historical_data:

        # 1) Archive example
        df_hist = get_ecmwf_ifs_archive(
            latitude=lat,
            longitude=lon,
            start_date="2020-01-01",
            end_date="2025-12-31",
            timezone=tz,
            save_path="data/ecmwf_ifs_archive_2020-2025_UTC.csv"
        )
        print(df_hist.head)
        print(df_hist.columns)

    get_forecast_data = True
    if get_forecast_data:

        # 2) Forecast example
        df_fcst = get_ecmwf_ifs_forecast(
            latitude=lat,
            longitude=lon,
            timezone=tz,
            hours=49,
            save_path=None,
            filename_prefix=None,  # "data/ecmwf_ifs_forecast"
        )
        print(df_fcst.head)
        print(df_fcst.columns)