import os
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo


def _save_csv_if_requested(df: pd.DataFrame, save_path: str | None):
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Saved: {save_path}")


def get_openweather_forcast(lat, lon, api_key, timezone, save_path: str | None, filename_prefix: str, hours=49):

    tz = ZoneInfo(timezone)

    # features to keep (from One Call hourly block)
    FEATURES = ["wind_speed", "wind_deg", "wind_gust", "temp", "temp_min", "temp_max", "pressure", "humidity",
                "rain_1h", "snow_1h"]

    url = "https://api.openweathermap.org/data/3.0/onecall"
    params = {
        "lat": f"{lat:.5f}",
        "lon": f"{lon:.5f}",
        "appid": api_key,
        "units": "metric"
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    j = r.json()

    now = int(time.time())
    forty8h = now + hours * 3600
    hourly_xh = [h for h in j.get("hourly", []) if h.get("dt", 0) <= forty8h]

    # build dataframe: time (UTC) + requested features
    rows = []
    for h in hourly_xh:
        row = {"time": pd.to_datetime(h.get("dt", np.nan), unit="s", utc=True)}
        for f in FEATURES:
            row[f] = h.get(f, np.nan)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)

    if save_path is None:
        save_path = f"{filename_prefix}_{datetime.now(tz).strftime('%Y%m%d_%H%M')}_next{hours}h.csv"
    _save_csv_if_requested(df, save_path)
    return df


if __name__ == '__main__':

    tz = "UTC"
    LAT, LON = 50.00, 10.00
    data = get_openweather_forcast(lat=LAT,
                                   lon=LON,
                                   timezone=tz,
                                   api_key="1234abcd1234abcd",
                                   hours=49,
                                   save_path=None,
                                   filename_prefix="data/openweather_forecast")
    print(data.head)
    print(data.columns)