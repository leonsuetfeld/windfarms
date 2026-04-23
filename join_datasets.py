import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.min_rows", 10)
pd.set_option("display.width", 0)


def _interp_linear(df, cols):
    if not cols:
        return pd.DataFrame(index=df.index)
    return df[cols].interpolate(method="time", limit_direction="both")

def _interp_timestamps(df, cols, tzmap=None):
    out = {}
    for c in cols:
        s = pd.to_datetime(df[c], errors="coerce")
        series_tz = getattr(s.dt, "tz", None)
        tz = (tzmap or {}).get(c, None) or series_tz  # prefer series tz if present
        nsec = pd.Series(s.astype("int64"), index=df.index)  # ns since epoch (UTC basis if tz-aware)
        nsec_i = nsec.interpolate(method="time", limit_direction="both").astype("int64")
        if tz is not None:
            out[c] = pd.to_datetime(nsec_i, utc=True).dt.tz_convert(tz)
        else:
            # stays naive; values interpreted as ns since epoch
            out[c] = pd.to_datetime(nsec_i)
    return pd.DataFrame(out, index=df.index)

def _interp_degrees(df, cols):
    out = {}
    for c in cols:
        rad = np.deg2rad(pd.to_numeric(df[c], errors="coerce"))
        x = np.cos(rad)
        y = np.sin(rad)
        xi = pd.Series(x, index=df.index).interpolate(method="time", limit_direction="both")
        yi = pd.Series(y, index=df.index).interpolate(method="time", limit_direction="both")
        ang = (np.degrees(np.arctan2(yi, xi)) + 360.0) % 360.0
        out[c] = ang
    return pd.DataFrame(out, index=df.index)

def interpolate_timegrid(
    df: pd.DataFrame,
    time_col: str,
    delta_time_out: int = 10,
    timestamp_cols: list[str] | None = None,
    degree_cols: list[str] | None = None,
    categorical_fill: str | None = "ffill",
) -> pd.DataFrame:

    timestamp_cols = list(timestamp_cols or [])
    degree_cols = list(degree_cols or [])

    t = pd.to_datetime(df[time_col], errors="coerce")
    if t.isna().all():
        raise ValueError(f"Could not parse any timestamps in '{time_col}'.")

    work = df.loc[~t.isna()].copy()
    t = t.loc[~t.isna()]

    # sort + dedup on time
    work = work.iloc[np.argsort(t.values)].copy()
    t = pd.to_datetime(work[time_col], errors="coerce")
    work = work.loc[~t.duplicated()].copy()
    t = t.loc[~t.duplicated()]

    work.index = t
    tz = getattr(work.index, "tz", None)

    freq = pd.Timedelta(minutes=delta_time_out)
    new_index = pd.date_range(start=work.index.min(), end=work.index.max(), freq=freq, tz=tz)
    work = work.reindex(new_index)

    all_cols = [c for c in work.columns if c != time_col]
    special = set(timestamp_cols) | set(degree_cols)
    linear_cols = [c for c in all_cols if c not in special and pd.api.types.is_numeric_dtype(work[c])]

    parts = []
    if degree_cols:
        parts.append(_interp_degrees(work, degree_cols))
    if timestamp_cols:
        parts.append(_interp_timestamps(work, timestamp_cols))
    if linear_cols:
        parts.append(_interp_linear(work, linear_cols))

    other_cols = [c for c in all_cols if c not in special and c not in linear_cols]
    if other_cols:
        other = work[other_cols]
        if categorical_fill in ("ffill", "bfill"):
            other = other.fillna(method=categorical_fill).copy()
            if other.isna().any().any():
                other = other.fillna(method="bfill" if categorical_fill == "ffill" else "ffill")
        parts.append(other)

    out = pd.concat(parts, axis=1) if parts else work.copy()

    # ensure every original col (except time_col) is present
    missing = [c for c in all_cols if c not in out.columns]
    if missing:
        out = pd.concat([out, work[missing]], axis=1)

    out = out.loc[new_index]
    out[time_col] = out.index
    ordered = [time_col] + [c for c in df.columns if c != time_col]
    out = out.reindex(columns=ordered)
    return out.reset_index(drop=True)


def wide_by_device_and_signal(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    device_type_col: str = "deviceType",
    device_id_col: str = "deviceId",
    signal_name_col: str = "signalName",
    value_col: str = "value",
    sort_columns: bool = True,
) -> pd.DataFrame:
    """
    Long -> wide:
      rows: timestamps
      columns: [deviceType_deviceId_signalName]
      values: value
    """
    required = {timestamp_col, device_type_col, device_id_col, signal_name_col, value_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # parse timestamp (keeps tz if present)
    t = pd.to_datetime(df[timestamp_col], errors="coerce")
    work = df.loc[~t.isna()].copy()
    work[timestamp_col] = t

    # build composite column labels
    work["_colkey"] = (
        work[device_type_col].astype(str)
        + "_"
        + work[device_id_col].astype(str)
        + "_"
        + work[signal_name_col].astype(str)
    )

    # pivot; use pivot_table to be robust to accidental duplicates
    wide = (
        work.pivot_table(
            index=timestamp_col,
            columns="_colkey",
            values=value_col,
            aggfunc="first",  # if duplicates exist, take first
            observed=False,
        )
        .sort_index()
    )

    # flatten the column index (becomes a simple Index)
    wide.columns.name = None

    # optional column ordering
    if sort_columns:
        wide = wide.reindex(sorted(wide.columns), axis=1)

    # timestamp as first column
    wide = wide.reset_index()

    return wide


def main(
        time_start_utc,
        time_end_utc,
        dataset_scada=None,
        weather_dataset_ifs=None,
        weather_dataset_owm=None,
        weather_dataset_owm_hf=None,
        weather_dataset_met=None,
        weather_dataset_met_hf=None,
        save_name=None,
        save_name_scada_standalone=None,
        scada_wd_correction=True,
        save_scada_standalone=True
        ):

    # === SCADA ========================================================================================================

    if dataset_scada is not None:

        # LOAD IN
        data_scada = pd.read_parquet(dataset_scada)

        # CLEAN UP
        data_scada['timestamp'] = pd.to_datetime(data_scada['timestamp'], utc=True)
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        data_scada = data_scada[(data_scada["timestamp"] >= cutoff_low) & (data_scada["timestamp"] < cutoff_high)]

        # REARRANGE
        data_scada = wide_by_device_and_signal(data_scada)

        # WD CORRECTION
        if scada_wd_correction:

            # Get wind direction columns
            wd_cols = [col for col in data_scada.columns if col.startswith('turbine_') and col.endswith('_Wind direction')]
            # Convert degrees to radians for each turbine
            wd_data_rad = np.deg2rad(data_scada[wd_cols].values)
            # Convert to sin/cos components
            sin_components = np.sin(wd_data_rad)
            cos_components = np.cos(wd_data_rad)
            # Calculate mean sin/cos across all turbines for each row
            mean_sin = np.nanmean(sin_components, axis=1, keepdims=True)
            mean_cos = np.nanmean(cos_components, axis=1, keepdims=True)
            # Convert mean back to angles (in radians)
            mean_wd_rad = np.arctan2(mean_sin, mean_cos)
            # Calculate residuals for each turbine (angular difference)
            # This handles wraparound properly for circular data
            residuals_rad = np.arctan2(np.sin(wd_data_rad - mean_wd_rad),
                                       np.cos(wd_data_rad - mean_wd_rad))
            # Average residuals over all rows for each turbine
            avg_residuals_rad = np.nanmean(residuals_rad, axis=0)
            # Convert back to degrees
            avg_residuals_deg = np.rad2deg(avg_residuals_rad)
            # Create dictionary with turbine_id as key and average error as value
            turbine_errors = {}
            for i, col in enumerate(wd_cols):
                turbine_id = col.split('_')[1]
                turbine_errors[turbine_id] = avg_residuals_deg[i]
                data_scada[col] = data_scada[col] - avg_residuals_deg[i]

        # PRINT AND CHECK TIMESTEPS
        print(data_scada.head)
        last_ts = pd.to_datetime(time_start_utc, utc=True)
        for index, row in data_scada.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(data_scada.shape[0])

        # SAVE STANDALONE SCADA FILE
        # Only used for 15 min SCADA file
        if save_scada_standalone:
            data_scada.to_parquet(save_name_scada_standalone, index=False)
            print(f"Standalone SCADA dataset saved as {save_name_scada_standalone}.")

    # === ECMWF IFS ====================================================================================================

    if weather_dataset_ifs is not None:

        # LOAD IN
        weather_ifs = pd.read_csv(weather_dataset_ifs)

        # CLEAN UP
        weather_ifs = weather_ifs.drop(columns=["location_id", "precipitation"])
        weather_ifs["time"] = pd.to_datetime(weather_ifs["time"], utc=True)

        # INTERPOLATE TO 10-MIN INTERVALS
        weather_ifs = interpolate_timegrid(
            weather_ifs,
            time_col="time",
            delta_time_out=10,
            timestamp_cols=[],  # or []
            degree_cols=["wind_direction_100m"]  # or []
        )

        # TIME CUTOFF
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        mask = (weather_ifs["time"] >= cutoff_low) & (weather_ifs["time"] < cutoff_high)
        weather_ifs = weather_ifs[mask]

        # RENAME
        weather_ifs = weather_ifs.rename(columns={"time": "timestamp",
                                                  "wind_speed_100m": "IFS_wind_speed_100m",
                                                  "wind_direction_100m": "IFS_wind_direction_100m",
                                                  "temperature_2m": "IFS_temperature_2m",
                                                  "snowfall": "IFS_snowfall",
                                                  "relative_humidity_2m": "IFS_relative_humidity_2m",
                                                  "rain": "IFS_rain",
                                                  "surface_pressure": "IFS_surface_pressure"})

        # PRINT & CHECK TIME STEPS
        print(weather_ifs.head)
        last_ts = pd.to_datetime(time_start_utc, utc=True)
        for index, row in weather_ifs.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(weather_ifs.shape[0])

    # === Open Weather Maps Reanalysis =================================================================================

    if weather_dataset_owm is not None:

        # LOAD IN
        weather_owm = pd.read_csv(weather_dataset_owm)

        # CLEAN UP
        weather_owm = weather_owm.drop(columns=["dt", "timezone", "city_name", "lat", "lon", "sea_level", "grnd_level",
                                                "rain_3h", "snow_3h"])
        weather_owm["dt_iso"] = (
            weather_owm["dt_iso"]
            .str.replace(" UTC", "", regex=False)  # remove literal " UTC"
            .pipe(pd.to_datetime, format="%Y-%m-%d %H:%M:%S %z")  # parse with tz offset
            .dt.tz_convert("UTC")  # normalize to UTC
        )

        # INTERPOLATE TO 10-MIN INTERVALS
        weather_owm = interpolate_timegrid(
            weather_owm,
            time_col="dt_iso",
            delta_time_out=10,
            timestamp_cols=[],  # or []
            degree_cols=["wind_deg"]  # or []
        )

        # TIME CUTOFF
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        mask = (weather_owm["dt_iso"] >= cutoff_low) & (weather_owm["dt_iso"] < cutoff_high)
        weather_owm = weather_owm[mask]

        # RENAME
        weather_owm = weather_owm.rename(columns={"dt_iso": "timestamp",
                                                  "temp": "OWM_temp",
                                                  "temp_min": "OWM_temp_min",
                                                  "temp_max": "OWM_temp_max",
                                                  "pressure": "OWM_pressure",
                                                  "humidity": "OWM_humidity",
                                                  "wind_speed": "OWM_wind_speed",
                                                  "wind_deg": "OWM_wind_deg",
                                                  "wind_gust": "OWM_wind_gust",
                                                  "rain_1h": "OWM_rain_1h",
                                                  "snow_1h": "OWM_snow_1h"})

        # PRINT & CHECK TIME STEPS
        print(weather_owm.head)
        last_ts = pd.to_datetime(time_start_utc, utc=True)
        for index, row in weather_owm.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(weather_owm.shape[0])

    # === Open Weather Maps Historic Forecasts =========================================================================

    if weather_dataset_owm_hf is not None:

        # LOAD IN
        weather_owm_hf = pd.read_csv(weather_dataset_owm_hf)

        # FILTER FORECASTS: FOR EACH TARGET TIME (SLICE) ONLY KEEP THE LAST FORECAST MADE BEFORE 10:50AM ON THE DAY BEFORE
        # ----- start ----------------------------------------------------------------------------------------------------

        # Convert ISO columns to datetime if they aren't already
        weather_owm_hf['forecast dt iso'] = (
            pd.to_datetime(weather_owm_hf['forecast dt iso'].str.replace(' UTC', ''), utc=True))
        weather_owm_hf['slice dt iso'] = pd.to_datetime(weather_owm_hf['slice dt iso'].str.replace(' UTC', ''), utc=True)

        # Remove slices that are more than one day after the last forecast day (but keep the 00:00 hour)
        last_forecast_day = weather_owm_hf['forecast dt iso'].max().normalize()
        weather_owm_hf = weather_owm_hf[weather_owm_hf['slice dt iso'] <= last_forecast_day + pd.Timedelta(days=1)]

        # Calculate the cutoff time: 10:50 AM on the day before the slice
        weather_owm_hf['cutoff'] = \
            (weather_owm_hf['slice dt iso'].dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=10, minutes=50))

        # Keep only forecasts made before the cutoff
        valid_forecasts = weather_owm_hf[weather_owm_hf['forecast dt iso'] < weather_owm_hf['cutoff']].copy()

        # For each slice dt iso, get the forecast with the latest forecast dt iso
        result = (valid_forecasts
                  .sort_values('forecast dt iso')
                  .groupby('slice dt iso')
                  .last()
                  .reset_index())

        # Clean up - drop the helper column
        result = result.drop(columns=['cutoff'])

        weather_owm_hf = result
        # ----- end ------------------------------------------------------------------------------------------------------

        # CLEAN UP
        weather_owm_hf = weather_owm_hf.drop(columns=["forecast dt unixtime", "forecast dt iso", "slice dt unixtime",
                                                      "lat", "lon", "dew_point", "clouds", "convective", "accumulated",
                                                      "hours", "probability"])

        # INTERPOLATE TO 10-MIN INTERVALS
        weather_owm_hf = interpolate_timegrid(
            weather_owm_hf,
            time_col="slice dt iso",
            delta_time_out=10,
            timestamp_cols=[],  # or []
            degree_cols=["wind_deg"]  # or []
        )

        # TIME CUTOFF
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        mask = (weather_owm_hf["slice dt iso"] >= cutoff_low) & (weather_owm_hf["slice dt iso"] < cutoff_high)
        weather_owm_hf = weather_owm_hf[mask]

        # RENAME
        weather_owm_hf = weather_owm_hf.rename(columns={"slice dt iso": "timestamp",
                                                        "temperature": "OWMHF_temperature",
                                                        "pressure": "OWMHF_pressure",
                                                        "ground_pressure": "OWMHF_ground_pressure",
                                                        "humidity": "OWMHF_humidity",
                                                        "wind_speed": "OWMHF_wind_speed",
                                                        "wind_deg": "OWMHF_wind_deg",
                                                        "rain": "OWMHF_rain",
                                                        "snow": "OWMHF_snow",
                                                        "ice": "OWMHF_ice",
                                                        "fr_rain": "OWMHF_fr_rain",
                                                        "snow_depth": "OWMHF_snow_depth",
                                                        "rate": "OWMHF_rate"})

        # PRINT & CHECK TIME STEPS
        print(weather_owm_hf.head)
        last_ts = pd.to_datetime(time_start_utc, utc=True)
        for index, row in weather_owm_hf.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(weather_owm_hf.shape[0])

    # === MET Norway ===================================================================================================

    if weather_dataset_met is not None:

        # LOAD IN
        weather_met = pd.read_csv(weather_dataset_met)

        # Rename and convert timestamp
        weather_met = weather_met.rename(columns={'TIME': 'timestamp'})
        weather_met['timestamp'] = pd.to_datetime(weather_met['timestamp']).dt.tz_localize('UTC')

        # INTERPOLATE TO 10-MIN INTERVALS
        weather_met = interpolate_timegrid(
            weather_met,
            time_col="timestamp",
            delta_time_out=10,
            timestamp_cols=[],  # or []
            degree_cols=["wind_direction_10m"]  # or []
        )

        # TIME CUTOFF
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        mask = (weather_met["timestamp"] >= cutoff_low) & (weather_met["timestamp"] < cutoff_high)
        weather_met = weather_met[mask]

        # RENAME
        weather_met = weather_met.rename(columns={"wind_speed_10m": "MET_wind_speed_10m",
                                                  "wind_direction_10m": "MET_wind_direction_10m",
                                                  "air_temperature_2m": "MET_air_temperature_2m",
                                                  "relative_humidity_2m": "MET_relative_humidity_2m",
                                                  "precipitation_amount": "MET_precipitation_amount"
                                                  })

        # PRINT & CHECK TIME STEPS
        print(weather_met.head)
        last_ts = pd.to_datetime('2020-01-01T00:00:00', utc=True)
        for index, row in weather_met.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(weather_met.shape[0])

    # === MET Norway HISTORIC FORECASTS ================================================================================

    if weather_dataset_met_hf is not None:

        # LOAD IN
        weather_met_hf = pd.read_csv(weather_dataset_met_hf)

        print(*list(weather_met_hf.columns), sep="\n")

        # Rename and convert timestamp
        weather_met_hf = weather_met_hf.rename(columns={'TIME': 'timestamp'})
        weather_met_hf['timestamp'] = pd.to_datetime(weather_met_hf['timestamp']).dt.tz_localize('UTC')

        # INTERPOLATE TO 10-MIN INTERVALS
        weather_met_hf = interpolate_timegrid(
            weather_met_hf,
            time_col="timestamp",
            delta_time_out=10,
            timestamp_cols=[],  # or []
            degree_cols=["WD80", "WD120", "WD_HUB", "WD10"]  # or []
        )

        # TIME CUTOFF
        cutoff_low = pd.Timestamp(time_start_utc, tz="UTC")
        cutoff_high = pd.Timestamp(time_end_utc, tz="UTC")
        mask = (weather_met_hf["timestamp"] >= cutoff_low) & (weather_met_hf["timestamp"] < cutoff_high)
        weather_met_hf = weather_met_hf[mask]

        # RENAME
        weather_met_hf = weather_met_hf.rename(columns={"WS10": "METHF_WS10",
                                                        "WS80": "METHF_WS80",
                                                        "WS120": "METHF_WS120",
                                                        "WS_HUB": "METHF_WS_HUB",
                                                        "WD10": "METHF_WD10",
                                                        "WD80": "METHF_WD80",
                                                        "WD120": "METHF_WD120",
                                                        "WD_HUB": "METHF_WD_HUB",
                                                        "TEMP80": "METHF_TEMP80",
                                                        "TEMP120": "METHF_TEMP120",
                                                        "TEMP_HUB": "METHF_TEMP_HUB",
                                                        "RH80": "METHF_RH80",
                                                        "RH120": "METHF_RH120",
                                                        "RH_HUB": "METHF_RH_HUB",
                                                        "TKE_HUB": "METHF_TKE_HUB",
                                                        "TI_HUB": "METHF_TI_HUB",
                                                        "ABL_H": "METHF_ABL_H",
                                                        "RAINFALL": "METHF_RAINFALL",
                                                        "SNOWFALL": "METHF_SNOWFALL",
                                                        "WSG10": "METHF_WSG10",
                                                        "AGE": "METHF_AGE",
                                                        "SWDN": "METHF_SWDN"
                                                  })

        # PRINT & CHECK TIME STEPS
        print(weather_met_hf.head)
        last_ts = pd.to_datetime(time_start_utc, utc=True)
        for index, row in weather_met_hf.iterrows():
            ts = pd.to_datetime(row["timestamp"])
            diff = ts - last_ts
            minutes = diff.total_seconds() / 60
            if minutes != 10.0:
                print(minutes, last_ts, ts)
            last_ts = ts
        print(weather_met_hf.shape[0])

        print('='*80)
        print(*list(data_scada.columns), sep='\n')
        print('+'*80)
        print(*list(weather_ifs.columns), sep='\n')
        print('&'*80)
        print(*list(weather_owm.columns), sep='\n')
        print('X'*80)
        print(*list(weather_owm_hf.columns), sep='\n')
        print('%'*80)
        print(*list(weather_met.columns), sep='\n')
        print('/'*80)
        print(*list(weather_met_hf.columns), sep='\n')
        print('*'*80)

    # === MERGE ========================================================================================================

    merged = (
        data_scada
        .merge(weather_ifs, on="timestamp", how="inner")  # or "left" if you want to keep all SCADA rows
        .merge(weather_owm, on="timestamp", how="inner")
        .merge(weather_owm_hf, on="timestamp", how="inner")
        .merge(weather_met, on="timestamp", how="inner")
        .merge(weather_met_hf, on="timestamp", how="inner")
    )

    print(merged.head)
    print(*list(merged.columns), sep="\n")

    # === SAVE =========================================================================================================

    merged.to_parquet(save_name, index=False)
    print(f"combined dataset saved as {save_name}.")


if __name__ == '__main__':

    """
    This file joins various individual datasets (SCADA, IFS, OWM, MET) into one single dataset, including clean-up and
    format adaptations. This dataset will later be used to train the machine learning models.
    
    The individual datasets are largely downloaded manually from the respective websites and are all expected in CSV
    format, except for SCADA which is expected in parquet format.
    
    time_start_utc and time_end_utc mark the start- and end-dates for the final dataset. The time spans in the
    individual datasets need to contain this final time interval (i.e., they can contain more data but not less).
    
    The time resolution should be 10 minute intervals for SCADA. Weather data are typically on an hourly schedule
    and are interpolated to 10 minute intervals automatically.
    
    This file may need adaptation to changed formats (columns, column names, etc.) in the csv and parquet files.
    """

    # RAW DATASETS TO JOIN
    dataset_scada = 'data/scada_dataset_2020-2025_UTC.parquet'
    weather_dataset_ifs = 'data/ecmwf_ifs_archive_2020-2025_UTC.csv'
    weather_dataset_owm = 'data/owm_archive_2020-2025_UTC.csv'
    weather_dataset_owm_hf = 'data/owm_historicforecasts_2020-2025_UTC.csv'
    weather_dataset_met = 'data/met_re-analysis_windfarm_2020-01-01_to_2025-12-31.csv'
    weather_dataset_met_hf = 'data/met_past_forecast_windfarm_2020-01-01_to_2025-12-31.csv'

    # SAVE NAMES
    save_name = 'data/windfarm_scada_ifs_owm_owmhf_met_methf_2025.parquet'
    save_name_scada_standalone = 'data/windfarm_scada_2025.parquet'  # needed only for 00_meters_losses.py

    # SETTINGS
    time_start_utc = "2020-01-01 00:00:00"
    time_end_utc = "2025-12-31 00:00:00"
    scada_wd_correction = True
    save_scada_standalone = True

    # === START MAIN ===================================================================================================

    main(
        time_start_utc,
        time_end_utc,
        dataset_scada,
        weather_dataset_ifs,
        weather_dataset_owm,
        weather_dataset_owm_hf,
        weather_dataset_met,
        weather_dataset_met_hf,
        save_name,
        save_name_scada_standalone,
        scada_wd_correction,
        save_scada_standalone
    )
