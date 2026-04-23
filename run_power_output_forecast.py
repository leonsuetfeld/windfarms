from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import json
import glob
import os

import get_ecmwf_ifs_data as ifs
import get_openweather_data as owm
import get_met_meps_data as met
from auxiliary import preprocess_data
from mlp import MLPModel
import paramiko


pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", 8)
pd.set_option("display.width", 300)

def get_latest_forecast_file(directory, stamp_today, provider_pattern):
    """Find the newest forecast file from today for a given provider."""
    pattern = os.path.join(directory, f"{stamp_today}*_{provider_pattern}.csv")
    matching_files = glob.glob(pattern)
    if not matching_files:
        raise FileNotFoundError(f"No forecast files found matching {pattern}")
    return max(matching_files)


def get_forecast_time_from_path(filepath, tz):
    filename = filepath.split("/")[-1]  # get just the filename
    timestamp_str = filename.split("_")[0]  # extract "202501291407" part
    dt_naive = datetime.strptime(timestamp_str, "%Y%m%d%H%M")
    return dt_naive.replace(tzinfo=ZoneInfo(tz))


def upload_file_sftp(ftp_connection: dict, local_file: str, remote_path: str):
    """
    Uploads a file via SFTP.

    ftp_connection should contain:
        {
            "host": "example.com",
            "port": 22,
            "user": "username",
            "password": "password"
        }
    local_file: path to local file
    remote_path: full path on the server where file should be uploaded
    """
    transport = paramiko.Transport((ftp_connection["host"], ftp_connection["port"]))
    transport.connect(username=ftp_connection["user"], password=ftp_connection["password"])

    sftp = paramiko.SFTPClient.from_transport(transport)

    success = False
    try:
        sftp.put(local_file, remote_path)
        success = True
    finally:
        sftp.close()
        transport.close()

    return success


def main(download_weather_forecast_now,
         create_inference_file,
         save_inference_file,
         load_inference_file,
         create_power_output_forecast,
         format_power_output_forecast,
         save_power_output_forecast,
         upload_power_output_forecast,
         ftp_connection,
         lat,
         lon,
         tz_inference_file,
         tz_forecast,
         wind_model_name,
         power_model_name,
         prediction_clip_power,
         turbineIds,
         curtailment_mode_list,
         operating_mode_list,
         dtnow,
         stamp_tomorrow,
         stamp_dayafter_tomorrow,
         daily_forecasts_dir,
         ifs_savepath,
         owm_savepath,
         met_savepath,
         inference_file_dir,
         scaling_factors_dir,
         forecast_filedir,
         forecast_filename):

    if download_weather_forecast_now:

        # --------------------------------------------------------------------------------------------------------------
        # --- DOWNLOAD WEATHER FORECASTS -------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # ECMWF IFS
        ifs_fcst = ifs.get_ecmwf_ifs_forecast(
            latitude=lat,
            longitude=lon,
            timezone=tz_inference_file,
            hours=49,
            save_path=ifs_savepath,
            filename_prefix=None
        )

        print(f"\nECMWF IFS WEATHER FORECAST DOWNLOADED:")
        print(ifs_fcst.head(5))
        print(ifs_fcst.columns)

        # OPEN WEATHER MAPS
        owm_fcst = owm.get_openweather_forcast(
            lat=lat,
            lon=lon,
            timezone=tz_inference_file,
            api_key="1234abcd1234abcd",
            hours=49,
            save_path=owm_savepath,
            filename_prefix=None
        )

        print(f"\nOPEN WEATHER FORECAST DOWNLOADED:")
        print(owm_fcst.head)
        print(owm_fcst.columns)

        # MET
        MET_FEATURES = [
            "WS10",
            "WS80",
            "WS120",
            "WD10",
            "WD80",
            "WD120",
            "TEMP80",
            "TEMP120",
            "RH80",
            "RH120",  # relative humidity
            "ABL_H",  # atmospheric boundary layer
            "RAINFALL",
            "SNOWFALL",
            "WSG10",  # wind gust speed at 10m
            "SWDN"  # surface downwelling short-wave flux
        ]
        met_fcst = met.get_forecast_meps_data(
            LAT=lat,
            LON=lon,
            TIMEZONE=tz_inference_file,
            HOURS=49,
            FEATURES=MET_FEATURES,
            save_path=met_savepath
        )

        print(f"\nMET MEPS FORECAST DOWNLOADED:")
        print(met_fcst.head)
        print(met_fcst.columns)
        print(MET_FEATURES)

        forecast_time = dtnow

    else:

        try:
            ifs_savepath = get_latest_forecast_file(daily_forecasts_dir, stamp_today, "ecmwf_ifs_forecast")
            owm_savepath = get_latest_forecast_file(daily_forecasts_dir, stamp_today, "owm_forecast")
            met_savepath = get_latest_forecast_file(daily_forecasts_dir, stamp_today, "met_forecast")

            ifs_fcst = pd.read_csv(ifs_savepath)
            owm_fcst = pd.read_csv(owm_savepath)
            met_fcst = pd.read_csv(met_savepath)

            forecast_time = get_forecast_time_from_path(ifs_savepath, tz_forecast)

        except Exception as e:
            raise Exception(f"While trying to load the weather forecast the following exception occured:\n{e}\nSet "
                            f"download_weather_forecast_now=True to download today's weather forecast.")

        finally:
            print(f"\nWEATHER FORECASTS LOADED FROM FILES:")
            print(ifs_savepath)
            print(owm_savepath)
            print(met_savepath)

    if create_inference_file:

        # --------------------------------------------------------------------------------------------------------------
        # --- PRE-PROCESS DATA (1/3) -----------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # RENAME
        ifs_fcst = ifs_fcst.rename(columns={"time": "timestamp",
                                            "wind_speed_100m": "IFS_wind_speed_100m",
                                            "wind_direction_100m": "IFS_wind_direction_100m",
                                            "temperature_2m": "IFS_temperature_2m",
                                            "snowfall": "IFS_snowfall",
                                            "relative_humidity_2m": "IFS_relative_humidity_2m",
                                            "rain": "IFS_rain",
                                            "surface_pressure": "IFS_surface_pressure"})
        owm_fcst = owm_fcst.rename(columns={"time": "timestamp",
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
        met_fcst = met_fcst.rename(columns={"time": "timestamp",
                                            "TEMP80": "METHF_TEMP80",
                                            "TEMP120": "METHF_TEMP120",
                                            "RH80": "METHF_RH80",
                                            "RH120": "METHF_RH120",
                                            "WSG10": "METHF_WSG10",
                                            "ABL_H": "METHF_ABL_H",
                                            "WS10": "METHF_WS10",
                                            "WS80": "METHF_WS80",
                                            "WS120": "METHF_WS120",
                                            "WD10": "METHF_WD10",
                                            "WD80": "METHF_WD80",
                                            "WD120": "METHF_WD120",
                                            "SWDN": "METHF_SWDN",
                                            "RAINFALL": "METHF_RAINFALL",
                                            "SNOWFALL": "METHF_SNOWFALL"})

        # MERGE
        ifs_fcst["timestamp_utc"] = pd.to_datetime(ifs_fcst["timestamp"], utc=True)  # => tz_inference_file = UTC
        ifs_fcst.drop(columns=["timestamp"], inplace=True)
        owm_fcst["timestamp_utc"] = pd.to_datetime(owm_fcst["timestamp"], utc=True)  # => tz_inference_file = UTC
        owm_fcst.drop(columns=["timestamp"], inplace=True)
        df = pd.merge(ifs_fcst, owm_fcst, on="timestamp_utc", how="inner")
        met_fcst["timestamp_utc"] = pd.to_datetime(met_fcst["timestamp"], utc=True)
        met_fcst.drop(columns=["timestamp"], inplace=True)
        df = pd.merge(df, met_fcst, on="timestamp_utc", how="inner")

        # DROP SELECT COLUMNS, FIX NAN
        cols_to_drop = ["location_id", "precipitation", "OWM_temp_min", "OWM_temp_max"]
        df.drop(columns=cols_to_drop, inplace=True)
        cols_to_fix = ["OWM_rain_1h", "OWM_snow_1h"]
        df[cols_to_fix] = df[cols_to_fix].fillna(0)

        # EXTEND: DATE PROGRESS
        def days_in_year(ts):
            return 366 if ts.is_leap_year else 365

        df['year_progress'] = df['timestamp_utc'].apply(days_in_year)
        df['year_progress'] = df['timestamp_utc'].dt.dayofyear / df['year_progress']
        df['day_progress'] = df['timestamp_utc'].dt.hour / 24.0

        # ADD COLUMNS
        colnames_curtailment = [f"turbine_{i}_Curtailment mode" for i in turbineIds]
        colnames_opstate = [f"turbine_{i}_Operating state" for i in turbineIds]
        df = df.assign(**{col: 0 for col in colnames_curtailment})
        df = df.assign(**{col: 3 for col in colnames_opstate})

        # --------------------------------------------------------------------------------------------------------------
        # --- PRE-PROCESS DATA (2/3) -----------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # TIME-SHIFT ADDITIONS
        shifts = [-2, -1, 1, 2]
        to_shift = [
            "IFS_wind_speed_100m",
            "IFS_wind_direction_100m",
            "IFS_temperature_2m",
            "IFS_snowfall",
            "IFS_relative_humidity_2m",
            "IFS_rain",
            "IFS_surface_pressure",
            "OWM_temp",
            "OWM_pressure",
            "OWM_humidity",
            "OWM_wind_speed",
            "OWM_wind_gust",
            "OWM_wind_deg",
            "OWM_rain_1h",
            "OWM_snow_1h",
            "METHF_WS10",
            "METHF_WS80",
            "METHF_WS120",
            "METHF_WD10",
            "METHF_WD80",
            "METHF_WD120",
            "METHF_TEMP80",
            "METHF_TEMP120",
            "METHF_RH80",
            "METHF_RH120",
            "METHF_ABL_H",
            "METHF_RAINFALL",
            "METHF_SNOWFALL",
            "METHF_SWDN",
            "METHF_WSG10"
        ]
        new_cols = {}
        for col in to_shift:
            for shift in shifts:
                target_times = df['timestamp_utc'] + pd.Timedelta(hours=shift)
                shifted_values = df.set_index('timestamp_utc')[col].reindex(target_times, method='nearest').values
                sign = '+' if shift >= 0 else ''
                new_cols[f'{col}_shift{sign}{shift}'] = shifted_values
        df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)

        # --------------------------------------------------------------------------------------------------------------
        # --- PRE-PROCESS DATA (3/3) -----------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # DEFINE HOW TO PRE-PROCESS / SCALE WHICH COLUMN
        # cols where 1 == 0
        cols_sincos1 = ["year_progress", "day_progress"]
        # cols where 360 == 0
        cols_sincos360 = ["IFS_wind_direction_100m", "OWM_wind_deg", "METHF_WD10", "METHF_WD80", "METHF_WD120"]
        cols_sincos360 = [col for col in df.columns if any(col.startswith(prefix) for prefix in cols_sincos360)]
        # cols where division by maximum value is appropriate
        cols_divmax = [
            "IFS_wind_speed_100m",
            "IFS_temperature_2m",
            "IFS_snowfall",
            "IFS_relative_humidity_2m",
            "IFS_rain",
            "IFS_surface_pressure",
            "OWM_temp",
            "OWM_pressure",
            "OWM_humidity",
            "OWM_wind_speed",
            "OWM_wind_gust",
            "OWM_rain_1h",
            "OWM_snow_1h",
            "METHF_WS10",
            "METHF_WS80",
            "METHF_WS120",
            "METHF_TEMP80",
            "METHF_TEMP120",
            "METHF_RH80",
            "METHF_RH120",
            "METHF_ABL_H",
            "METHF_RAINFALL",
            "METHF_SNOWFALL",
            "METHF_SWDN",
            "METHF_WSG10"
        ]
        cols_divmax = [col for col in df.columns if any(col.startswith(prefix) for prefix in cols_divmax)]
        # onehot
        cols_onehot = [[f"turbine_{i}_Curtailment mode" for i in turbineIds],
                       [f"turbine_{i}_Operating state" for i in turbineIds]]
        onehot_categories = [[0, 1, 2, 3],
                             [0, 1, 2, 3]]
        onehot_replacenan = [0, 0]

        # load scaling factors
        with open(scaling_factors_dir) as f:
            scaling_factors = json.load(f)

        df, _ = preprocess_data(
            df,
            scaling_factors,
            cols_onehot=cols_onehot,
            onehot_categories=onehot_categories,
            onehot_replacenan=onehot_replacenan,
            cols_sincos1=cols_sincos1,
            cols_sincos360=cols_sincos360,
            cols_divmax=cols_divmax
        )

        print(f"\nINFERENCE FILE DF CREATED:")
        print(df.head(5))
        print(df.shape)

    if save_inference_file:
        # --------------------------------------------------------------------------------------------------------------
        # --- SAVE INFERENCE FILE --------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        df.to_csv(inference_file_dir, index=False)

        print(f"\nINFERENCE FILE SAVED TO: {inference_file_dir}")

    if load_inference_file:
        # --------------------------------------------------------------------------------------------------------------
        # --- LOAD INFERENCE FILE --------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        df = pd.read_csv(inference_file_dir)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

        print(f"\nINFERENCE FILE LOADED FROM: {inference_file_dir}")

    if create_power_output_forecast:

        # --------------------------------------------------------------------------------------------------------------
        # --- FILTER BY TIMESTAMP --------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # FILTER 0-24 STOCKHOLM TIME
        df["timestamp_se"] = df["timestamp_utc"].dt.tz_convert(tz_forecast)
        start_se = pd.Timestamp(f"{stamp_tomorrow} 00:00:00", tz=tz_forecast)
        end_se = pd.Timestamp(f"{stamp_dayafter_tomorrow} 00:00:00", tz=tz_forecast)
        mask = (df["timestamp_se"] >= start_se) & (df["timestamp_se"] < end_se)
        df = df[mask]

        # --------------------------------------------------------------------------------------------------------------
        # --- INPUT COLUMN SETS (WIND TASK) ----------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # INPUT COLS
        input_cols_wind_task = ([
            "IFS_wind_speed_100m",
            "IFS_wind_direction_100m_sin",
            "IFS_wind_direction_100m_cos",
            "IFS_temperature_2m",
            "IFS_surface_pressure",
            "IFS_relative_humidity_2m",
            "IFS_rain",
            "IFS_snowfall",
            "OWM_wind_speed",
            "OWM_wind_gust",
            "OWM_wind_deg_sin",
            "OWM_wind_deg_cos",
            "OWM_temp",
            "OWM_pressure",
            "OWM_humidity",
            "OWM_rain_1h",
            "OWM_snow_1h",
            "METHF_WS10",
            "METHF_WS80",
            "METHF_WS120",
            "METHF_WD10_sin",
            "METHF_WD10_cos",
            "METHF_WD80_sin",
            "METHF_WD80_cos",
            "METHF_WD120_sin",
            "METHF_WD120_cos",
            "METHF_TEMP80",
            "METHF_TEMP120",
            "METHF_RH80",
            "METHF_RH120",
            "METHF_ABL_H",
            "METHF_RAINFALL",
            "METHF_SNOWFALL",
            "METHF_SWDN",
            "METHF_WSG10",
            "year_progress_sin",
            "year_progress_cos",
            "day_progress_sin",
            "day_progress_cos"
        ])
        input_cols_wind_task.extend(
            [f"turbine_{i}_Operating state_{j}" for i in turbineIds for j in operating_mode_list]
        )
        input_cols_wind_task.extend(
            [f"turbine_{i}_Curtailment mode_{j}" for i in turbineIds for j in curtailment_mode_list]
        )

        # INPUT COL TIME SHIFT
        cols_to_shift_sincos = ["IFS_wind_direction_100m", "OWM_wind_deg", "METHF_WD10", "METHF_WD80", "METHF_WD120"]
        cols_to_shift_other = [
            "IFS_wind_speed_100m", "IFS_temperature_2m", "IFS_surface_pressure", "IFS_relative_humidity_2m",
            "IFS_rain", "IFS_snowfall", "OWM_wind_speed", "OWM_wind_gust", "OWM_temp", "OWM_pressure", "OWM_humidity",
            "OWM_rain_1h", "OWM_snow_1h", "METHF_WS10", "METHF_WS80", "METHF_WS120", "METHF_TEMP80",
            "METHF_TEMP120", "METHF_RH80", "METHF_RH120", "METHF_ABL_H", "METHF_RAINFALL",
            "METHF_SNOWFALL", "METHF_SWDN", "METHF_WSG10",
        ]
        for col in cols_to_shift_other:
            for s in shifts:
                sign = '+' if s >= 0 else ''
                input_cols_wind_task.append(f"{col}_shift{sign}{s}")
        for col in cols_to_shift_sincos:
            for s in shifts:
                sign = '+' if s >= 0 else ''
                input_cols_wind_task.append(f"{col}_shift{sign}{s}_sin")
                input_cols_wind_task.append(f"{col}_shift{sign}{s}_cos")

        # OUTPUT COLS
        output_cols_wind_task = ([
            "turbine_AVG_Wind speed",
            "turbine_AVG_Wind speed, Standard deviation",
            "turbine_AVG_Wind direction_sin",
            "turbine_AVG_Wind direction_cos",
        ])
        output_cols_wind_task.extend([f"turbine_{i}_Wind speed" for i in turbineIds])
        output_cols_wind_task.extend([f"turbine_{i}_Wind direction_sin" for i in turbineIds])
        output_cols_wind_task.extend([f"turbine_{i}_Wind direction_cos" for i in turbineIds])

        # --------------------------------------------------------------------------------------------------------------
        # --- ML MODEL PREDICTIONS: WIND TASK --------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # LOAD MODEL, GET PREDICTIONS, ADD TO DF
        wind_model_dir = f"MODELS/model_{wind_model_name}.pkl"
        model_wind = MLPModel.load(wind_model_dir)

        preds_wind = model_wind.predict(df)
        pred_cols = [f"PRED_" + col for col in output_cols_wind_task]
        pred_df = pd.DataFrame(preds_wind, index=df.index, columns=pred_cols)
        df_incl_wind_preds = pd.concat([df, pred_df], axis=1)

        # --------------------------------------------------------------------------------------------------------------
        # --- INPUT COLUMN SETS (POWER TASK) ---------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # INPUT COLS
        input_cols_power_task = ([
            "IFS_wind_speed_100m",
            "IFS_wind_direction_100m_sin",
            "IFS_wind_direction_100m_cos",
            "IFS_temperature_2m",
            "IFS_surface_pressure",
            "IFS_relative_humidity_2m",
            "IFS_rain",
            "IFS_snowfall",
            "OWM_wind_speed",
            "OWM_wind_gust",
            "OWM_wind_deg_sin",
            "OWM_wind_deg_cos",
            "OWM_temp",
            "OWM_pressure",
            "OWM_humidity",
            "OWM_rain_1h",
            "OWM_snow_1h",
            "METHF_WS10",
            "METHF_WS80",
            "METHF_WS120",
            "METHF_WD10_sin",
            "METHF_WD10_cos",
            "METHF_WD80_sin",
            "METHF_WD80_cos",
            "METHF_WD120_sin",
            "METHF_WD120_cos",
            "METHF_TEMP80",
            "METHF_TEMP120",
            "METHF_RH80",
            "METHF_RH120",
            "METHF_ABL_H",
            "METHF_RAINFALL",
            "METHF_SNOWFALL",
            "METHF_SWDN",
            "METHF_WSG10",
            "year_progress_sin",
            "year_progress_cos",
            "day_progress_sin",
            "day_progress_cos"
        ])
        input_cols_power_task.extend([f"turbine_{i}_Operating state_{j}"
                                      for i in turbineIds
                                      for j in operating_mode_list])
        input_cols_power_task.extend([f"turbine_{i}_Curtailment mode_{j}"
                                      for i in turbineIds
                                      for j in curtailment_mode_list])
        input_cols_power_task.extend([
            "PRED_turbine_AVG_Wind speed",
            "PRED_turbine_AVG_Wind speed, Standard deviation",
            "PRED_turbine_AVG_Wind direction_sin",
            "PRED_turbine_AVG_Wind direction_cos",
        ])
        input_cols_power_task.extend([f"PRED_turbine_{i}_Wind speed" for i in turbineIds])
        input_cols_power_task.extend([f"PRED_turbine_{i}_Wind direction_sin" for i in turbineIds])
        input_cols_power_task.extend([f"PRED_turbine_{i}_Wind direction_cos" for i in turbineIds])

        # POWER TASK TIME SHIFT
        # POWER TASK TIME SHIFT
        shifts = [-2, -1, 1, 2]
        cols_to_shift_sincos = ["IFS_wind_direction_100m", "OWM_wind_deg", "METHF_WD10", "METHF_WD80", "METHF_WD120"]
        cols_to_shift_other = [
            "IFS_wind_speed_100m", "IFS_temperature_2m", "IFS_surface_pressure", "IFS_relative_humidity_2m",
            "IFS_rain", "IFS_snowfall", "OWM_wind_speed", "OWM_temp", "OWM_pressure", "OWM_humidity",
            "OWM_rain_1h", "OWM_snow_1h", "METHF_WS10", "METHF_WS80", "METHF_WS120", "METHF_TEMP80",
            "METHF_TEMP120", "METHF_RH80", "METHF_RH120", "METHF_ABL_H", "METHF_RAINFALL",
            "METHF_SNOWFALL", "METHF_SWDN", "METHF_WSG10",
        ]
        for col in cols_to_shift_other:
            for s in shifts:
                sign = '+' if s >= 0 else ''
                input_cols_power_task.append(f"{col}_shift{sign}{s}")
        for col in cols_to_shift_sincos:
            for s in shifts:
                sign = '+' if s >= 0 else ''
                input_cols_power_task.append(f"{col}_shift{sign}{s}_sin")
                input_cols_power_task.append(f"{col}_shift{sign}{s}_cos")

        # OUTPUT COLS
        output_cols_power_task = ([f"turbine_{i}_Power" for i in turbineIds])

        # ------------------------------------------------------------------------------------------------------------------
        # --- ML MODEL PREDICTIONS: POWER TASK -----------------------------------------------------------------------------
        # ------------------------------------------------------------------------------------------------------------------

        # LOAD MODEL, GET PREDICTIONS
        power_model_dir = f"MODELS/model_{power_model_name}.pkl"
        model_power = MLPModel.load(power_model_dir)
        preds_power = model_power.predict(df_incl_wind_preds)

        print(f"\nPOWER OUTPUT FORECAST CREATED:")
        print(preds_power[:5, :])
        print(preds_power.shape)

    if format_power_output_forecast:
        # --------------------------------------------------------------------------------------------------------------
        # --- RE-UPSCALE, TIME-INTERPOLATE AND CLIP POWER OUTPUT FORECASTS ---------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # LOAD DATA
        with open(scaling_factors_dir) as f:
            scaling_factors = json.load(f)

        # RE-UPSCALE
        # from power in range [0, 1] to [0, 3800]
        preds_power_upscaled = preds_power * scaling_factors['turbine_53_Power']

        # PREDICTIONS TO DF
        prediction_colnames_list = [f"PRED_turbine_{i}_Power" for i in turbineIds]
        power_prediction_df = pd.DataFrame(preds_power_upscaled, columns=prediction_colnames_list)
        ts_hourly = pd.date_range(pd.Timestamp(f"{stamp_tomorrow} 00:00:00", tz=tz_forecast),
                                  periods=24, freq="1h")
        power_prediction_df.insert(0, "timestamp_se", ts_hourly)

        # INTERPOLATE
        target_index = pd.date_range(ts_hourly[0], periods=96, freq="15min", tz=tz_forecast)
        df_15 = (
            power_prediction_df
            .set_index("timestamp_se")
            .reindex(target_index)
            .interpolate(method="time")
            .reset_index()
            .rename(columns={"index": "timestamp_se"})
        )

        # CLIP
        df_15[prediction_colnames_list] = df_15[prediction_colnames_list].clip(lower=prediction_clip_power[0],
                                                                               upper=prediction_clip_power[1])

        # --------------------------------------------------------------------------------------------------------------
        # --- MAP TURBINES TO METERS -----------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # SCALING FACTORS
        K1_scaling = 0.95  # calculated in 00_meters_losses.py
        K2_scaling = 0.95  # calculated in 00_meters_losses.py
        K3_scaling = 0.95  # calculated in 00_meters_losses.py

        # SUM UP TURBINES PER METER
        K1_turbineIds = [1, 2]
        K2_turbineIds = [3, 4]
        K3_turbineIds = [5, 6]
        K1 = [f"PRED_turbine_{i}_Power" for i in K1_turbineIds]
        K2 = [f"PRED_turbine_{i}_Power" for i in K2_turbineIds]
        K3 = [f"PRED_turbine_{i}_Power" for i in K3_turbineIds]
        df_15["PRED_K1"] = df_15[K1].sum(axis=1)  # 124
        df_15["PRED_K2"] = df_15[K2].sum(axis=1)  # 123
        df_15["PRED_K3"] = df_15[K3].sum(axis=1)  # 122

        # APPLY CORRECTION FACTOR (SCALING)
        df_15["PRED_K1_corrected"] = df_15["PRED_K1"] * K1_scaling
        df_15["PRED_K2_corrected"] = df_15["PRED_K2"] * K2_scaling
        df_15["PRED_K3_corrected"] = df_15["PRED_K3"] * K3_scaling

        # --------------------------------------------------------------------------------------------------------------
        # --- FORMAT FOR TABULAR ---------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        # CREATE K1-ONLY DF
        df_TAB_1 = df_15[["timestamp_se", "PRED_K1_corrected"]].copy()
        df_TAB_1.rename(columns={"PRED_K1_corrected": "Forecast(kW)", }, inplace=True)
        df_TAB_1["WindPlant"] = "1234567890"
        df_TAB_1["InsCap(kW)"] = 3800 * 5
        ts_from = pd.to_datetime(df_TAB_1["timestamp_se"], utc=False)
        ts_to = ts_from + pd.Timedelta(minutes=15)
        df_TAB_1["From yyyy-MM-dd HH:mm"] = ts_from.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_1["UTC offset from (UTC+/-hhmm)"] = ts_from.dt.strftime("UTC%z")
        df_TAB_1["To yyyy-MM-dd HH:mm"] = ts_to.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_1["UTC offset to (UTC+/-hhmm)"] = ts_to.dt.strftime("UTC%z")
        df_TAB_1 = df_TAB_1[["WindPlant", "InsCap(kW)", "From yyyy-MM-dd HH:mm", "UTC offset from (UTC+/-hhmm)",
                             "To yyyy-MM-dd HH:mm", "UTC offset to (UTC+/-hhmm)", "Forecast(kW)"]]

        # CREATE K2-ONLY DF
        df_TAB_2 = df_15[["timestamp_se", "PRED_K2_corrected"]].copy()
        df_TAB_2.rename(columns={"PRED_K2_corrected": "Forecast(kW)", }, inplace=True)
        df_TAB_2["WindPlant"] = "1234567890"
        df_TAB_2["InsCap(kW)"] = 3800 * 5
        ts_from = pd.to_datetime(df_TAB_2["timestamp_se"], utc=False)
        ts_to = ts_from + pd.Timedelta(minutes=15)
        df_TAB_2["From yyyy-MM-dd HH:mm"] = ts_from.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_2["UTC offset from (UTC+/-hhmm)"] = ts_from.dt.strftime("UTC%z")
        df_TAB_2["To yyyy-MM-dd HH:mm"] = ts_to.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_2["UTC offset to (UTC+/-hhmm)"] = ts_to.dt.strftime("UTC%z")
        df_TAB_2 = df_TAB_2[["WindPlant", "InsCap(kW)", "From yyyy-MM-dd HH:mm", "UTC offset from (UTC+/-hhmm)",
                             "To yyyy-MM-dd HH:mm", "UTC offset to (UTC+/-hhmm)", "Forecast(kW)"]]

        # CREATE K3-ONLY DF
        df_TAB_3 = df_15[["timestamp_se", "PRED_K3_corrected"]].copy()
        df_TAB_3.rename(columns={"PRED_K3_corrected": "Forecast(kW)", }, inplace=True)
        df_TAB_3["WindPlant"] = "1234567890"
        df_TAB_3["InsCap(kW)"] = 3800 * 6
        ts_from = pd.to_datetime(df_TAB_3["timestamp_se"], utc=False)
        ts_to = ts_from + pd.Timedelta(minutes=15)
        df_TAB_3["From yyyy-MM-dd HH:mm"] = ts_from.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_3["UTC offset from (UTC+/-hhmm)"] = ts_from.dt.strftime("UTC%z")
        df_TAB_3["To yyyy-MM-dd HH:mm"] = ts_to.dt.strftime("%Y-%m-%d %H:%M")
        df_TAB_3["UTC offset to (UTC+/-hhmm)"] = ts_to.dt.strftime("UTC%z")
        df_TAB_3 = df_TAB_3[["WindPlant", "InsCap(kW)", "From yyyy-MM-dd HH:mm", "UTC offset from (UTC+/-hhmm)",
                             "To yyyy-MM-dd HH:mm", "UTC offset to (UTC+/-hhmm)", "Forecast(kW)"]]

        # JOIN ALL THREE DFS
        df_TAB = pd.concat([df_TAB_1, df_TAB_2, df_TAB_3], ignore_index=True)

        print(f"\nPOWER OUTPUT FORECAST FORMATTED FOR SR ENERGY:")
        print(df_TAB.head(5))
        print(df_TAB.shape)

    if save_power_output_forecast:
        # --------------------------------------------------------------------------------------------------------------
        # --- SAVE FORECAST TO FILE ------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        header = (f"Forecast at timezone {tz_forecast}. "
                  f"Forecast generated at {forecast_time.strftime('%Y-%m-%d %H:%M %Z')},,,,,,,")
        with open(forecast_filedir + forecast_filename, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            df_TAB.to_csv(f, index=False)
        print(f"\nPOWER OUTPUT FORECAST SAVED TO: {forecast_filedir + forecast_filename}")

    if upload_power_output_forecast:

        # --------------------------------------------------------------------------------------------------------------
        # --- UPLOAD FORECAST FILE TO FTP SERVER -----------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------

        upload_success = upload_file_sftp(ftp_connection, forecast_filedir + forecast_filename, "/" + forecast_filename)
        if upload_success:
            print(f"\nPOWER OUTPUT FORECAST FILE UPLOAD SUCCESSFUL: {ftp_connection['host'] + '/' + forecast_filename}")
        else:
            print(f"POWER OUTPUT FORECAST FILE UPLOAD FAILED.")


if __name__ == '__main__':

    """ This file downloads the latest weather forecasts and runs inference with the pre-trained prediction models,
    then organizes the data into tabular form, saves it as a file, and uploads the file via FTP.
    """

    # LOCATION AND TIME
    lat = 50.00
    lon = 10.00
    tz_inference_file = "UTC"           # loaded file has timestamps in UTC
    tz_forecast = "Europe/Stockholm"    # we need to handle everything from Stockholm time

    # CREATE TIME STAMPS
    dtnow = datetime.now(ZoneInfo(tz_forecast))
    stamp_today = dtnow.strftime("%Y%m%d")
    stamp_now = dtnow.strftime("%Y%m%d%H%M")
    tomorrow = dtnow + timedelta(days=1)
    dayafter_tomorrow = dtnow + timedelta(days=2)
    stamp_tomorrow = tomorrow.strftime("%Y%m%d")
    stamp_dayafter_tomorrow = dayafter_tomorrow.strftime("%Y%m%d")

    # PATHS
    daily_forecasts_dir = "FORECASTS_WEATHER/"
    ifs_savepath = f"{daily_forecasts_dir}/{stamp_now}_ecmwf_ifs_forecast.csv"
    owm_savepath = f"{daily_forecasts_dir}/{stamp_now}_owm_forecast.csv"
    met_savepath = f"{daily_forecasts_dir}/{stamp_now}_met_forecast.csv"
    inference_file_dir = f"{daily_forecasts_dir}/{stamp_now}_inference_file.csv"
    scaling_factors_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_scaling_factors.json"
    forecast_filedir = "FORECASTS_POWER_OUTPUT/"
    forecast_filename = dtnow.strftime("%Y%m%d%H%M") + "_DAforecast_Rise_model_02.csv"

    # FILE PROCEDURE
    download_weather_forecast_now = True    # True | if False: looks for past forecast from the same day and uses that // may need fix
    create_inference_file = True            # True
    save_inference_file = True              # True
    load_inference_file = False             # False | only needed if create_inference_file & save_inference_file = False
    create_power_output_forecast = True     # True
    format_power_output_forecast = True     # True
    save_power_output_forecast = True       # True
    upload_power_output_forecast = False    # True | False only for testing without upload

    # FTP SETTINGS
    ftp_connection = {
        "host": "xxx",  # omit sftp://
        "port": 22,
        "user": "xxx",
        "password": "xxx"
    }

    # MODEL AND PROCESSING SETTINGS
    wind_model_name = 'wind_model'
    power_model_name = 'power_model'
    prediction_clip_power = [0, 10000]  # max power per turbine

    # FIXED SETTINGS/VARIABLES
    turbineIds = [1, 2, 3, 4]
    meterIds = [111, 222, 333]
    curtailment_mode_list = [0, 1, 2, 3]
    operating_mode_list = [0, 1, 2, 3]

    main(
        download_weather_forecast_now,
        create_inference_file,
        save_inference_file,
        load_inference_file,
        create_power_output_forecast,
        format_power_output_forecast,
        save_power_output_forecast,
        upload_power_output_forecast,
        ftp_connection,
        lat,
        lon,
        tz_inference_file,
        tz_forecast,
        wind_model_name,
        power_model_name,
        prediction_clip_power,
        turbineIds,
        curtailment_mode_list,
        operating_mode_list,
        dtnow,
        stamp_tomorrow,
        stamp_dayafter_tomorrow,
        daily_forecasts_dir,
        ifs_savepath,
        owm_savepath,
        met_savepath,
        inference_file_dir,
        scaling_factors_dir,
        forecast_filedir,
        forecast_filename
    )