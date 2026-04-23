import pandas as pd
import json

from auxiliary import preprocess_data


def main(dataset_extended_dir,
         dataset_train_dir,
         dataset_test_dir,
         dataset_train_mask_dir,
         dataset_test_mask_dir,
         scaling_factors_dir,
         turbineIds,
         meterIds,
         shifts):

    # LOAD DATA
    df = pd.read_parquet(dataset_extended_dir)

    # TIME-SHIFT ADDITIONS
    to_shift = [
        "IFS_wind_speed_100m",
        "IFS_wind_direction_100m",
        "IFS_temperature_2m",
        "IFS_snowfall",
        "IFS_relative_humidity_2m",
        "IFS_rain",
        "IFS_surface_pressure",
        "OWM_temp",
        "OWM_temp_min",
        "OWM_temp_max",
        "OWM_pressure",
        "OWM_humidity",
        "OWM_wind_speed",
        "OWM_wind_deg",
        "OWM_wind_gust",
        "OWM_rain_1h",
        "OWM_snow_1h",
        "OWMHF_temperature",
        "OWMHF_pressure",
        "OWMHF_ground_pressure",
        "OWMHF_humidity",
        "OWMHF_wind_speed",
        "OWMHF_wind_deg",
        "OWMHF_rain",
        "OWMHF_snow",
        "OWMHF_ice",
        "OWMHF_fr_rain",
        "OWMHF_snow_depth",
        "OWMHF_rate",
        "MET_wind_speed_10m",
        "MET_wind_direction_10m",
        "MET_air_temperature_2m",
        "MET_relative_humidity_2m",
        "MET_precipitation_amount",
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
        "METHF_WS_HUB",
        "METHF_WD_HUB",
        "METHF_TEMP_HUB",
        "METHF_TKE_HUB",
        "METHF_TI_HUB",
        "METHF_ABL_H",
        "METHF_RAINFALL",
        "METHF_SNOWFALL",
        "METHF_SWDN",
        "METHF_WSG10"
    ]

    new_cols = {}
    for col in to_shift:
        for shift in shifts:
            target_times = df['timestamp'] + pd.Timedelta(hours=shift)
            shifted_values = df.set_index('timestamp')[col].reindex(target_times, method='nearest').values
            sign = '+' if shift >= 0 else ''
            new_cols[f'{col}_shift{sign}{shift}'] = shifted_values
    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)

    # CUT OFF PRE-2020 DATA
    df = df[df['timestamp'] >= "2020-01-01"].copy()

    # DROP SELECT COLUMNS
    cols_to_drop = [f"meter_{i}_Grid Meter Energy Export" for i in meterIds]
    cols_to_drop.extend([f"turbine_{i}_Ambient temperature" for i in turbineIds])
    cols_to_drop.extend([f"turbine_{i}_Operating Time" for i in turbineIds])
    cols_to_drop.extend([f"turbine_{i}_Time-based System Avail." for i in turbineIds])
    df.drop(columns=cols_to_drop, inplace=True)

    # NAN INFO
    print_nan_info = False
    if print_nan_info:
        nan_info = df.isna().sum()
        num_rows_with_nan = df.isna().any(axis=1).sum()
        print(nan_info.to_string())
        print(df.shape)
        print("Number of rows with any NaN:", num_rows_with_nan)

    # TRAIN / TEST SPLIT (2025 = TEST)
    df_test = df[df['timestamp'] >= "2025-01-01"].copy()
    df_train = df[df['timestamp'] < "2025-01-01"].copy()

    # CREATE NAN MASK
    nan_sensitive_cols = [f"turbine_{i}_Power" for i in turbineIds]
    nan_sensitive_cols.extend([f"turbine_{i}_Wind speed" for i in turbineIds])
    nan_sensitive_cols.extend([f"turbine_{i}_Wind direction" for i in turbineIds])
    df_train_mask = pd.DataFrame(df_train[nan_sensitive_cols].isna().any(axis=1), columns=["mask"])
    df_test_mask = pd.DataFrame(df_test[nan_sensitive_cols].isna().any(axis=1), columns=["mask"])

    # === PRE-PROCESS DATA =============================================================================================

    # DEFINE HOW TO PRE-PROCESS / SCALE WHICH COLUMN
    # cols where 1 == 0
    cols_sincos1 = ["year_progress", "day_progress"]
    # cols where 360 == 0
    cols_sincos360 = [
        "IFS_wind_direction_100m",
        "OWM_wind_deg",
        "turbine_AVG_Wind direction",
        "turbine_AVG_Wind direction_TSHIFT",
        "MET_wind_direction_10m",
        "METHF_WD10",
        "METHF_WD80",
        "METHF_WD120",
        "METHF_WD_HUB",
    ]

    # include the shift columns
    cols_sincos360 = [col for col in df.columns if any(col.startswith(prefix) for prefix in cols_sincos360)]

    cols_sincos360.extend([f"turbine_{i}_Wind direction" for i in turbineIds])
    # cols where division by maximum value is appropriate
    cols_divmax = ["IFS_wind_speed_100m",
                   "IFS_wind_direction_100m",
                   "IFS_temperature_2m",
                   "IFS_snowfall",
                   "IFS_relative_humidity_2m",
                   "IFS_rain",
                   "IFS_surface_pressure",
                   "IFS_wind_speed_100m_dsPWR",
                   "OWM_temp",
                   "OWM_temp_min",
                   "OWM_temp_max",
                   "OWM_pressure",
                   "OWM_humidity",
                   "OWM_wind_speed",
                   "OWM_wind_deg",
                   "OWM_wind_gust",
                   "OWM_rain_1h",
                   "OWM_snow_1h",
                   "OWMHF_temperature",
                   "OWMHF_pressure",
                   "OWMHF_ground_pressure",
                   "OWMHF_humidity",
                   "OWMHF_wind_speed",
                   "OWMHF_wind_deg",
                   "OWMHF_rain",
                   "OWMHF_snow",
                   "OWMHF_ice",
                   "OWMHF_fr_rain",
                   "OWMHF_snow_depth",
                   "OWMHF_rate",
                   "OWM_wind_speed_dsPWR",
                   "MET_wind_speed_10m",
                   "MET_air_temperature_2m",
                   "MET_relative_humidity_2m",
                   "MET_precipitation_amount",
                   "METHF_WS10",
                   "METHF_WS80",
                   "METHF_WS120",
                   "METHF_WS_HUB",
                   "METHF_TEMP80",
                   "METHF_TEMP120",
                   "METHF_TEMP_HUB",
                   "METHF_RH80",
                   "METHF_RH120",
                   "METHF_TKE_HUB",
                   "METHF_TI_HUB",
                   "METHF_ABL_H",
                   "METHF_RAINFALL",
                   "METHF_SNOWFALL",
                   "METHF_SWDN",
                   "METHF_WSG10",
                   "METHF_AGE",
                   "turbine_AVG_Wind speed",
                   "turbine_AVG_Wind speed_TSHIFT",
                   "turbine_AVG_Wind speed, Standard deviation",
                   "turbine_AVG_Wind speed, Standard deviation_TSHIFT"]
    # include the shift columns
    cols_divmax = [col for col in df.columns if any(col.startswith(prefix) for prefix in cols_divmax)]

    cols_divmax.extend([f"turbine_{i}_Wind speed" for i in turbineIds])
    cols_divmax.extend([f"turbine_{i}_Wind speed, Standard deviation" for i in turbineIds])
    cols_divmax.extend([f"turbine_{i}_Power" for i in turbineIds])
    cols_divmax.extend([f"turbine_{i}_Power, Standard deviation" for i in turbineIds])
    # onehot
    cols_onehot = [[f"turbine_{i}_Curtailment mode" for i in turbineIds],
                   [f"turbine_{i}_Operating state" for i in turbineIds]]
    onehot_categories = [[0, 1, 2, 3],
                         [0, 1, 2, 3]]
    onehot_replacenan = [0, 0]

    # PRE-PROCESS
    df_train, scaling_factors = preprocess_data(df_train,
                                                scaling_factors=None,
                                                cols_onehot=cols_onehot,
                                                onehot_categories=onehot_categories,
                                                onehot_replacenan=onehot_replacenan,
                                                cols_sincos1=cols_sincos1,
                                                cols_sincos360=cols_sincos360,
                                                cols_divmax=cols_divmax)
    df_test, _ = preprocess_data(df_test,
                                 scaling_factors,
                                 cols_onehot=cols_onehot,
                                 onehot_categories=onehot_categories,
                                 onehot_replacenan=onehot_replacenan,
                                 cols_sincos1=cols_sincos1,
                                 cols_sincos360=cols_sincos360,
                                 cols_divmax=cols_divmax)

    # === SAVE FILES ===================================================================================================

    # TRAIN AND TEST SET
    df_train.to_parquet(dataset_train_dir, index=False)
    print(f"training dataset saved to file: {dataset_train_dir}")
    df_test.to_parquet(dataset_test_dir, index=False)
    print(f"test dataset saved to file: {dataset_test_dir}")

    # MASKS (WHICH ROWS TO DELETE / NOT CONSIDER IN TRAINING)
    df_train_mask.to_parquet(dataset_train_mask_dir, index=False)
    print(f"Mask for training set saved to file: {dataset_train_mask_dir}")
    df_test_mask.to_parquet(dataset_test_mask_dir, index=False)
    print(f"Mask for training set saved to file: {dataset_test_mask_dir}")

    # SCALING FACTORS (FOR RE-UPSCALING IN VALIDATION / INFERENCE)
    with open(scaling_factors_dir, "w") as f:
        json.dump(scaling_factors, f, indent=2)
    print(f"scaling factors saved to file: {scaling_factors_dir}")

    # === SHOW TRAINING AND TEST SET (PREVIEW) =========================================================================

    print()
    print(df_train.head)
    print()
    print(df_test.head)
    print()
    print(*list(df_train.columns), sep="\n")


if __name__ == '__main__':

    # PATHS
    dataset_extended_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_ext.parquet"
    dataset_train_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train.parquet"
    dataset_test_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test.parquet"
    dataset_train_mask_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train_mask.parquet"
    dataset_test_mask_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test_mask.parquet"
    scaling_factors_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_scaling_factors.json"

    # FIXED VARIABLES
    turbineIds = [1, 2, 3, 4]
    meterIds = [111, 222, 333]

    # TIME SHIFTS
    shifts = [-2, -1, 1, 2]

    # RUN MAIN
    main(dataset_extended_dir,
         dataset_train_dir,
         dataset_test_dir,
         dataset_train_mask_dir,
         dataset_test_mask_dir,
         scaling_factors_dir,
         turbineIds,
         meterIds,
         shifts)