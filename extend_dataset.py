import pandas as pd
import numpy as np


def sincos2deg(sincomp, coscomp):
    angle = np.rad2deg(np.arctan2(sincomp, coscomp))
    return angle % 360


def main(dataset_dir, dataset_extended_dir, turbineIds, meterIds):


    # LOAD DATASET
    df = pd.read_parquet(dataset_dir)

    # EXTEND: AVERAGE WIND SPEED COL
    scada_cols = [f"turbine_{i}_Wind speed" for i in turbineIds]
    df["turbine_AVG_Wind speed"] = df[scada_cols].mean(axis=1)
    scada_cols = [f"turbine_{i}_Wind speed, Standard deviation" for i in turbineIds]
    df["turbine_AVG_Wind speed, Standard deviation"] = df[scada_cols].mean(axis=1)

    # EXTEND: AVERAGE WIND DIRECTION COL
    scada_cols = [f"turbine_{i}_Wind direction" for i in turbineIds]
    avg_sin = np.mean(np.sin(np.deg2rad(df[scada_cols])), axis=1)
    avg_cos = np.mean(np.cos(np.deg2rad(df[scada_cols])), axis=1)
    df["turbine_AVG_Wind direction"] = sincos2deg(avg_sin, avg_cos)

    # EXTEND: ADD DELAYED SCADA DATA (00:00-08:00 = 24h delay, 08:01-24:00 = 48h delay)
    # FOR cols: "turbine_AVG_Wind speed", "turbine_AVG_Wind speed, Standard deviation", "turbine_AVG_Wind direction"
    # Ensure timestamp is datetime type
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # Define the columns to shift
    cols_to_shift = [
        "turbine_AVG_Wind speed",
        "turbine_AVG_Wind speed, Standard deviation",
        "turbine_AVG_Wind direction"
    ]
    # Set timestamp as index for time-based operations
    df = df.set_index('timestamp')
    # Create shifted columns using 48h timedelta
    for col in cols_to_shift:
        df[f"{col}_TSHIFT"] = df[col].shift(freq='-48h')

    # Reset index to bring timestamp back as a column
    df = df.reset_index()


    # EXTEND: DATE PROGRESS
    def days_in_year(ts):
        return 366 if ts.is_leap_year else 365
    df['year_progress'] = df['timestamp'].apply(days_in_year)
    df['year_progress'] = df['timestamp'].dt.dayofyear / df['year_progress']
    df['day_progress'] = df['timestamp'].dt.hour / 24.0

    # PRINT / DEBUG
    print(*list(df.columns), sep="\n")

    # SAVE DATASET
    df.to_parquet(dataset_extended_dir, index=False)
    print(f"combined dataset saved as {dataset_extended_dir}.")


if __name__ == '__main__':

    # PATHS
    dataset_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025.parquet"
    dataset_extended_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_ext.parquet"

    # FIXED VARIABLES
    turbineIds = [1, 2, 3, 4]
    meterIds = [10, 11, 12]

    # RUN DATASET EXTENSION
    main(dataset_dir, dataset_extended_dir, turbineIds, meterIds)
