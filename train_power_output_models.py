import os
import random
import torch
import numpy as np
import pandas as pd
import json

import utils
import auxiliary as aux
from mlp import MLPModel

pd.set_option("display.max_columns", None)
pd.set_option("display.min_rows", 10)
pd.set_option("display.width", 0)


def main(
    seed,
    dataset_train_dir,
    dataset_test_dir,
    dataset_train_mask_dir,
    dataset_test_mask_dir,
    scaling_factors_dir,
    merge_train_and_test_sets,
    turbineIds,
    curtailment_mode_list,
    operating_mode_list,
    run_test,
    delete_masked_rows,
    include_time_shifts,
    include_power_curve_out,
    val_block_size,
    val_num_blocks,
    wind_inputs,
    pwr_inputs,
    plot_preds_targets_testset,
    wm_settings,
    pm_settings
):
    # SEEDS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # TRAINING TYPE (IMPORTANT!)
    TRAINING_TYPE = 'production'
    if TRAINING_TYPE == 'development':  # USE WHILE TUNING HYPER-PARAMETERS, NO USE OF HOLD-OUT TEST SET
        merge_train_and_test_sets = False
        run_test = True
    elif TRAINING_TYPE == 'test':  # USE HOLD-OUT TEST-SET (HOTS). CAUTION: AVOID BASING DECISIONS ON HOTS PERFORMANCE!
        merge_train_and_test_sets = False
        val_block_size = 0
        val_num_blocks = 0
        run_test = True
        wm_settings['post_hoc_early_stopping'] = False
        pm_settings['post_hoc_early_stopping'] = False
        wm_settings['model_name'] = f"{wm_settings['model_name']}_TEST"
        pm_settings['model_name'] = f"{pm_settings['model_name']}_TEST"
        wm_settings['epochs'] = 8
        pm_settings['epochs'] = 5
    elif TRAINING_TYPE == 'production':  # MERGES ALL AVAILABLE DATA BACK INTO A SINGLE TRAINING SET FOR PRODUCTION USE
        merge_train_and_test_sets = True
        val_block_size = 0
        val_num_blocks = 0
        run_test = False
        wm_settings['post_hoc_early_stopping'] = False
        pm_settings['post_hoc_early_stopping'] = False
        wm_settings['model_name'] = f"{wm_settings['model_name']}_PRODUCTION"
        pm_settings['model_name'] = f"{pm_settings['model_name']}_PRODUCTION"
        wm_settings['epochs'] = 8
        pm_settings['epochs'] = 5

    """
    HOTS (hold-out test sets) FOR TIME SERIES FORECASTING: When data has temporal structure—seasonal patterns, regime
    shifts, drift over time—random splits like MCXV (Monte Carlo cross-validation) are inappropriate because they break
    the temporal ordering, allowing the model to train on future data to predict the past and producing optimistically
    biased estimates. For forecasting problems, a contiguous HOTS taken from the end of the time series is the correct
    choice: it respects causality and tests whether the model generalizes forward in time, which is the actual
    deployment scenario. Rolling or expanding window validation is an alternative that preserves temporal ordering 
    while yielding multiple evaluation points and tighter confidence intervals, but a single contiguous HOTS is 
    sufficient when the goal is to document milestone improvements across a development cycle rather than to obtain 
    fine-grained uncertainty estimates.

    ABOUT HOLD-OUT TEST SETS (HOTS): The clean procedure is to use a HOTS exactly once after all hyperparameter 
    optimization is done, to obtain a final performance estimate, and to base no decisions on it whatsoever -- not even 
    a 'model A vs. model B' choice. In practice, this strict procedure is sometimes broken, and a final choice between 
    two models is made based on HOTS performance. This constitutes a trade-off: doing so leaks information into your 
    selection process and biases your reported estimate, but it is still very different from running hundreds of 
    experiments and picking the one that scored highest on HOTS (which would be hyperparameter tuning in disguise). 
    Any decision based on the HOTS can be seen as consuming some of its 'validity budget,' where a single binary 
    choice is minor leakage.

    TRAINING THE PRODUCTION MODEL: Once all evaluation is complete and all decisions have been finalized, the 
    production model should be trained on the entire available dataset, including the former HOTS. At this point no 
    unbiased performance estimate exists for the final model, and that is acceptable. The HOTS-based estimates from 
    development remain a reasonable (likely slightly conservative) proxy, since training on more data should not 
    degrade generalization. Any further performance assessment happens on genuinely new data as it arrives in 
    production, which is the only true test of real-world performance anyway.
    """

    # LOAD DATA
    with open(scaling_factors_dir) as f:
        scaling_factors = json.load(f)
    df_train_full = pd.read_parquet(dataset_train_dir)
    df_train_full_MASK = pd.read_parquet(dataset_train_mask_dir)
    df_test = pd.read_parquet(dataset_test_dir)
    df_test_MASK = pd.read_parquet(dataset_test_mask_dir)

    # ##################################################################################################################
    # ### DELETE OR MASK N/A ROWS ######################################################################################
    # ##################################################################################################################

    print(*list(df_train_full.columns), sep='\n')

    power_cols = [n for n in list(df_train_full.columns) if str(n).startswith('turbine_') and str(n).endswith('_Power')]
    num_rows_with_nan = df_train_full[power_cols].isna().any(axis=1).sum()

    # DEBUG
    print()
    print("=" * 80)
    print("=" * 80)
    print("=" * 80)
    print()

    print(f'POWER:')
    print(*list(power_cols), sep='\n')
    print(df_train_full.shape)
    print(f'num rows with nan: {num_rows_with_nan}')
    print()

    print(f'CURTAILMENT:')
    curt_cols = [n for n in list(df_train_full.columns) if
                 str(n).startswith('turbine_') and str(n).split('_')[-2] == 'Curtailment mode']
    # num_rows_with_nan = df_train_full[power_cols].isna().any(axis=1).sum()
    # print(*list(curt_cols), sep='\n')
    # (1) Distribution over all numbers in the specified columns
    all_values = df_train_full[curt_cols].values.ravel()  # Flatten all values into 1D array
    value_counts = pd.Series(all_values).value_counts().sort_index()
    print("Distribution of values across all specified columns:")
    print(value_counts)
    # (2) Count rows with only 0s in these columns
    rows_only_zeros = (df_train_full[curt_cols] == 0).all(axis=1).sum()
    print(f"Number of rows with only 0s: {rows_only_zeros}")

    print(f'OPERATING STATE:')
    os_cols = [n for n in list(df_train_full.columns) if
               str(n).startswith('turbine_') and str(n).split('_')[-2] == 'Operating state']
    # num_rows_with_nan = df_train_full[power_cols].isna().any(axis=1).sum()
    # print(*list(os_cols), sep='\n')
    # (1) Distribution over all numbers in the specified columns
    all_values = df_train_full[os_cols].values.ravel()  # Flatten all values into 1D array
    value_counts = pd.Series(all_values).value_counts().sort_index()
    print("Distribution of values across all specified columns:")
    print(value_counts)
    # (2) Count rows with only 0s in these columns
    rows_only_zeros = (df_train_full[os_cols] == 0).all(axis=1).sum()
    print(f"Number of rows with only 0s: {rows_only_zeros}")

    # DELETE MASKED TIMES
    if delete_masked_rows:
        df_train_full = df_train_full.loc[~df_train_full_MASK["mask"]]
        df_test = df_test.loc[~df_test_MASK["mask"]]

    # ##################################################################################################################
    # ### TRAIN / VAL SPLIT ############################################################################################
    # ##################################################################################################################

    # TRAIN / VAL SPLIT(RANDOM CONSECUTIVE - DAY BLOCKS = VAL)
    train_days = df_train_full['timestamp'].dt.tz_localize(None).dt.to_period("D").unique()
    train_days = sorted(train_days)
    val_days = []
    available_starts = list(range(len(train_days) - val_block_size + 1))
    for _ in range(val_num_blocks):
        start_idx = np.random.choice(available_starts)
        block_days = [train_days[start_idx + i] for i in range(val_block_size)]
        val_days.extend(block_days)
        available_starts = [i for i in available_starts if
                            i < start_idx - val_block_size or i > start_idx + val_block_size - 1]
    df_val = df_train_full[df_train_full['timestamp'].dt.tz_localize(None).dt.to_period("D").isin(val_days)].copy()
    df_train = df_train_full[~df_train_full['timestamp'].dt.tz_localize(None).dt.to_period("D").isin(val_days)].copy()

    # MERGE TRAIN AND TEST FOR PRODUCTION
    if merge_train_and_test_sets:
        df_train = pd.concat([df_train_full, df_test], axis=0, ignore_index=True)
        df_val = pd.DataFrame(columns=df_train.columns)  # empty df with same columns
        print(f"Production mode: merged train+test into {len(df_train)} samples")

    # DEBUG
    # CHECK FOR NANS IN TRAINING DATA
    print("\n" + "=" * 80)
    print("NaN CHECK")
    print("=" * 80)
    nan_cols = df_train.isna().sum()
    print(f"Columns with NaNs: {(nan_cols > 0).sum()} / {len(df_train.columns)}")
    print(f"\nTop 20 NaN columns:")
    print(nan_cols[nan_cols > 0].sort_values(ascending=False).head(20))
    print("=" * 80 + "\n")

    # PRINT OVERVIEW
    print()
    print("Training set shape:", df_train.shape)
    print("Validation set shape:", df_val.shape)
    print("Test set shape:", df_test.shape)
    print()
    print(*list(df_train.columns), sep="\n")
    print()

    # ------------------------------------------------------------------------------------------------------------------
    # --- INPUT COLUMN GROUPS ------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    # IFS
    IFS_group = ["IFS_wind_speed_100m", "IFS_wind_direction_100m", "IFS_temperature_2m", "IFS_surface_pressure",
                 "IFS_relative_humidity_2m", "IFS_rain", "IFS_snowfall"]
    IFS_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in IFS_group)]

    # OWM
    OWM_group = ["OWM_wind_speed", "OWM_wind_deg", "OWM_wind_gust", "OWM_temp", "OWM_pressure", "OWM_humidity",
                 "OWM_rain_1h", "OWM_snow_1h"]
    OWM_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in OWM_group)]
    OWM_group = [col for col in OWM_group if not col.startswith("OWM_temp_m")]  # kick out temp min and max entries

    # OWMHF
    OWMHF_group = ["OWMHF_temperature", "OWMHF_pressure", "OWMHF_ground_pressure", "OWMHF_humidity", "OWMHF_wind_speed",
                   "OWMHF_wind_deg", "OWMHF_rain", "OWMHF_snow", "OWMHF_ice", "OWMHF_fr_rain", "OWMHF_snow_depth",
                   "OWMHF_rate"]
    OWMHF_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in OWMHF_group)]

    # MET
    MET_group = ["MET_wind_speed_10m", "MET_wind_direction_10m", "MET_air_temperature_2m", "MET_relative_humidity_2m",
                 "MET_precipitation_amount"]
    MET_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in MET_group)]

    # MET HISTORIC FORECASTS
    METHF_group = [
        "METHF_WS10",
        "METHF_WD80",
        "METHF_WD120",
        "METHF_WD10",
        "METHF_WS80",
        "METHF_TEMP80",
        "METHF_RH80",
        "METHF_WS120",
        "METHF_TEMP120",
        "METHF_RH120",
        "METHF_ABL_H",
        "METHF_RAINFALL",
        "METHF_SNOWFALL",
        "METHF_SWDN",
        "METHF_WSG10"
    ]
    METHF_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in METHF_group)]

    # TIME
    TIME_group = ["year_progress", "day_progress"]
    TIME_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in TIME_group)]

    # SCADA TIME-SHIFTED
    SCADATS_group = ["turbine_AVG_Wind speed_TSHIFT", "turbine_AVG_Wind speed, Standard deviation_TSHIFT",
                     "turbine_AVG_Wind direction_TSHIFT"]
    SCADATS_group = [col for col in df_train.columns if any(col.startswith(prefix) for prefix in SCADATS_group)]

    # ------------------------------------------------------------------------------------------------------------------
    # --- INPUT COLUMN SETS (WIND TASK) --------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    # INPUT COLS
    input_cols_wind_task = (IFS_group * wind_inputs['IFS']
                            + OWM_group * wind_inputs['OWM']
                            + OWMHF_group * wind_inputs['OWMHF']
                            + MET_group * wind_inputs['MET']
                            + METHF_group * wind_inputs['METHF']
                            + SCADATS_group * wind_inputs['SCADATS']
                            + TIME_group * wind_inputs['TIME'])
    if not include_time_shifts:
        input_cols_wind_task = [col for col in input_cols_wind_task if not "_shift" in col]

    input_cols_wind_task.extend([f"turbine_{i}_Operating state_{j}" for i in turbineIds for j in operating_mode_list])
    input_cols_wind_task.extend(
        [f"turbine_{i}_Curtailment mode_{j}" for i in turbineIds for j in curtailment_mode_list])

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

    # ------------------------------------------------------------------------------------------------------------------
    # --- ML MODEL TRAINING: WIND TASK ---------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    def train_model(model_name, settings, input_cols, output_cols, df_train, df_val, df_test):

        # INITIALIZE OR LOAD MODEL
        utils.make_sure_dir_exists("OUTPUT/" + model_name)
        model_dir = f"MODELS/model_{model_name}.pkl"
        model = MLPModel(input_cols=input_cols,
                         output_cols=output_cols,
                         hidden_dims=settings['hidden_dims'],
                         lr=settings['lr'],
                         epochs=settings['epochs'],
                         batch_size=settings['batch_size'],
                         residual=settings['residual'],
                         norm_type=settings['norm_type'],
                         ensemble_n=settings['ensemble_n'],
                         use_masking=settings['use_masking'],
                         post_hoc_early_stopping=settings['post_hoc_early_stopping'],
                         model_name=model_name)
        if settings['load_trained_model']:
            model = MLPModel.load(model_dir)

        # TRAIN, VALIDATE, AND SAVE MODEL
        model.train(df_train, df_val)  # df_val used for MLP validation after each epoch
        if len(df_val) > 0:
            mse, _ = model.validate(df_val)
            print(f"\nValidation MSE: {mse:.5f} || model saved as {model_dir}.")
        model.save(model_dir)
        print(f"Model saved as {model_dir}.")

        # SANITY CHECK PLOT FROM TEST SET
        if plot_preds_targets_testset:
            preds_test = model.predict(df_test)
            aux.plot_preds_targets(preds_test, df_test, output_cols, savepath=f'OUTPUT/{model_name}/')

        return model

    wind_model = train_model(wm_settings['model_name'], wm_settings, input_cols_wind_task, output_cols_wind_task,
                             df_train, df_val, df_test)

    # ------------------------------------------------------------------------------------------------------------------
    # --- POPULATE DFS WITH WIND PREDICTIONS ---------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    # ADD MODEL PREDICTIONS TO DATA SETS
    preds_test = wind_model.predict(df_test)
    pred_cols = [f"PRED_" + col for col in output_cols_wind_task]
    pred_df = pd.DataFrame(preds_test, index=df_test.index, columns=pred_cols)
    df_test_incl_preds = pd.concat([df_test, pred_df], axis=1)

    if len(df_val) > 0:
        preds_val = wind_model.predict(df_val)
        pred_cols = [f"PRED_" + col for col in output_cols_wind_task]
        pred_df = pd.DataFrame(preds_val, index=df_val.index, columns=pred_cols)
        df_val_incl_preds = pd.concat([df_val, pred_df], axis=1)
    else:
        df_val_incl_preds = df_val.copy()
        for col in output_cols_wind_task:
            df_val_incl_preds[f"PRED_{col}"] = np.nan

    preds_train = wind_model.predict(df_train)
    pred_cols = [f"PRED_" + col for col in output_cols_wind_task]
    pred_df = pd.DataFrame(preds_train, index=df_train.index, columns=pred_cols)
    df_train_incl_preds = pd.concat([df_train, pred_df], axis=1)

    # EXTEND: POWER CURVE OUT (did not improve perfomance in test, leaving it out)
    if include_power_curve_out:
        ws_cols = [f"PRED_turbine_{i}_Wind speed" for i in
                   turbineIds]  # including turbine-measured ws would not be useful
        pcurve = pd.read_csv('data/scada_pcurve_000.csv', names=["ws", "power"], header=None)
        x = pcurve["ws"].to_numpy(dtype=float)
        y = pcurve["power"].to_numpy(dtype=float)
        xmin, xmax = x[0], x[-1]
        # DF TRAIN
        for col in ws_cols:
            newcol = f"{col}_dsPWR"
            v = df_train_incl_preds[col].to_numpy(dtype=float)
            v = v * scaling_factors['turbine_000_Wind speed']
            m = ~np.isnan(v)
            v_clipped = np.clip(v[m], xmin, xmax)
            z = np.interp(v_clipped, x, y)
            z = z / scaling_factors['turbine_000_Power']
            result = np.full(len(df_train_incl_preds), np.nan)
            result[m] = z
            df_train_incl_preds[newcol] = result
        # DF VAL
        for col in ws_cols:
            newcol = f"{col}_dsPWR"
            v = df_val_incl_preds[col].to_numpy(dtype=float)
            v = v * scaling_factors['turbine_000_Wind speed']
            m = ~np.isnan(v)
            v_clipped = np.clip(v[m], xmin, xmax)
            z = np.interp(v_clipped, x, y)
            z = z / scaling_factors['turbine_000_Power']
            result = np.full(len(df_val_incl_preds), np.nan)
            result[m] = z
            df_val_incl_preds[newcol] = result
        # DF TEST
        for col in ws_cols:
            newcol = f"{col}_dsPWR"
            v = df_test_incl_preds[col].to_numpy(dtype=float)
            v = v * scaling_factors['turbine_000_Wind speed']
            m = ~np.isnan(v)
            v_clipped = np.clip(v[m], xmin, xmax)
            z = np.interp(v_clipped, x, y)
            z = z / scaling_factors['turbine_000_Power']
            result = np.full(len(df_test_incl_preds), np.nan)
            result[m] = z
            df_test_incl_preds[newcol] = result

    # ------------------------------------------------------------------------------------------------------------------
    # --- INPUT COLUMN SETS (POWER TASK) -------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    # INPUT COLS
    input_cols_power_task = (IFS_group * pwr_inputs['IFS']
                             + OWM_group * pwr_inputs['OWM']
                             + OWMHF_group * pwr_inputs['OWMHF']
                             + MET_group * pwr_inputs['MET']
                             + METHF_group * pwr_inputs['METHF']
                             + SCADATS_group * pwr_inputs['SCADATS']
                             + TIME_group * pwr_inputs['TIME'])
    if not include_time_shifts:
        input_cols_power_task = [col for col in input_cols_power_task if not "_shift" in col]

    input_cols_power_task.extend([f"turbine_{i}_Operating state_{j}"
                                  for i in turbineIds
                                  for j in operating_mode_list])
    input_cols_power_task.extend([f"turbine_{i}_Curtailment mode_{j}"
                                  for i in turbineIds
                                  for j in curtailment_mode_list])
    # input_cols_power_task.extend([f"PRED_turbine_{i}_Wind speed_dsPWR" for i in turbineIds])
    input_cols_power_task.extend([
        "PRED_turbine_AVG_Wind speed",
        "PRED_turbine_AVG_Wind speed, Standard deviation",
        "PRED_turbine_AVG_Wind direction_sin",
        "PRED_turbine_AVG_Wind direction_cos",
    ])
    input_cols_power_task.extend([f"PRED_turbine_{i}_Wind speed" for i in turbineIds])
    input_cols_power_task.extend([f"PRED_turbine_{i}_Wind direction_sin" for i in turbineIds])
    input_cols_power_task.extend([f"PRED_turbine_{i}_Wind direction_cos" for i in turbineIds])

    # OUTPUT COLS
    output_cols_power_task = ([f"turbine_{i}_Power" for i in turbineIds])

    # ------------------------------------------------------------------------------------------------------------------
    # --- ML MODEL TRAINING: POWER TASK --------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    power_model = train_model(pm_settings['model_name'], pm_settings, input_cols_power_task, output_cols_power_task,
                              df_train_incl_preds, df_val_incl_preds, df_test_incl_preds)

    # ------------------------------------------------------------------------------------------------------------------
    # --- ML MODEL TESTING: POWER TASK (RUNNING WIND AND POWER MODEL IN SERIAL) ----------------------------------------
    # ------------------------------------------------------------------------------------------------------------------

    if run_test:

        print("\n" + "=" * 80)
        print("RUNNING TEST SET EVALUATION (WIND + POWER MODELS IN SERIAL)")
        print("=" * 80 + "\n")

        # Step 1: Run wind model on raw test data
        wind_preds_test = wind_model.predict(df_test)
        wind_pred_cols = [f"PRED_{col}" for col in output_cols_wind_task]
        wind_pred_df = pd.DataFrame(wind_preds_test, index=df_test.index, columns=wind_pred_cols)
        df_test_with_wind = pd.concat([df_test, wind_pred_df], axis=1)

        # Step 2: Run power model on test data with wind predictions
        power_preds_test = power_model.predict(df_test_with_wind)

        # Step 3: Compute test metrics
        y_true = df_test_with_wind[output_cols_power_task].values
        if pm_settings['use_masking']:
            valid_mask = ~np.isnan(y_true)
            mse_test = ((power_preds_test[valid_mask] - y_true[valid_mask]) ** 2).mean()
            rmse_test = np.sqrt(mse_test)
            mae_test = np.abs(power_preds_test[valid_mask] - y_true[valid_mask]).mean()
            n_valid = valid_mask.sum()
        else:
            mse_test = ((power_preds_test - y_true) ** 2).mean()
            rmse_test = np.sqrt(mse_test)
            mae_test = np.abs(power_preds_test - y_true).mean()
            n_valid = y_true.size

        print(f"Test Set Results (n={n_valid} valid samples):")
        print(f"  MSE:  {mse_test:.6f}")
        print(f"  RMSE: {rmse_test:.6f}")
        print(f"  MAE:  {mae_test:.6f}")

        # Step 4: Per-turbine metrics
        print("\nPer-turbine RMSE:")
        for i, col in enumerate(output_cols_power_task):
            pred_col = power_preds_test[:, i]
            true_col = y_true[:, i]
            if pm_settings['use_masking']:
                valid = ~np.isnan(true_col)
                if valid.sum() > 0:
                    turbine_rmse = np.sqrt(((pred_col[valid] - true_col[valid]) ** 2).mean())
                else:
                    turbine_rmse = np.nan
            else:
                turbine_rmse = np.sqrt(((pred_col - true_col) ** 2).mean())
            print(f"  {col}: {turbine_rmse:.6f}")

        # Step 5: Optional visualization
        if plot_preds_targets_testset:
            aux.plot_preds_targets(power_preds_test, df_test_with_wind, output_cols_power_task,
                                   savepath=f'OUTPUT/{pm_settings["model_name"]}/test_results/')


if __name__ == '__main__':

    # PATHS
    dataset_train_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train.parquet"
    dataset_test_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test.parquet"
    dataset_train_mask_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train_mask.parquet"
    dataset_test_mask_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test_mask.parquet"
    scaling_factors_dir = "dataset_turbine_power/windfarm_scada_ifs_owm_owmhf_met_methf_2025_scaling_factors.json"

    # FIXED VARIABLES
    turbineIds = [1, 2, 3, 4]
    curtailment_mode_list = [0, 1, 2, 3]
    operating_mode_list = [0, 1, 2, 3]

    # SETTINGS GENERAL
    seed = 11
    merge_train_and_test_sets = True        # for training of production model
    run_test = False                        # use hold-out test set (HOTS) -- only once after each milestone!
    delete_masked_rows = True               # if not deleted will still be masked
    include_time_shifts = True              # provide surrounding forecast time steps (t-1, t-2, t+1, t+2) for t0 pred.
    include_power_curve_out = False         # provide power output expected based on manufacturer-provided power curves
    val_block_size = 3                      # number of consecutive days per validation block (development runs only)
    val_num_blocks = 30                     # number of validation blocks (development runs only)

    wind_inputs = {
        'IFS': True,
        'OWM': True,
        'OWMHF': False,
        'MET': False,
        'METHF': True,  # True
        'TIME': True,
        'SCADATS': False,
    }
    pwr_inputs = {
        'IFS': True,
        'OWM': True,
        'OWMHF': False,
        'MET': False,
        'METHF': True,  # True
        'TIME': True,
        'SCADATS': False,
    }
    plot_preds_targets_testset = False

    # SETTINGS WIND MODEL
    wm_settings = {
        'load_trained_model': False,            # for continued training (shouldn't be necessary)
        'model_name': 'wind_model',             #
        'n_hidden_layers': 2,                   # 2
        'layer_size': 30,                       # 20 / 30
        'lr': 0.0002,                           # 0.0002
        'batch_size': 100,                      # 100
        'residual': True,                       # True
        'norm_type': 'batch',                   # batch
        'epochs': 15,                           # 15
        'ensemble_n': 10,                       # 10
        'use_masking': False,                   # False
        'post_hoc_early_stopping': True,        # True
    }
    wm_settings['hidden_dims'] = [wm_settings['layer_size']] * wm_settings['n_hidden_layers']

    # SETTINGS WIND MODEL
    pm_settings = {
        'load_trained_model': False,            # for continued training (shouldn't be necessary)
        'model_name': 'power_model',            #
        'n_hidden_layers': 2,                   # 2
        'layer_size': 128,                      # 64 / 128
        'lr': 0.0002,                           # 0.0002
        'batch_size': 100,                      # 100
        'residual': True,                       # True
        'norm_type': 'batch',                   # batch
        'epochs': 15,                           # 15
        'ensemble_n': 10,                       # 10
        'use_masking': False,                   # False
        'post_hoc_early_stopping': True,        # True
    }
    pm_settings['hidden_dims'] = [pm_settings['layer_size']] * pm_settings['n_hidden_layers']

    main(seed,
         merge_train_and_test_sets,
         run_test,
         delete_masked_rows,
         include_time_shifts,
         include_power_curve_out,
         val_block_size,
         val_num_blocks,
         wind_inputs,
         pwr_inputs,
         plot_preds_targets_testset,
         wm_settings,
         pm_settings)
