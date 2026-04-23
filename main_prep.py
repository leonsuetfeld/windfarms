import join_datasets as join
import extend_dataset as extend
import prep_dataset_power_output_task as prep
import train_power_output_models as train


if __name__ == '__main__':

    """
    Expected:
    - SCADA dataset with:
        - the following columns: 
            'deviceType', 'deviceId', 'signalId', 'signalName', 'timestamp', 'value', 'signalUnit'
        - the following signalNames:
            Wind speed, Wind direction, Power, Curtailment mode, Operating state, Ambient temperature,
            Operating Time, Time-based System Avail.
    - Weather datasets:
        - ECMWF IFS Archive Data; columns:
            location_id,time,wind_speed_100m,wind_direction_100m,precipitation,temperature_2m,snowfall,
            relative_humidity_2m,rain,surface_pressure
        - MET Re-Analysis; columns:
            TIME,AGE,wind_speed_10m,wind_direction_10m,air_temperature_2m,relative_humidity_2m,precipitation_amount
        - MET Historic Forecast; columns:
            TIME,WS80,WD80,TEMP80,RH80,WS120,WD120,TEMP120,RH120,WS_HUB,WD_HUB,TEMP_HUB,TKE_HUB,TI_HUB,ABL_H,RAINFALL,
            SNOWFALL,SWDN,WS10,WD10,WSG10,AGE
        - Open Weather Maps Archive Data; columns:
            dt,dt_iso,timezone,city_name,lat,lon,temp,temp_min,temp_max,pressure,sea_level,grnd_level,humidity,
            wind_speed,wind_deg,wind_gust,rain_1h,rain_3h,snow_1h,snow_3h
        - Open Weather Maps Historic Forecast; columns:
            forecast dt unixtime,forecast dt iso,slice dt unixtime,slice dt iso,lat,lon,temperature,dew_point,pressure,
            ground_pressure,humidity,clouds,wind_speed,wind_deg,rain,snow,ice,fr_rain,convective,snow_depth,accumulated,
            hours,rate,probability
    Note that not all of the above columns are actually used by the models.
    """

    # PATHS
    dataset_scada = 'data/scada_dataset_2020-2025_UTC.parquet'
    weather_dataset_ifs = 'data/ecmwf_ifs_archive_2020-2025_UTC.csv'
    weather_dataset_owm = 'data/owm_archive_2020-2025_UTC.csv'
    weather_dataset_owm_hf = 'data/owm_historicforecasts_2020-2025a_UTC.csv'
    weather_dataset_met = 'data/met_re-analysis_windfarm_2020-01-01_to_2025-12-31.csv'
    weather_dataset_met_hf = 'data/met_past_forecast_windfarm_2020-01-01_to_2025-12-31.csv'
    dataset_dir = 'data/windfarm_scada_ifs_owm_owmhf_met_methf_2025.parquet'
    dataset_extended_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_ext.parquet"
    dataset_scada_standalone_dir = 'data/windfarm_scada_2025.parquet'  # needed only for meters_losses.py
    dataset_train_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train.parquet"
    dataset_test_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test.parquet"
    dataset_train_mask_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_train_mask.parquet"
    dataset_test_mask_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_test_mask.parquet"
    scaling_factors_dir = "data/windfarm_scada_ifs_owm_owmhf_met_methf_2025_scaling_factors.json"

    # GENERAL SETTINGS
    seed = 11
    time_start_utc = "2020-01-01 00:00:00"
    time_end_utc = "2025-12-31 00:00:00"
    scada_wd_correction = True
    save_scada_standalone = True
    merge_train_and_test_sets = True        # for training of production model
    run_test = False                        # use hold-out test set (HOTS) -- only once after each milestone!
    delete_masked_rows = True               # if not deleted will still be masked
    include_time_shifts = True              # provide surrounding forecast time steps (t-1, t-2, t+1, t+2) for t0 pred.
    include_power_curve_out = False         # provide power output expected based on manufacturer-provided power curves
    val_block_size = 3                      # number of consecutive days per validation block (development runs only)
    val_num_blocks = 30                     # number of validation blocks (development runs only)
    turbineIds = [1, 2, 3, 4]
    meterIds = [111, 222, 333]
    curtailment_mode_list = [0, 1, 2, 3]
    operating_mode_list = [0, 1, 2, 3]
    time_shifts = [-2, -1, 1, 2]
    plot_preds_targets_testset = False

    # SETTINGS WIND MODEL
    wind_inputs = {
        'IFS': True,
        'OWM': True,
        'OWMHF': False,
        'MET': False,
        'METHF': True,
        'TIME': True,
        'SCADATS': False,
    }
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
    pwr_inputs = {
        'IFS': True,
        'OWM': True,
        'OWMHF': False,
        'MET': False,
        'METHF': True,
        'TIME': True,
        'SCADATS': False,
    }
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

    # RUN ALL FUNCTIONS
    join.main(
        time_start_utc,
        time_end_utc,
        dataset_scada,
        weather_dataset_ifs,
        weather_dataset_owm,
        weather_dataset_owm_hf,
        weather_dataset_met,
        weather_dataset_met_hf,
        dataset_dir,
        dataset_scada_standalone_dir,
        scada_wd_correction,
        save_scada_standalone
    )

    extend.main(
        dataset_dir,
        dataset_extended_dir,
        turbineIds,
        meterIds
    )

    prep.main(
        dataset_extended_dir,
        dataset_train_dir,
        dataset_test_dir,
        dataset_train_mask_dir,
        dataset_test_mask_dir,
        scaling_factors_dir,
        turbineIds,
        meterIds,
        time_shifts
    )

    train.main(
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
    )