from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import run_power_output_forecast as run


if __name__ == '__main__':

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
    forecast_filename = dtnow.strftime("%Y%m%d%H%M") + "_forecast.csv"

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

    run.main(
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