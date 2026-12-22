# Import base libraries
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Import repo modules
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from src.utils.data_loader import DataLoader
from src.simulation import WaterBalanceModel

# Instantiate the data loader
loader = DataLoader()

# define location of input data
obj_func_dir        = REPO_ROOT / "data" / "obj_func"
system_dir          = REPO_ROOT / "data" / "system"
flow_dir            = REPO_ROOT / "data" / "flows"
weather_dir         = REPO_ROOT / "data" / "weather" / "daily"
monthly_weather_dir = REPO_ROOT / "data" / "weather" / "monthly"

# Load static parameter files using DataLoader methods
date_df             = loader.load_dates(obj_func_dir, "dates.csv")
params_dict         = loader.load_flat_parameters(system_dir, "parameters.csv")
bathymetry_df       = loader.load_stage_storage_area(system_dir, "stage_storage_area.csv")
profiles_dict       = loader.load_monthly_profiles(system_dir, "monthly_profiles.csv")
env_flows_dict      = loader.load_env_flows(system_dir, "reservoir_env_flows.csv")
hydro_types_dict    = loader.load_hydro_types(system_dir, "hydro_types_MG.csv")
tait_bf3_dict       = loader.load_hydro_types(system_dir, "tait_bf3_table.csv")
lid_bf3_dict        = loader.load_hydro_types(system_dir, "lid_bf3_table.csv")
lag_bf3_dict        = loader.load_hydro_types(system_dir, "lag_bf3_table.csv")
maj_bf3_dict        = loader.load_hydro_types(system_dir, "maj_bf3_table.csv")

# read scenario data
flow_df = loader.load_daily_timeseries(obj_func_dir, f"flow.csv", date_df, 
                                        cols=["year", "month", "day", "newell", "bigtrees", "tait", "liddel", "laguna", "majors", "bigtrees_nat"])
weather_df = loader.load_daily_timeseries(obj_func_dir, f"weather.csv", date_df,
                                            cols=["year", "month", "day", "precip_mm", "evap_mm"])
indicator_df = loader.load_monthly_data(obj_func_dir, f"indicator.csv", date_df,
                                        cols=["month", "year", "SRI_12"], offset=1)
demand_df = loader.load_monthly_data(obj_func_dir, f"demand.csv", date_df)

# Define policy parameters
policy_params = [1950,1850,1500,920,624] # sample optimization results
# policy_params = [0,0,0,0,0] # turn curtailment off

# Instantiate Model
model = WaterBalanceModel(params_dict=params_dict,
                          profiles_dict=profiles_dict,
                          bathymetry_df=bathymetry_df, 
                          env_flows_dict=env_flows_dict,
                          hydro_types_dict=hydro_types_dict,
                          tait_bf3_dict=tait_bf3_dict,
                          lid_bf3_dict=lid_bf3_dict,
                          lag_bf3_dict=lag_bf3_dict,
                          maj_bf3_dict=maj_bf3_dict,
                          date_df=date_df,
                          flow_df=flow_df,
                          weather_df=weather_df,
                          drought_indicator=indicator_df["SRI_12"].values,
                          demand=demand_df)

# Run simulation
results_df = model.run_simulation(policy_parameters=policy_params, results="demand")

# save results
results_df.to_csv(REPO_ROOT / "results" / f"test_run_results.csv")