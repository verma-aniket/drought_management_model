# Import base libraries
import numpy as np
import pandas as pd
import time

# Import repo custom libraries
from src.utils.data_loader import DataLoader
from src.utils import config
from src.simulation_validation import WaterBalanceModel

# --- Step 1. Read Input Data ---
print("🧪 Initializing Water Balance Model Quick Test...")

# Instantiate data loader pipeline
loader = DataLoader()

# Load in the input data files
date_df          = loader.load_dates(loader.test_dir, loader.test_date_file)
weather_df       = loader.load_daily_timeseries(loader.test_dir, loader.test_weather_file, date_df) # cols=["precip_mm", "evap_mm"]
flow_df          = loader.load_daily_timeseries(loader.test_dir, loader.test_flow_file, date_df) # cols=["newell","bigtrees","tait","liddel","laguna","majors"]
demand_df        = loader.load_monthly_data(loader.test_dir, loader.test_demand_file, date_df)
params_dict      = loader.load_flat_parameters(loader.test_dir, loader.test_parameters_file)
bathymetry_df    = loader.load_stage_storage_area(loader.test_dir, loader.test_bathymetry_file)
profiles_dict    = loader.load_monthly_profiles(loader.test_dir, loader.test_profiles_file)
hydro_types_dict = loader.load_hydro_types(loader.test_dir, loader.test_hydro_types_file)
env_flows_dict   = loader.load_env_flows(loader.test_dir, loader.test_env_flows_file)
spi_params = loader.load_indicator_params(loader.test_dir, loader.test_spi_file, cols=['a', 'scale', 'q'])

# --- Step 4. Instantiate Model Instance
print("🏗️ Instantiating WaterBalanceModel...")
model = WaterBalanceModel(
    params_dict=params_dict, 
    profiles_dict=profiles_dict,
    hydro_types_dict=hydro_types_dict, 
    bathymetry_df=bathymetry_df, 
    env_flows_dict=env_flows_dict,
    date_df=date_df, 
    flow_df=flow_df, 
    weather_df=weather_df, 
    demand_df=demand_df,
)

# --- Step 5. Execute Simulation ---
print("🏃 Running water resources systems model simulation...")
start = time.perf_counter()
results_df = model.run_simulation()
stop = time.perf_counter()
duration = stop - start

# --- Step 6. Summary Results Display ---
print("\n📊 --- Simulation Key Values ---")
print(f"Total Simulation Days Processed: {len(results_df)}")
print(f"Final Newell Bucket Storage: {results_df['V_newell'].iloc[-1]:.2f} MG")
print(f"Final Felton Bucket Storage: {results_df['V_felton'].iloc[-1]:.2f} MG")
print(f"Total Cumulative Urban Shortfalls: {results_df['unmet_urban_demand'].sum():.2f} MG")
print(f"Execution time: {duration:.6f} seconds")
print("🎉 Test execution complete!")

# # Optionally, save results to csv
# results_df.to_csv(config.RESULTS_DIR / "test_results.csv", index=True, sep=',')

# End of Script