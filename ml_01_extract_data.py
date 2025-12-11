import xarray as xr
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import os
from tqdm import tqdm  # Progress bar library (pip install tqdm)

# ==========================================
# CONFIGURATION
# ==========================================

# 1. SIM_FILE: The Particle Trajectories (The "Target" movement)
#    - Use "results/continuous_annual_2024.nc" for Synthetic OpenDrift data.
#    - Use your GPS .nc file if you have Real Drifter data.
SIM_FILE = "results/annual_2024_real/continuous_annual_real_2024.nc"

# 2. ENV_FILE: The Wind & Current Data (The "Features")
#    Using the specific real environment file you provided.
#    (Using raw string r"..." to handle Windows backslashes correctly)
ENV_FILE = r"data/annual_2024_real/konkan_environment_real_2024.nc"

# 3. Output CSV
OUTPUT_CSV = "data/ml_training_real_dataset.csv"

# Sampling rate (Skip particles to reduce data size)
PARTICLE_STEP = 5 

print("="*60)
print("PHASE 1: DATA EXTRACTION & MERGING")
print("="*60)
print(f"📍 Trajectories: {SIM_FILE}")
print(f"🌊 Environment:  {ENV_FILE}")
print("="*60)

# Check files
if not os.path.exists(SIM_FILE):
    print(f"❌ Error: Simulation file not found at: {SIM_FILE}")
    exit()
if not os.path.exists(ENV_FILE):
    print(f"❌ Error: Environment file not found at: {ENV_FILE}")
    print("   Please check the path inside 'create_dataset.py'")
    exit()

# 1. Load Environmental Grids (Lookup Table)
print("Loading Environment Grid...")
ds_env = xr.open_dataset(ENV_FILE)

# Prepare Interpolators
print("Building physics interpolators...")

# Helper function to handle 'lat' vs 'latitude' naming differences
def get_variable_values(ds, possible_names):
    for name in possible_names:
        if name in ds:
            return ds[name].values
    return None

# Try to find coordinates
e_time = get_variable_values(ds_env, ['time'])
e_lat = get_variable_values(ds_env, ['lat', 'latitude'])
e_lon = get_variable_values(ds_env, ['lon', 'longitude'])

if e_time is None or e_lat is None or e_lon is None:
    print("❌ Error: Could not find standard coordinate names.")
    print(f"   Available variables in file: {list(ds_env.variables.keys())}")
    print("   Looking for: time, lat/latitude, lon/longitude")
    exit()

# Ensure time is float for interpolation
e_time = e_time.astype("float64")

# Create interpolator functions for (Time, Lat, Lon)
# We use try/except to handle cases where variable names might differ (e.g., 'u' vs 'x_wind')
try:
    # Attempting standard OpenDrift variable names
    interp_wind_u = RegularGridInterpolator((e_time, e_lat, e_lon), ds_env.x_wind.values, bounds_error=False, fill_value=0)
    interp_wind_v = RegularGridInterpolator((e_time, e_lat, e_lon), ds_env.y_wind.values, bounds_error=False, fill_value=0)
    interp_curr_u = RegularGridInterpolator((e_time, e_lat, e_lon), ds_env.x_sea_water_velocity.values, bounds_error=False, fill_value=0)
    interp_curr_v = RegularGridInterpolator((e_time, e_lat, e_lon), ds_env.y_sea_water_velocity.values, bounds_error=False, fill_value=0)
except AttributeError as e:
    print(f"❌ Variable Name Error: {e}")
    print("   Your NetCDF file might use different names (e.g., 'u' instead of 'x_wind').")
    print(f"   Available variables: {list(ds_env.variables.keys())}")
    print("   Please check ds_env.data_vars and update the script lines 80-83.")
    exit()

# 2. Load Particle Trajectories
print(f"Loading Particle Trajectories from {SIM_FILE}...")
ds_sim = xr.open_dataset(SIM_FILE)

traj_lon = ds_sim.lon.values
traj_lat = ds_sim.lat.values
traj_time = ds_sim.time.values.astype("float64")
traj_status = ds_sim.status.values  # 0=active

# 3. Create Samples
print("Extracting training samples...")
samples = []
num_particles = traj_lon.shape[0]
num_steps = traj_lon.shape[1]

# Use tqdm for a progress bar
for p in tqdm(range(0, num_particles, PARTICLE_STEP), desc="Processing Particles"):
    for t in range(num_steps - 1):
        # Current State
        curr_lon = traj_lon[p, t]
        curr_lat = traj_lat[p, t]
        curr_time = traj_time[t]
        status = traj_status[p, t]
        
        # Only train on active particles (status == 0) and valid coordinates
        if status != 0 or np.isnan(curr_lon):
            continue
            
        # Target (Next State)
        next_lon = traj_lon[p, t+1]
        next_lat = traj_lat[p, t+1]
        
        if np.isnan(next_lon): 
            continue

        # Lookup Environment at THIS specific point/time
        point = [curr_time, curr_lat, curr_lon]
        
        # Interpolate environment data at the particle's location
        w_u = interp_wind_u(point)[0]
        w_v = interp_wind_v(point)[0]
        c_u = interp_curr_u(point)[0]
        c_v = interp_curr_v(point)[0]
        
        # Calculate Delta (Movement)
        d_lon = next_lon - curr_lon
        d_lat = next_lat - curr_lat
        
        samples.append([
            curr_lon, curr_lat,  # Inputs
            w_u, w_v, c_u, c_v,  # Environmental Forcing
            d_lon, d_lat         # Targets
        ])

# 4. Save
print("Saving Dataset...")
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
cols = ['lon', 'lat', 'wind_u', 'wind_v', 'curr_u', 'curr_v', 'target_d_lon', 'target_d_lat']
df = pd.DataFrame(samples, columns=cols)
df.to_csv(OUTPUT_CSV, index=False)

print(f"✓ Training Data Ready: {OUTPUT_CSV}")
print(f"  Total Samples: {len(df):,}")