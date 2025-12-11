import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import timedelta
import joblib
import os
import xarray as xr 

# OpenDrift Imports
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.plastdrift import PlastDrift

# AI Imports
from tensorflow import keras

# ==========================================
# CONFIGURATION
# ==========================================
# Paths
MODEL_PATH = "models/konkan_lstm_model.keras"
SCALER_X = "models/scaler_X_lstm.pkl"
SCALER_Y = "models/scaler_y_lstm.pkl"

# Real Data Environment
ENV_FILE = "data/annual_2024_real/konkan_environment_real_2024.nc"
TEMP_NC = "results/temp_physics_validation_real.nc"

# Simulation Settings
DURATION_DAYS = 365 
START_TIME = pd.Timestamp('2024-01-15 12:00') # Start mid-Jan to avoid edge issues

# Ensure results dir exists
os.makedirs("results", exist_ok=True)
os.makedirs("plots", exist_ok=True)

print("="*60)
print("AI vs PHYSICS: REAL DATA VALIDATION (2024)")
print("="*60)

# ==========================================
# 1. RUN PHYSICS SIMULATION (GROUND TRUTH)
# ==========================================
print("\n[1/3] Running Physics Simulation (OpenDrift)...")
o = PlastDrift(loglevel=20)

# Load Environmental Data
if not os.path.exists(ENV_FILE):
    print(f"[ERROR] Missing environment file: {ENV_FILE}")
    exit()

try:
    reader = reader_netCDF_CF_generic.Reader(ENV_FILE)
    o.add_reader(reader)
    print("  ✓ Loaded Real Environment (2024)")
except Exception as e:
    print(f"[ERROR] Error loading environment: {e}")
    exit()

# Seed the 2 Representative Particles
# 1. MUMBAI (Domestic/Bottles)
print("  - Seeding Domestic Waste at Mumbai (19.25N, 72.75E)")
o.seed_elements(lon=72.75, lat=19.25, number=1, 
                time=START_TIME,
                z=0, wind_drift_factor=0.04) 

# 2. MALVAN (Fishing/Nets)
print("  - Seeding Fishing Waste at Malvan (16.05N, 73.40E)")
o.seed_elements(lon=73.40, lat=16.05, number=1, 
                time=START_TIME,
                z=0, wind_drift_factor=0.01)

# CRITICAL: Export environmental variables so we can feed them to the AI
export_vars = ['lon', 'lat', 'x_wind', 'y_wind', 'x_sea_water_velocity', 'y_sea_water_velocity']

print(f"  - Simulating {DURATION_DAYS} days...")
o.run(duration=timedelta(days=DURATION_DAYS), 
      time_step=3600*6, 
      outfile=TEMP_NC,
      export_variables=export_vars)

# Extract Physics Path
print(f"  Reading history from {TEMP_NC}...")
ds = xr.open_dataset(TEMP_NC)

phys_lons = ds.lon.values
phys_lats = ds.lat.values

# Extract Environment (Handle potential variable naming diffs)
try:
    # OpenDrift usually standardizes these names in output
    phys_wind_u = ds.x_wind.values
    phys_wind_v = ds.y_wind.values
    phys_curr_u = ds.x_sea_water_velocity.values
    phys_curr_v = ds.y_sea_water_velocity.values
except AttributeError:
    print("[WARNING] Could not find specific env variables in output. Checking aliases...")
    # Fallback for some OpenDrift versions
    phys_wind_u = ds.wind_x.values if 'wind_x' in ds else np.zeros_like(phys_lons)
    phys_wind_v = ds.wind_y.values if 'wind_y' in ds else np.zeros_like(phys_lons)
    phys_curr_u = ds.ocean_current_x.values if 'ocean_current_x' in ds else np.zeros_like(phys_lons)
    phys_curr_v = ds.ocean_current_y.values if 'ocean_current_y' in ds else np.zeros_like(phys_lons)

ds.close()
print("  ✓ Physics run complete.")

# ==========================================
# 2. RUN AI PREDICTION (SURROGATE)
# ==========================================
print("\n[2/3] Running AI Prediction (LSTM)...")

if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] AI Model not found at {MODEL_PATH}")
    print("Please make sure you have the trained .keras model.")
    exit()

model = keras.models.load_model(MODEL_PATH)
scaler_X = joblib.load(SCALER_X)
scaler_y = joblib.load(SCALER_Y)

ai_paths = []
actual_steps = phys_lons.shape[1] 

# Seeding coordinates matching above
start_coords = [(72.75, 19.25), (73.40, 16.05)] 

for p_idx in range(2): 
    start_lon, start_lat = start_coords[p_idx]
    path = [[start_lon, start_lat]]
    curr_lon, curr_lat = start_lon, start_lat
    
    # Run loop
    for t in range(actual_steps - 1):
        # Extract environmental forcing from Physics file
        # Check for NaNs (Land interaction) and replace with 0
        w_u = phys_wind_u[p_idx, t]
        w_v = phys_wind_v[p_idx, t]
        c_u = phys_curr_u[p_idx, t]
        c_v = phys_curr_v[p_idx, t]

        if np.isnan(w_u): w_u = 0.0
        if np.isnan(w_v): w_v = 0.0
        if np.isnan(c_u): c_u = 0.0
        if np.isnan(c_v): c_v = 0.0

        # Prepare Input [1 sample, 1 timestep, 6 features]
        input_vec = np.array([[curr_lon, curr_lat, w_u, w_v, c_u, c_v]])
        
        # Scale & Predict
        try:
            input_scaled = scaler_X.transform(input_vec)
            input_reshaped = input_scaled.reshape((1, 1, 6))
            pred_scaled = model.predict(input_reshaped, verbose=0)
            pred_delta = scaler_y.inverse_transform(pred_scaled)
            
            d_lon, d_lat = pred_delta[0]
            
            # Update position
            curr_lon += d_lon
            curr_lat += d_lat
            path.append([curr_lon, curr_lat])
            
        except Exception as e:
            print(f"  [Error at step {t}]: {e}")
            break
    
    ai_paths.append(np.array(path))

print("  ✓ AI run complete.")

# ==========================================
# 3. VISUALIZE COMPARISON
# ==========================================
print("\n[3/3] Generating Comparison Plot...")

fig = plt.figure(figsize=(12, 10))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='#dddddd', alpha=1.0)
ax.add_feature(cfeature.OCEAN, facecolor='white')
ax.add_feature(cfeature.COASTLINE, linewidth=1.0)

colors = ['red', 'blue']
labels = ['Mumbai: Domestic', 'Malvan: Fishing']

for i in range(2):
    # --- PLOT PHYSICS ---
    p_lon = phys_lons[i, :]
    p_lat = phys_lats[i, :]
    
    # Filter NaNs
    mask = ~np.isnan(p_lon)
    p_lon = p_lon[mask]
    p_lat = p_lat[mask]
    
    if len(p_lon) > 0:
        ax.plot(p_lon, p_lat, color=colors[i], linewidth=3, alpha=0.6, 
                label=f'Physics (Real): {labels[i]}')
        ax.scatter(p_lon[-1], p_lat[-1], c=colors[i], marker='o', s=50)

    # --- PLOT AI ---
    if i < len(ai_paths):
        # Limit AI path length to match physics duration (handling potential early stops)
        a_lon = ai_paths[i][:, 0]
        a_lat = ai_paths[i][:, 1]
        
        ax.plot(a_lon, a_lat, color=colors[i], linewidth=2, linestyle='--', 
                label=f'AI (Surrogate): {labels[i]}')
        ax.scatter(a_lon[-1], a_lat[-1], c=colors[i], marker='x', s=50)

# Zoom to Konkan region
ax.set_extent([68.5, 75.5, 12.5, 21.5]) 
plt.legend(loc='upper right')
plt.title(f"Sim-to-Real Validation (2024)\nReal Data Physics vs Synthetic-Trained AI")

plt.savefig('plots/ai_validation_real_2024.png', dpi=300, bbox_inches='tight')
print("\n✓ Comparison Plot Saved: plots/ai_validation_real_2024.png")