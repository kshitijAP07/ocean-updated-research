import pandas as pd
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.plastdrift import PlastDrift
import os

# ==========================================
# CONFIGURATION
# ==========================================
# Point to the REAL DATA file you downloaded
ENV_FILE = "data/annual_2024_real/konkan_environment_real_2024.nc"
HOTSPOT_FILE = 'data/konkan_hotspots.csv'

# Output setup
OUTPUT_DIR = "results/annual_2024_real"
PLOTS_DIR = "plots/annual_2024_real"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "continuous_annual_real_2024.nc")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("="*60)
print("STARTING CONTINUOUS ANNUAL SIMULATION (REAL DATA 2024)")
print("="*60)

# 1. Initialize Model
o = PlastDrift(loglevel=20) # 20 = INFO

# Enable Biofouling
try:
    o.set_config('processes:biofouling', True) 
    o.set_config('biology:biofouling_rate', 0.05)
    print("✓ Biofouling Enabled")
except:
    print("! Biofouling skipped (config key missing). Using standard drift.")

# 2. Load Environment (Single Real Data File)
if not os.path.exists(ENV_FILE):
    print(f"[ERROR] Missing environment file: {ENV_FILE}")
    print("Please run 'download_real_konkan_data.py' first!")
    exit()

try:
    print(f"Loading environment from: {ENV_FILE}")
    reader = reader_netCDF_CF_generic.Reader(ENV_FILE)
    o.add_reader(reader)
    print("✓ Environment loaded successfully.")
except Exception as e:
    print(f"[ERROR] Reader Error: {e}")
    exit()

# 3. Continuous Seeding Strategy
if not os.path.exists(HOTSPOT_FILE):
    print(f"[ERROR] Missing {HOTSPOT_FILE}. Please ensure hotspot CSV exists.")
    exit()

df_spots = pd.read_csv(HOTSPOT_FILE)

# Seed every 15 days to create a continuous stream
# From Jan 15 to Dec 15
seed_dates = pd.date_range(start='2024-01-15', end='2024-12-15', freq='15D')

print(f"Seeding schedule: {len(seed_dates)} release events (Every 15 days)")

for seed_time in seed_dates:
    for _, row in df_spots.iterrows():
        # Reduce particle count per seed to keep total manageable
        # Real runs can get heavy, so we take 5% of the count per event
        count = max(1, int(row['particles'] * 0.05)) 
        
        # Domestic (0.04) vs Fishing (0.01)
        w_factor = 0.04 if row['type'] == 'domestic' else 0.01
        
        o.seed_elements(
            lon=row['lon'], 
            lat=row['lat'], 
            number=count,
            time=seed_time, 
            radius=1000, 
            z=0, 
            wind_drift_factor=w_factor
        )

# 4. Run the Simulation
print(f"Running simulation for full year 2024...")
print("This may take a few minutes depending on your CPU...")

# Using 3-hour steps (3600*3) - A balance between speed and coastal accuracy
# (6 hours might be too coarse for detailed coastal trapping analysis)
o.run(end_time=pd.Timestamp('2024-12-31'), 
      time_step=3600*3, 
      outfile=OUTPUT_FILE)

print(f"\n✓ Simulation Saved: {OUTPUT_FILE}")

# 5. Generate Trajectory Plot
plot_file = os.path.join(PLOTS_DIR, "annual_continuous_trajectory_real.png")
try:
    print(f"Generating plot: {plot_file}")
    # Explicit corners for Konkan coast
    o.plot(filename=plot_file, fast=True, buffer=1.0, corners=[68.5, 75.5, 12.5, 21.5])
    print("✓ Plot saved.")
except Exception as e:
    print(f"Plotting failed: {e}")