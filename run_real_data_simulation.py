import pandas as pd
from datetime import timedelta
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.plastdrift import PlastDrift
import os

# ==========================================
# CONFIGURATION
# ==========================================
# Point to the folder where you saved the real Copernicus data
REAL_DATA_FILE = "data/annual_2024_real/konkan_environment_real_2024.nc"
HOTSPOT_FILE = 'data/konkan_hotspots.csv'

# Output directories
RESULTS_DIR = "results/annual_2024_real"
PLOTS_DIR = "plots/annual_2024_real"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("="*60)
print("RUNNING REAL-DATA PLASTIC SIMULATION (COPERNICUS)")
print("="*60)

# Check if environment file exists before starting
if not os.path.exists(REAL_DATA_FILE):
    print(f"[ERROR] Environment file not found: {REAL_DATA_FILE}")
    print("Please run 'download_real_konkan_data.py' first.")
    exit()

# Loop through 12 months
for month in range(1, 13):
    month_str = f"{month:02d}"
    print(f"\n--- Simulating Month: {month_str}/2024 ---")
    
    # 1. Initialize Model
    o = PlastDrift(loglevel=20) # loglevel=20 for INFO, 50 for CRITICAL only
    
    # Optional: Set biofouling config
    try:
        o.set_config('processes:biofouling', True)
        o.set_config('biology:biofouling_rate', 0.05)
    except:
        pass

    # 2. Add Reader (The Single Real Data File)
    try:
        # We use the same file for every month because it contains the full year timeline
        reader_konkan = reader_netCDF_CF_generic.Reader(REAL_DATA_FILE)
        o.add_reader(reader_konkan)
    except Exception as e:
        print(f"[ERROR] Could not load reader for month {month}: {e}")
        continue

    # 3. Seed Particles from Hotspots
    if not os.path.exists(HOTSPOT_FILE):
        print(f"[ERROR] Hotspot file not found: {HOTSPOT_FILE}")
        break

    df = pd.read_csv(HOTSPOT_FILE)
    
    # Release Date: 15th of the current month at 12:00 UTC
    start_time = pd.Timestamp(2024, month, 15, 12, 0)
    
    print(f"   Seeding {len(df)} locations at {start_time}...")

    for _, row in df.iterrows():
        # Differentiate windage: Domestic (0.04) vs Fishing (0.01)
        w_factor = 0.04 if row['type'] == 'domestic' else 0.01
        
        o.seed_elements(
            lon=row['lon'], 
            lat=row['lat'], 
            number=row['particles'],
            time=start_time, 
            radius=2000, 
            z=0, 
            wind_drift_factor=w_factor
        )

    # 4. Run Simulation
    # Duration: 3 days per simulation (as per your previous setup)
    # Time step: 1 hour (3600s)
    outfile = os.path.join(RESULTS_DIR, f"drift_results_real_{month_str}.nc")
    
    # Check if data covers this time range
    if reader_konkan.start_time > start_time or reader_konkan.end_time < start_time:
         print(f"   [WARNING] Time {start_time} is outside data coverage ({reader_konkan.start_time} to {reader_konkan.end_time}). Skipping.")
         continue

    print(f"   Running simulation for 3 days...")
    o.run(duration=timedelta(days=3), time_step=3600, outfile=outfile)
    
    # 5. Generate Plot
    plotfile = os.path.join(PLOTS_DIR, f"traj_real_{month_str}.png")
    try:
        print(f"   Saving plot to {plotfile}")
        # Define corners explicitly to keep map consistent [lon_min, lon_max, lat_min, lat_max]
        o.plot(filename=plotfile, fast=True, buffer=1.0, corners=[68.5, 75.5, 12.5, 21.5])
    except Exception as e:
        print(f"   [WARNING] Plotting failed: {e}")
        pass
    
print("\n✓ Real Data Annual Simulation Complete.")