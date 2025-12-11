import pandas as pd
import numpy as np
from datetime import timedelta
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.plastdrift import PlastDrift
import os
import cmocean
import warnings

# ==========================================
# 0. SETUP & WARNING SUPPRESSION
# ==========================================
warnings.filterwarnings("ignore", category=RuntimeWarning, module="opendrift.models.physics_methods")

# ==========================================
# 1. CONFIGURATION
# ==========================================
ENV_FILE = "data/annual_2024_real/konkan_environment_real_2024.nc"
HOTSPOT_FILE = 'data/konkan_hotspots.csv'
OUTPUT_DIR = 'plots/seasonal_real_30days'  # New folder for long runs

# Updated Seasonal Start Dates
SEASONS = [
    {"name": "winter",       "start": "2024-01-15 12:00", "desc": "Offshore Drift (Land Breeze)"},
    {"name": "summer",       "start": "2024-05-01 12:00", "desc": "Pre-Monsoon Accumulation"}, # Started earlier to capture May heat
    {"name": "monsoon",      "start": "2024-07-01 12:00", "desc": "High Intensity Beaching"},
    {"name": "post_monsoon", "start": "2024-11-01 12:00", "desc": "Northward Current Reversal"},
]

# ==========================================
# 2. HELPER: RUN ONE SEASON
# ==========================================
def run_season(season_config):
    season = season_config['name']
    desc = season_config['desc']
    start_time = pd.Timestamp(season_config['start'])
    
    print("\n" + "="*60)
    print(f"SEASON: {season.upper()} (30-Day Run)")
    print(f"Start: {start_time}")
    print("="*60)

    # 1. Init Model
    o = PlastDrift(loglevel=20)
    
    # Enable Biofouling
    try:
        o.set_config('processes:biofouling', True) 
        o.set_config('biology:biofouling_rate', 0.05)
    except:
        pass

    # 2. Load Real Data
    if not os.path.exists(ENV_FILE):
        print(f"[ERROR] Missing: {ENV_FILE}")
        return
    
    try:
        reader = reader_netCDF_CF_generic.Reader(ENV_FILE)
        o.add_reader(reader)
    except Exception as e:
        print(f"[ERROR] Reader failed: {e}")
        return

    # 3. Seed Particles
    if not os.path.exists(HOTSPOT_FILE):
        print(f"[ERROR] Missing hotspots file.")
        return

    df_spots = pd.read_csv(HOTSPOT_FILE)
    
    for _, row in df_spots.iterrows():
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

    # 4. Run Physics (INCREASED TO 30 DAYS)
    print(f"Running 30-day simulation...")
    
    # Check if data exists for the full 30 days
    end_time = start_time + timedelta(days=30)
    if end_time > reader.end_time:
        print(f"[WARNING] Data ends at {reader.end_time}. Simulation might be cut short.")

    # Using 2-hour time steps to keep simulation speed reasonable
    o.run(duration=timedelta(days=30), time_step=3600*2)

    # 5. Generate Outputs
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # A. Static Plot (Enlarged)
    plot_file = f"{OUTPUT_DIR}/trajectory_{season}_30d.png"
    try:
        o.plot(filename=plot_file, fast=True, buffer=1.0, 
               corners=[68.5, 75.5, 12.5, 21.5]) 
        print(f"  - Map saved: {plot_file}")
    except Exception as e:
        print(f"  ! Plot failed: {e}")

    # B. Animation (Optional - might be large)
    # anim_file = f"{OUTPUT_DIR}/animation_{season}_30d.mp4"
    # try:
    #    o.animation(filename=anim_file, background=['x_wind', 'y_wind'], 
    #                cmap=cmocean.cm.speed, bgalpha=0.5, corners=[68.5, 75.5, 12.5, 21.5])
    #    print(f"  - Animation saved: {anim_file}")
    # except:
    #    pass

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Starting Long-Duration Seasonal Analysis...")
    if os.path.exists(ENV_FILE):
        for s in SEASONS:
            run_season(s)
    else:
        print("Real data file missing.")