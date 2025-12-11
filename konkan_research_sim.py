import pandas as pd
import numpy as np
from datetime import timedelta
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.plastdrift import PlastDrift
import os

# ==========================================
# 1. INITIALIZE RESEARCH MODEL
# ==========================================
print("Initializing Konkan Plastic Model...")
o = PlastDrift(loglevel=20)

# ATTEMPT TO ENABLE BIOFOULING (SAFE MODE)
try:
    if hasattr(o, '_config') and 'processes:biofouling' in o._config:
        o.set_config('processes:biofouling', True) 
        o.set_config('biology:biofouling_rate', 0.05)
        print("✓ Biofouling (Algae Growth) ENABLED.")
    else:
        # Try setting it blindly, catch error if key doesn't exist
        o.set_config('processes:biofouling', True)
        print("✓ Biofouling ENABLED.")
except Exception as e:
    print(f"! Biofouling config skipped ({e}). Using standard drift physics.")

# ==========================================
# 2. LOAD ENVIRONMENTAL DATA
# ==========================================
try:
    curr_file = 'data/konkan_currents.nc'
    wind_file = 'data/konkan_wind.nc'
    
    if os.path.exists(curr_file) and os.path.exists(wind_file):
        print(f"Loading readers from data/ folder...")
        reader_current = reader_netCDF_CF_generic.Reader(curr_file)
        reader_wind = reader_netCDF_CF_generic.Reader(wind_file)
        o.add_reader([reader_current, reader_wind])
        print("✓ Loaded local environmental data")
    else:
        print("! Local NetCDF files not found. Using constant fallback values.")
        o.set_config('environment:fallback:x_wind', 4)
        o.set_config('environment:fallback:y_wind', 2)
        o.set_config('environment:fallback:x_sea_water_velocity', 0)
        o.set_config('environment:fallback:y_sea_water_velocity', -0.3)
except Exception as e:
    print(f"Error loading readers: {e}")

# ==========================================
# 3. LOAD HOTSPOTS & SEED PARTICLES
# ==========================================
hotspot_file = 'data/konkan_hotspots.csv'
if not os.path.exists(hotspot_file):
    raise FileNotFoundError("Run 'create_konkan_hotspots.py' first!")

df = pd.read_csv(hotspot_file)
start_time = pd.Timestamp('2025-05-07 12:00:00') 

print(f"\nSeeding particles from {len(df)} locations...")

for index, row in df.iterrows():
    # Differentiate Physics based on Waste Type using 'wind_drift_factor'
    # This is the most robust way to simulate buoyancy differences in OpenDrift
    
    if row['type'] == 'domestic':
        # Domestic: Bottles/Styrofoam
        # Physics: High buoyancy, sits high in water -> Higher wind effect
        o.seed_elements(lon=row['lon'], lat=row['lat'], number=row['particles'],
                        time=start_time,
                        radius=1000, 
                        z=0,
                        wind_drift_factor=0.04) # 4% windage (Very buoyant)
                        
    elif row['type'] == 'fishing':
        # Fishing: Nets/Heavy Gear
        # Physics: Low buoyancy, awash/submerged -> Lower wind effect
        o.seed_elements(lon=row['lon'], lat=row['lat'], number=row['particles'],
                        time=start_time,
                        radius=500, 
                        z=0,
                        wind_drift_factor=0.01) # 1% windage (Mostly current driven)

print(f"✓ Seeded {df['particles'].sum()} particles.")

# ==========================================
# 4. RUN SIMULATION
# ==========================================
duration_days = 5
print(f"\nRunning simulation for {duration_days} days...")

output_file = 'results/konkan_biofouling_research.nc'
os.makedirs('results', exist_ok=True)

o.run(duration=timedelta(days=duration_days),
      time_step=3600, 
      outfile=output_file)

print(f"\nSimulation Complete. Saved to {output_file}")

# ==========================================
# 5. VISUALIZE RESULTS
# ==========================================
print("Generating plots...")

# Plot 1: Trajectory Map
try:
    plot_file = 'plots/konkan_research_trajectory.png'
    os.makedirs('plots', exist_ok=True)
    o.plot(filename=plot_file, fast=True, buffer=0.1) 
    print(f"✓ Generated trajectory plot: {plot_file}")
except Exception as e:
    print(f"Error plotting trajectory: {e}")

# Plot 2: Vertical Distribution (Depth)
try:
    depth_file = 'plots/konkan_vertical_depth.png'
    o.plot_property('z', filename=depth_file)
    print(f"✓ Generated depth plot: {depth_file}")
except Exception as e:
    print(f"Note: Depth plot skipped ({e})")

print("\nResearch Run Finished.")