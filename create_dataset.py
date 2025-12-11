import xarray as xr
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import os
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
SIM_FILE = "results/annual_2024_real/continuous_annual_real_2024.nc"
ENV_FILE = r"data/annual_2024_real/konkan_environment_real_2024.nc"
OUTPUT_CSV = "data/ml_training_real_dataset.csv"

# Sampling: Use every Nth particle to reduce dataset size
PARTICLE_STEP = 5

print("="*60)
print("PHASE 1: DATA EXTRACTION & MERGING (CORRECTED)")
print("="*60)

# ==========================================
# 1. LOAD ENVIRONMENT GRID
# ==========================================
print("Loading Environment Grid...")
ds_env = xr.open_dataset(ENV_FILE)

# Get coordinates
e_time = ds_env.time.values.astype("float64")
e_lat = ds_env.latitude.values if 'latitude' in ds_env else ds_env.lat.values
e_lon = ds_env.longitude.values if 'longitude' in ds_env else ds_env.lon.values

print(f"  Time range: {len(e_time)} steps")
print(f"  Spatial grid: {len(e_lat)} × {len(e_lon)}")

# Build interpolators
print("Building interpolators...")
interp_wind_u = RegularGridInterpolator(
    (e_time, e_lat, e_lon), 
    ds_env.x_wind.values, 
    bounds_error=False, 
    fill_value=0
)
interp_wind_v = RegularGridInterpolator(
    (e_time, e_lat, e_lon), 
    ds_env.y_wind.values, 
    bounds_error=False, 
    fill_value=0
)
interp_curr_u = RegularGridInterpolator(
    (e_time, e_lat, e_lon), 
    ds_env.x_sea_water_velocity.values, 
    bounds_error=False, 
    fill_value=0
)
interp_curr_v = RegularGridInterpolator(
    (e_time, e_lat, e_lon), 
    ds_env.y_sea_water_velocity.values, 
    bounds_error=False, 
    fill_value=0
)

# ==========================================
# 2. LOAD TRAJECTORIES
# ==========================================
print(f"Loading Particle Trajectories from {SIM_FILE}...")
ds_sim = xr.open_dataset(SIM_FILE)

traj_lon = ds_sim.lon.values
traj_lat = ds_sim.lat.values
traj_time = ds_sim.time.values.astype("float64")
traj_status = ds_sim.status.values

num_particles = traj_lon.shape[0]
num_steps = traj_lon.shape[1]

print(f"  Particles: {num_particles:,}")
print(f"  Timesteps: {num_steps}")
print(f"  Sampling every {PARTICLE_STEP}th particle")

# ==========================================
# 3. EXTRACT WITH CRITICAL FIXES
# ==========================================
print("Extracting training samples...")

samples = []
particles_used = list(range(0, num_particles, PARTICLE_STEP))

for p in tqdm(particles_used, desc="Processing Particles"):
    for t in range(num_steps - 1):
        # Current state
        curr_lon = traj_lon[p, t]
        curr_lat = traj_lat[p, t]
        curr_time = traj_time[t]
        status = traj_status[p, t]
        
        # Next state
        next_lon = traj_lon[p, t+1]
        next_lat = traj_lat[p, t+1]
        
        # Skip invalid data
        if status != 0:  # Not active
            continue
        if np.isnan(curr_lon) or np.isnan(next_lon):
            continue
        
        # Calculate movement
        d_lon = next_lon - curr_lon
        d_lat = next_lat - curr_lat
        movement = np.sqrt(d_lon**2 + d_lat**2)
        
        # ✅ FIX 1: Filter stationary particles
        if movement < 1e-6:  # Less than ~0.1 meters
            continue
        
        # Lookup environment
        point = [curr_time, curr_lat, curr_lon]
        
        try:
            w_u = float(interp_wind_u(point))
            w_v = float(interp_wind_v(point))
            c_u = float(interp_curr_u(point))
            c_v = float(interp_curr_v(point))
        except:
            # Interpolation failed (out of bounds)
            continue
        
        # Skip if currents are missing (shouldn't happen with your download, but safety check)
        if np.isnan(c_u) or np.isnan(c_v):
            print(f"  ⚠️ Warning: Missing currents at t={t}, p={p}")
            continue
        
        # ✅ FIX 2: Add trajectory_id and time
        samples.append([
            p,              # trajectory_id (CRITICAL!)
            curr_time,      # time (for sorting)
            curr_lon, curr_lat,
            w_u, w_v, 
            c_u, c_v,
            d_lon, d_lat
        ])

# ==========================================
# 4. CREATE DATAFRAME WITH PROPER COLUMNS
# ==========================================
print("Creating DataFrame...")

# ✅ FIX 3: Include trajectory_id and time
cols = [
    'trajectory_id',    # NEW!
    'time',             # NEW!
    'lon', 'lat', 
    'wind_u', 'wind_v', 
    'curr_u', 'curr_v', 
    'target_d_lon', 'target_d_lat'
]

df = pd.DataFrame(samples, columns=cols)

# ==========================================
# 5. DATA QUALITY REPORT
# ==========================================
print("\n" + "="*60)
print("DATA QUALITY REPORT")
print("="*60)

print(f"  Total samples: {len(df):,}")
print(f"  Unique trajectories: {df['trajectory_id'].nunique():,}")

# Check for missing values
missing = df.isna().sum()
if missing.any():
    print("\n⚠️ Missing values detected:")
    print(missing[missing > 0])
else:
    print("✅ No missing values")

# Check current data
if (df[['curr_u', 'curr_v']] == 0).all().all():
    print("\n❌ CRITICAL: All currents are zero!")
    print("   Check your environment file has x_sea_water_velocity/y_sea_water_velocity")
else:
    print(f"✅ Currents present (mean: {df['curr_u'].abs().mean():.4f} m/s)")

# Check movement distribution
print(f"\nMovement statistics:")
df['movement'] = np.sqrt(df['target_d_lon']**2 + df['target_d_lat']**2)
print(f"  Mean: {df['movement'].mean():.6f}°")
print(f"  Median: {df['movement'].median():.6f}°")
print(f"  Max: {df['movement'].max():.6f}°")

stationary_pct = (df['movement'] < 1e-6).sum() / len(df) * 100
print(f"  Stationary samples: {stationary_pct:.2f}% (should be 0%)")

# Trajectory length distribution
traj_lengths = df.groupby('trajectory_id').size()
print(f"\nTrajectory lengths:")
print(f"  Mean: {traj_lengths.mean():.1f} timesteps")
print(f"  Min: {traj_lengths.min()}")
print(f"  Max: {traj_lengths.max()}")

# ==========================================
# 6. SAVE
# ==========================================
output_dir = os.path.dirname(OUTPUT_CSV)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)

df.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ Training Data Saved: {OUTPUT_CSV}")
print(f"   Size: {len(df):,} rows × {len(df.columns)} columns")

# Save summary
summary_file = OUTPUT_CSV.replace('.csv', '_summary.txt')
with open(summary_file, 'w') as f:
    f.write("DATASET SUMMARY\n")
    f.write("="*60 + "\n\n")
    f.write(f"Total samples: {len(df):,}\n")
    f.write(f"Trajectories: {df['trajectory_id'].nunique():,}\n")
    f.write(f"Time range: {pd.to_datetime(df['time'].min(), unit='s')} to {pd.to_datetime(df['time'].max(), unit='s')}\n")
    f.write(f"\nMean movement: {df['movement'].mean():.6f}°\n")
    f.write(f"Mean current speed: {np.sqrt(df['curr_u']**2 + df['curr_v']**2).mean():.4f} m/s\n")
    f.write(f"Mean wind speed: {np.sqrt(df['wind_u']**2 + df['wind_v']**2).mean():.4f} m/s\n")

print(f"✅ Summary saved: {summary_file}")
print("\n" + "="*60)
print("EXTRACTION COMPLETE - Ready for Training")
print("="*60)
