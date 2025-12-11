import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import xarray as xr
import glob

# ==========================================
# CONFIGURATION
# ==========================================
# UPDATED PATH: Pointing to your Real Data Output directory
CONTINUOUS_FILE = "results/annual_2024_real/continuous_annual_real_2024.nc"
OUTPUT_DIR = "plots/annual_2024_real"

# ==========================================
# 1. LOAD DATA
# ==========================================
files = []

if os.path.exists(CONTINUOUS_FILE):
    print(f"Found Real Data Simulation: {CONTINUOUS_FILE}")
    files = [CONTINUOUS_FILE]
else:
    print(f"❌ Critical Error: Could not find {CONTINUOUS_FILE}")
    print("Please check if the simulation script finished successfully.")
    exit()

print(f"Processing data for Heatmap...")

# Containers for coordinate data
all_lons = []
all_lats = []

for f in files:
    try:
        # Open using xarray (faster for raw array extraction)
        with xr.open_dataset(f) as ds:
            # Check for standard OpenDrift variable names
            if 'lon' in ds.variables:
                # Flatten: ignores time/trajectory dimensions, treats all as a cloud of points
                lons = ds.lon.values.flatten()
                lats = ds.lat.values.flatten()
                
                # Filter out NaNs (OpenDrift masks inactive particles with NaN)
                mask = np.isfinite(lons) & np.isfinite(lats)
                
                if np.sum(mask) > 0:
                    all_lons.append(lons[mask])
                    all_lats.append(lats[mask])
                    print(f"✓ Loaded {np.sum(mask):,} active data points")
                else:
                    print("⚠️ File contained no valid coordinates.")
            else:
                print("⚠️ Variable 'lon' not found in NetCDF.")

    except Exception as e:
        print(f"❌ Error processing file: {e}")

# ==========================================
# 2. MERGE DATA
# ==========================================
if not all_lons:
    print("❌ No data found to plot.")
    exit()

full_lons = np.concatenate(all_lons)
full_lats = np.concatenate(all_lats)

print(f"Total Points to Plot: {len(full_lons):,}")

# ==========================================
# 3. GENERATE HEATMAP
# ==========================================
print("Generating Hexbin Heatmap...")
fig = plt.figure(figsize=(12, 10))
ax = plt.axes(projection=ccrs.PlateCarree())

# Map Features (Dark theme makes the heatmap pop)
ax.add_feature(cfeature.LAND, facecolor='#333333', zorder=2)
ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color='gray', zorder=3)
ax.add_feature(cfeature.BORDERS, linestyle=':', color='gray', zorder=3)

# Create Hexbin Plot
# gridsize=300: High resolution for the Konkan scale
# cmap='inferno_r': Inverted Inferno (White=Low -> Orange -> Purple/Black=High)
# bins='log': CRITICAL for real data. Separation between "passing drift" and "accumulation" is massive.
hb = ax.hexbin(full_lons, full_lats, 
               gridsize=300, 
               cmap='inferno_r', 
               mincnt=1, 
               transform=ccrs.PlateCarree(), 
               bins='log', 
               zorder=1)

# Colorbar
cb = plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
cb.set_label('Accumulation Density (Log Scale)')

# Focus on Konkan Coast
ax.set_extent([69, 75, 13, 21])

# Metadata
plt.title("Annual Plastic Accumulation Risk (2024 - Real Data)\nKonkan Coast Composite (Domestic + Fishing)")
plt.text(69.1, 13.2, f"Source: CMEMS Reanalysis & OpenDrift\nPoints: {len(full_lons):.1e}", 
         transform=ccrs.PlateCarree(), fontsize=8, color='black')

# Save
os.makedirs(OUTPUT_DIR, exist_ok=True)
save_path = os.path.join(OUTPUT_DIR, 'annual_heatmap_real.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Heatmap saved: {save_path}")
plt.close()