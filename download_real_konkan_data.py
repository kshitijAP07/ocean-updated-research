import os
import copernicusmarine
import xarray as xr
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ==========================================
# 1. CREDENTIALS & CONFIGURATION
# ==========================================
# Credentials provided by user
USERNAME = "kshitijpatil0704@gmail.com" 
PASSWORD = "KshituAP123@"

# Automatically set credentials for the library to use
os.environ["COPERNICUSMARINE_SERVICE_USERNAME"] = USERNAME
os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"] = PASSWORD

# Folder Setup
OUTPUT_DIR = "data/annual_2024_real"
FINAL_FILE = os.path.join(OUTPUT_DIR, "konkan_environment_real_2024.nc")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ROI: Konkan Coast (12.5N-21.5N, 68.5E-75.5E)
LAT_MIN, LAT_MAX = 12.5, 21.5
LON_MIN, LON_MAX = 68.5, 75.5

# Time Range
# NOTE: Downloading a full year (8784 hours) might take some time and bandwidth.
START_DATE = "2024-01-01"
END_DATE = "2024-12-31" 

# COPERNICUS PRODUCT IDs
CURRENTS_ID = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m"
WINDS_ID = "cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H" 

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def download_dataset(dataset_id, variables, prefix):
    """
    Downloads a subset of data from Copernicus using hardcoded credentials.
    """
    print(f"\n[INFO] Downloading {prefix} data from {dataset_id}...")
    
    output_filename = os.path.join(OUTPUT_DIR, f"{prefix}_temp.nc")
    
    # MANUAL OVERWRITE LOGIC
    # Since 'overwrite_output_file' is deprecated/invalid, we delete the file manually if it exists
    if os.path.exists(output_filename):
        print(f"Removing existing file to force update: {output_filename}")
        try:
            os.remove(output_filename)
        except PermissionError:
            print(f"[ERROR] Could not delete {output_filename}. Is it open in another program?")
            return None

    try:
        # subset() call WITHOUT deprecated arguments
        copernicusmarine.subset(
            dataset_id=dataset_id,
            variables=variables,
            minimum_longitude=LON_MIN,
            maximum_longitude=LON_MAX,
            minimum_latitude=LAT_MIN,
            maximum_latitude=LAT_MAX,
            start_datetime=f"{START_DATE}T00:00:00",
            end_datetime=f"{END_DATE}T23:00:00",
            output_filename=output_filename
        )
        return output_filename
    except Exception as e:
        print(f"[ERROR] Failed to download {prefix}: {e}")
        return None

def process_and_merge(current_file, wind_file):
    """
    Merges current and wind files, renames variables for OpenDrift.
    """
    print(f"\n[INFO] Processing and Merging Data...")

    try:
        # Load Datasets
        ds_curr = xr.open_dataset(current_file)
        ds_wind = xr.open_dataset(wind_file)

        # Rename Currents
        ds_curr = ds_curr.rename({
            'uo': 'x_sea_water_velocity',
            'vo': 'y_sea_water_velocity'
        })

        # Rename Winds (Handle common naming variations)
        wind_rename_map = {}
        if 'eastward_wind' in ds_wind:
            wind_rename_map['eastward_wind'] = 'x_wind'
            wind_rename_map['northward_wind'] = 'y_wind'
        elif 'u' in ds_wind:
            wind_rename_map['u'] = 'x_wind'
            wind_rename_map['v'] = 'y_wind'
        
        ds_wind = ds_wind.rename(wind_rename_map)

        # Interpolate Wind onto Current grid
        print("[INFO] Interpolating Wind data to match Ocean grid...")
        ds_wind_interp = ds_wind.interp_like(ds_curr, method='linear')

        # Merge
        print("[INFO] Merging datasets...")
        ds_merged = xr.merge([ds_curr, ds_wind_interp])

        # Extract Surface (Depth = 0) if depth dimension exists
        if 'depth' in ds_merged.dims:
            print("[INFO] Extracting surface currents (depth=0)...")
            ds_merged = ds_merged.isel(depth=0)

        # Save Final File
        print(f"[INFO] Saving final NetCDF to {FINAL_FILE}...")
        
        # Compress for efficiency (Deflate level 5)
        comp = dict(zlib=True, complevel=5)
        encoding = {var: comp for var in ds_merged.data_vars}
        
        ds_merged.to_netcdf(FINAL_FILE, encoding=encoding)
        print("✓ SUCCESS. Real data file generated.")
        
    except Exception as e:
        print(f"[ERROR] Merge failed: {e}")

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    if "INSERT" in USERNAME:
        print("[WARNING] You haven't updated the USERNAME/PASSWORD variables in the code yet!")
    else:
        # A. Download Currents
        curr_path = download_dataset(
            CURRENTS_ID, 
            ["uo", "vo"], 
            "currents"
        )

        # B. Download Winds
        wind_path = download_dataset(
            WINDS_ID, 
            ["eastward_wind", "northward_wind"], 
            "winds"
        )

        # C. Merge
        if curr_path and wind_path:
            process_and_merge(curr_path, wind_path)
        else:
            print("Download failed, cannot proceed to merge.")