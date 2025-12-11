#!/usr/bin/env python
"""
Leeway Simulation for the Konkan Coast
======================================
"""

from datetime import datetime, timedelta
import cmocean
from opendrift.readers import reader_netCDF_CF_generic
from opendrift.models.leeway import Leeway

# Set loglevel to 20 for normal information, or 0 for detailed debugging
o = Leeway(loglevel=20)

# 🌊 Ocean model for current on the Konkan coast
# This reader points to your downloaded Copernicus currents data
reader_konkan_current = reader_netCDF_CF_generic.Reader('data/konkan_currents.nc')

# 💨 Atmospheric model for wind on the Konkan coast
# This reader points to your downloaded Copernicus wind data
reader_konkan_wind = reader_netCDF_CF_generic.Reader('data/konkan_wind.nc')

# Add the readers to the model
o.add_reader([reader_konkan_current, reader_konkan_wind])

# Define the object type for the Leeway model
# A full list is available in the OBJECTPROP.DAT file in OpenDrift's source
object_type = 26  # 26 = Life-raft, no ballast

# 📍 Seed elements off the coast near Mumbai
# The time must be within the range of your downloaded data files
o.seed_elements(lon=72.5, lat=18.9,
                radius=10000,  # Starting radius in meters
                number=1000,
                time=datetime(2025, 5, 7, 12, 0, 0),
                object_type=object_type)

# Run the simulation
print('Starting model run...')
o.run(duration=timedelta(hours=48),   # How long the simulation runs
      time_step=1800,                 # Simulation step in seconds (30 minutes)
      time_step_output=3600)          # How often to save output (1 hour)
print('Model run finished.')

# --- Results and Visualization ---

# Print a summary of the run
print(o)

# Create an animation of the drift
print('Generating animation...')
o.animation(filename='konkan_drift_animation.mp4',
            background=['x_sea_water_velocity', 'y_sea_water_velocity'],
            cmap=cmocean.cm.speed,
            vmin=0, vmax=0.8,
            bgalpha=.7,
            land_color='#666666')

# Create a static plot of the final positions
print('Generating final plot...')
o.plot(filename='konkan_drift_plot.png')

print('Script finished. Check for "konkan_drift_animation.mp4" and "konkan_drift_plot.png".')