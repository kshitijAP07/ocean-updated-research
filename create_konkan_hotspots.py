import pandas as pd
import os

# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================
TOTAL_PARTICLES = 5000  # Total sample size for the study

# Research Ratio: 80% Domestic (Rivers/Beaches), 20% Fishing (Ports)
DOMESTIC_COUNT = int(TOTAL_PARTICLES * 0.80)
FISHING_COUNT = int(TOTAL_PARTICLES * 0.20)

print(f"Experiment Setup: {TOTAL_PARTICLES} Particles")
print(f" - Domestic Waste (Rivers/Beaches): {DOMESTIC_COUNT}")
print(f" - Fishing Debris (Ports/Jetties):  {FISHING_COUNT}")

# ==========================================
# 1. DOMESTIC SOURCES (Rivers & Creeks)
# ==========================================
# We weight these based on estimated urban runoff discharge
domestic_sources = [
    # Name, Lat, Lon, Weight (Relative Size)
    ("Mumbai_Ulhas_River", 19.29, 72.85, 0.35),   # Massive urban runoff
    ("Mumbai_Mahim_Creek", 19.04, 72.83, 0.20),   # High density slum/urban runoff
    ("Raigad_Amba_River",  18.80, 72.95, 0.10),   # Industrial/Domestic
    ("Raigad_Savitri_River", 18.14, 73.01, 0.10), # Mid-Konkan
    ("Ratnagiri_Vashishti", 17.56, 73.16, 0.10),  # Chiplun/Estuary
    ("Goa_Mandovi_Estuary", 15.49, 73.80, 0.10),  # Panjim/Tourism
    ("Goa_Zuari_Estuary",   15.40, 73.80, 0.05),  # Vasco side
]

# ==========================================
# 2. FISHING SOURCES (Ports & Harbors)
# ==========================================
fishing_sources = [
    # Name, Lat, Lon, Weight
    ("Mumbai_Sassoon_Dock", 18.92, 72.83, 0.30),  # Major fishing hub
    ("Raigad_Alibaug",      18.64, 72.87, 0.10),  # Local fishing
    ("Ratnagiri_Mirkarwada", 16.99, 73.28, 0.20), # Major harbor
    ("Sindhudurg_Malvan",   16.05, 73.46, 0.15),  # Tourist/Fishing
    ("Goa_Vasco_Harbor",    15.41, 73.79, 0.20),  # Major shipping/fishing
    ("Karwar_Port",         14.81, 74.11, 0.05),  # Border region
]

# ==========================================
# CALCULATE PARTICLES PER LOCATION
# ==========================================
data = []

# Process Domestic
for name, lat, lon, weight in domestic_sources:
    count = int(DOMESTIC_COUNT * weight)
    data.append({
        'name': name,
        'lat': lat,
        'lon': lon,
        'type': 'domestic',
        'particles': count,
        'description': 'Plastic bottles, bags, wrappers (High Buoyancy)'
    })

# Process Fishing
for name, lat, lon, weight in fishing_sources:
    count = int(FISHING_COUNT * weight)
    data.append({
        'name': name,
        'lat': lat,
        'lon': lon,
        'type': 'fishing',
        'particles': count,
        'description': 'Nets, ropes, styrofoam boxes (Variable Buoyancy)'
    })

# ==========================================
# EXPORT
# ==========================================
df = pd.DataFrame(data)

# Ensure output directory exists
os.makedirs('data', exist_ok=True)
output_file = 'data/konkan_hotspots.csv'

df.to_csv(output_file, index=False)

print("\n" + "="*60)
print("HOTSPOT DATABASE GENERATED")
print("="*60)
print(df[['name', 'type', 'particles']])
print(f"\nSaved to: {output_file}")
print("Next Step: Run 'konkan_research_sim.py' to start the physics simulation.")