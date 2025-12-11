"""
Check existing Konkan hotspots data
"""

import pandas as pd
import os

print("="*70)
print("CHECKING EXISTING KONKAN HOTSPOTS DATA")
print("="*70)

# Check if file exists
hotspot_file = 'data/konkan_hotspots.csv'

if os.path.exists(hotspot_file):
    print(f"\n✓ Found: {hotspot_file}")
    
    # Load and display
    df = pd.read_csv(hotspot_file)
    print(f"\n📊 Data shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print("\n📋 Columns:")
    print(df.columns.tolist())
    
    print("\n📍 Hotspot data:")
    print(df)
    
    # Check required columns
    required_cols = ['lon', 'lat', 'name']
    missing = [col for col in required_cols if col not in df.columns]
    
    if missing:
        print(f"\n⚠️  Missing columns: {missing}")
        print("   We'll need to add these!")
    else:
        print("\n✓ All required columns present")
    
    # Check if num_particles column exists
    if 'num_particles' not in df.columns:
        print("\n⚠️  'num_particles' column missing")
        print("   We'll add it based on location importance")
    
else:
    print(f"\n✗ File not found: {hotspot_file}")
    print("   We'll create a new one!")

print("\n" + "="*70)