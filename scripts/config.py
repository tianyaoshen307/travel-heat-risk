# -*- coding: utf-8 -*-
"""
Configuration Module (config.py)

This module centralizes project configuration, primarily for managing file paths.
It reads the base data directory from a .env file or environment variable,
making the project's data location flexible and portable.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from a .env file if it exists
# This allows for easy configuration without modifying the code.
# The search starts from the current file's directory and goes up the tree.
dotenv_path = Path(__file__).resolve().parent.parent / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)

# --- Base Directories ---

# Get the project root directory (the parent of the 'scripts' directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Get the data directory from the 'DATA_DIR' environment variable.
# If the variable is not set, it defaults to a 'data' folder inside the project root.
# This ensures backward compatibility while allowing customization.
_data_dir_str = os.getenv('DATA_DIR')

if _data_dir_str:
    print(f"Loading data from external directory specified in .env: {_data_dir_str}")
    DATA_DIR = Path(_data_dir_str)
else:
    print("Warning: 'DATA_DIR' not set in .env. Defaulting to 'data' directory inside the project.")
    DATA_DIR = PROJECT_ROOT / 'data'

# Ensure the specified data directory exists
if not DATA_DIR.is_dir():
    # Provide a helpful error message if the directory doesn't exist.
    raise FileNotFoundError(
        f"The specified data directory does not exist: {DATA_DIR}\n"
        f"Please create it or set the correct path for 'DATA_DIR' in your .env file."
    )

# --- Specific Data Paths ---

# Construct full paths to specific data subdirectories.
# Using Path objects makes path manipulation safer and more readable.
BUILTUP_SHP_DIR = DATA_DIR / "A09-18_01_GML" / "shp_file"
GRIB_DIR = DATA_DIR / "1kmwbgt"
TRAJECTORY_DIR = DATA_DIR / "merged_trajectory"
SHP_PATH = DATA_DIR / "N03-20250101_01_GML" / "N03-20250101_01.shp"
LEGACY_TRAJECTORY_DIR = DATA_DIR / "trajectory_data" # For risk_index.py example

# --- Output Directory ---

# The 'results' directory is kept inside the project root by default.
RESULTS_DIR = PROJECT_ROOT / 'results'
TEMP_DIR = PROJECT_ROOT / 'temp'
