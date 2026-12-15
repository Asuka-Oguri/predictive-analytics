from pathlib import Path

# Absolute path to the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Shared data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Shared output directory
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Main dataset
DATA_PATH = RAW_DATA_DIR / "KAG_energydata_complete.csv"
