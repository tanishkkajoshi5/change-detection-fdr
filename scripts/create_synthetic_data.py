import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from change_detection.data import create_synthetic_dataset

if __name__ == "__main__":
    create_synthetic_dataset(Path("data_splits/synthetic"), count=20, size=64)
    print("Synthetic fixture created at data_splits/synthetic; it is not real-data evidence.")
