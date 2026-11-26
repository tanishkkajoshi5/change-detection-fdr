import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from change_detection.data import create_splits

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("data", nargs="?", default="data_splits/LEVIR-CD")
    p.add_argument("--seed", type=int, default=7); p.add_argument("--calibration-fraction", type=float, default=.15)
    a = p.parse_args(); create_splits(a.data, a.seed, a.calibration_fraction)
    print(f"Created train_model.txt and calibration.txt at image level under {a.data}/list")
