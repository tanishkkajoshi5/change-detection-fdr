"""End-to-end train, calibrate, test, and export a research run."""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
from change_detection.data import ChangeDataset, create_synthetic_dataset
from change_detection.model import SiameseUNet
from change_detection.training import train_model, infer, load_checkpoint
from change_detection.conformal import unchanged_scores, p_values
from change_detection.fdr import benjamini_hochberg, bonferroni
from change_detection.metrics import pixel_metrics, empirical_fdr, object_metrics
from change_detection.visualize import save_example_figure, save_curve_figure, save_metric_bars


def tune_threshold(results):
    best = (0.0, 0.5)
    for threshold in np.linspace(0.05, 0.95, 91):
        y = np.concatenate([r["mask"].ravel() for r in results])
        p = np.concatenate([(r["probability"] >= threshold).ravel() for r in results])
        f1 = pixel_metrics(p, y)["f1"]
        if f1 > best[0]: best = (f1, float(threshold))
    return best[1]


def run(data_root, out_root, synthetic=False, epochs=2, size=64, seed=7):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    data_root, out_root = Path(data_root), Path(out_root)
    if synthetic:
        if data_root.name == "LEVIR-CD" and data_root.parent.name == "data_splits":
            data_root = data_root.parent / "synthetic"
        create_synthetic_dataset(data_root, count=20, size=size, seed=seed)
    required = [data_root / "list" / f"{s}.txt" for s in ("train", "val", "calibration", "test")]
    if not all(p.exists() for p in required):
        raise FileNotFoundError("Need train/val/calibration/test lists. See README data-split instructions.")
    # create_splits.py keeps the official train.txt and writes a disjoint train_model.txt.
    train_list = "train_model" if (data_root / "list" / "train_model.txt").exists() else "train"
    train_ds = ChangeDataset(data_root, train_list, size=size, augment=True)
    val_ds = ChangeDataset(data_root, "val", size=size)
    cal_ds = ChangeDataset(data_root, "calibration", size=size)
    test_ds = ChangeDataset(data_root, "test", size=size)
    split_ids = {"train": set(train_ds.ids), "validation": set(val_ds.ids),
                 "calibration": set(cal_ds.ids), "test": set(test_ds.ids)}
    for left_index, left in enumerate(split_ids):
        for right in list(split_ids)[left_index + 1:]:
            overlap = split_ids[left] & split_ids[right]
            if overlap:
                raise ValueError(f"{left} and {right} image IDs overlap (example: {sorted(overlap)[0]}); regenerate splits")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SiameseUNet(width=8 if size <= 64 else 16)
    history = train_model(model, train_ds, val_ds, out_root / "checkpoints", epochs=epochs,
                          batch_size=2 if size <= 64 else 4, device=device)
    model = load_checkpoint(model, out_root / "checkpoints" / "best.pt", device=device)
    cal_results, test_results, val_results = infer(model, cal_ds, device), infer(model, test_ds, device), infer(model, val_ds, device)
    cal_null = unchanged_scores([r["probability"] for r in cal_results], [r["mask"] for r in cal_results])
    threshold = tune_threshold(val_results)
    (out_root / "calibration").mkdir(parents=True, exist_ok=True)
    np.save(out_root / "calibration" / "unchanged_scores.npy", cal_null)
    (out_root / "calibration" / "maps").mkdir(parents=True, exist_ok=True)
    for item in cal_results:
        np.savez_compressed(out_root / "calibration" / "maps" / (Path(item["id"]).stem + ".npz"),
                            image_id=item["id"], probability=item["probability"].astype(np.float32),
                            mask=item["mask"].astype(bool))
    q_values = (0.05, 0.10, 0.20)
    rows = []
    out_root.joinpath("evaluation").mkdir(parents=True, exist_ok=True)
    out_root.joinpath("conformal").mkdir(parents=True, exist_ok=True)
    out_root.joinpath("fdr").mkdir(parents=True, exist_ok=True)
    for item in test_results:
        prob, mask = item["probability"], item["mask"].astype(bool)
        pv = p_values(cal_null, prob)
        np.savez_compressed(out_root / "conformal" / (Path(item["id"]).stem + ".npz"),
                            image_id=item["id"], probability=prob.astype(np.float32), p_value=pv.astype(np.float32), mask=mask)
        for name, pred in (("fixed_0_5", prob >= .5), ("validation_threshold", prob >= threshold)):
            np.save(out_root / "fdr" / f"{Path(item['id']).stem}_{name}.npy", pred)
            rows.append({"image_id": item["id"], "method": name, "q": 0.0,
                         **pixel_metrics(pred, mask), "empirical_fdr": empirical_fdr(pred, mask),
                         "object": object_metrics(pred, mask)})
        for q in q_values:
            # These corrections operate on conformal p-values, so name the combined procedure honestly.
            for method, correction in (("Conformal+BH", benjamini_hochberg),
                                       ("Conformal+Bonferroni", bonferroni)):
                decision = correction(pv, q)
                np.save(out_root / "fdr" / f"{Path(item['id']).stem}_{method.lower()}_q{q:.2f}.npy", decision["reject"])
                rows.append({"image_id": item["id"], "method": method, "q": q,
                             **pixel_metrics(decision["reject"], mask),
                             "empirical_fdr": empirical_fdr(decision["reject"], mask),
                             "rejection_threshold": decision["threshold"], "n_rejected": decision["n_rejected"],
                             "object": object_metrics(decision["reject"], mask)})
    (out_root / "evaluation" / "per_image_metrics.json").write_text(json.dumps(rows, indent=2))
    # Curves average per-image FDP and power, rather than treating pixels as independent replications.
    curves = []
    for q in q_values:
        batch = [r for r in rows if r["method"] == "Conformal+BH" and r["q"] == q]
        curves.append({"q": q, "fdr": float(np.mean([r["empirical_fdr"] for r in batch])),
                       "power": float(np.mean([r["recall"] for r in batch]))})
    save_curve_figure(curves, "fdr", out_root / "figures" / "fdr_vs_q.png", "Mean per-image false discovery proportion")
    save_curve_figure(curves, "power", out_root / "figures" / "power_vs_q.png", "Mean per-image recall (power)")
    save_metric_bars(rows, "f1", out_root / "figures" / "f1_comparison.png", "Mean per-image F1 by method")
    save_metric_bars(rows, "iou", out_root / "figures" / "iou_comparison.png", "Mean per-image IoU by method")
    first = test_results[0]
    first_p = p_values(cal_null, first["probability"])
    bh = benjamini_hochberg(first_p, .10)
    save_example_figure(first, first_p, bh["reject"], out_root / "figures" / "example_maps.png")
    summary = {"data_kind": "synthetic" if synthetic else "LEVIR-CD or user-provided", "model": "Siamese U-Net fallback",
               "device": device, "seed": seed, "epochs": epochs, "threshold_selected_on": "validation",
               "calibration_unit": "unchanged pixels pooled across calibration images",
               "calibration_pixel_count": int(cal_null.size), "minimum_attainable_p_value": 1/(cal_null.size+1),
               "scientific_caveat": "Pixel exchangeability is implausible under spatial dependence; BH guarantees are not claimed.",
               "training_history": history, "validation_threshold": threshold,
               "validation_metrics_at_0_5": pixel_metrics(
                   np.concatenate([r["probability"].ravel() >= .5 for r in val_results]),
                   np.concatenate([r["mask"].ravel() for r in val_results])),
               "test_image_count": len(test_results), "q_values": q_values}
    (out_root / "run_metadata.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_splits/LEVIR-CD")
    parser.add_argument("--out", default="outputs/run")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run(ROOT / args.data, ROOT / args.out, args.synthetic, args.epochs, args.size, args.seed)
