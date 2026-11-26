"""Training and checkpoint utilities for the Siamese U-Net baseline."""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import pixel_metrics


def _evaluate(model, loader, device):
    model.eval(); probabilities = []; masks = []
    with torch.no_grad():
        for before, after, mask, _ in loader:
            logits = model(before.to(device), after.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy()[:, 0])
            masks.extend(mask.numpy()[:, 0])
    return probabilities, masks


def train_model(model, train_dataset, val_dataset, output_dir, epochs=2, batch_size=4,
                learning_rate=1e-3, device=None, workers=0):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    best_f1 = -1.0; history = []
    for epoch in range(epochs):
        model.train(); loss_sum = 0.0
        for before, after, mask, _ in train_loader:
            before, after, mask = before.to(device), after.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(before, after), mask)
            loss.backward(); optimizer.step()
            loss_sum += loss.item()
        probs, masks = _evaluate(model, val_loader, device)
        scores = pixel_metrics(np.concatenate([p >= .5 for p in probs]), np.concatenate(masks))
        row = {"epoch": epoch + 1, "train_loss": loss_sum / max(len(train_loader), 1), "val_f1_at_0_5": scores["f1"]}
        history.append(row)
        if scores["f1"] >= best_f1:
            best_f1 = scores["f1"]
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_f1_at_0_5": best_f1}, output_dir / "best.pt")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    return history


def load_checkpoint(model, path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()


def infer(model, dataset, device=None, batch_size=2):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval(); loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    results = []
    with torch.no_grad():
        for before, after, masks, ids in loader:
            probs = torch.sigmoid(model(before.to(device), after.to(device))).cpu().numpy()[:, 0]
            for i, image_id in enumerate(ids):
                results.append({"id": image_id, "probability": probs[i], "mask": masks.numpy()[i, 0],
                                "before": before.numpy()[i].transpose(1, 2, 0),
                                "after": after.numpy()[i].transpose(1, 2, 0)})
    return results
