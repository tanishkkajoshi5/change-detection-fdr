"""Dependency-light figure export using Pillow."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def _gray(array):
    a = (np.clip(array, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a, "L").convert("RGB")


def save_example_figure(example, pvalue, rejection, out_path):
    panels = [Image.fromarray((example["before"] * 255).astype(np.uint8)),
              Image.fromarray((example["after"] * 255).astype(np.uint8)),
              _gray(example["mask"]), _gray(example["probability"]),
              _gray(1 - pvalue), _gray(rejection)]
    labels = ["Before", "After", "Ground truth", "Change probability", "1 - p-value", "BH rejection"]
    w, h = panels[0].size; canvas = Image.new("RGB", (w * 3, (h + 24) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, label) in enumerate(zip(panels, labels)):
        x, y = (index % 3) * w, (index // 3) * (h + 24)
        canvas.paste(image, (x, y + 24)); draw.text((x + 4, y + 5), label, fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_curve_figure(rows, metric, out_path, ylabel):
    """Draw a small plotted curve with Pillow (no plotting package required)."""
    width, height, margin = 640, 400, 55
    image = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(image)
    draw.line((margin, margin, margin, height-margin), fill="black", width=2)
    draw.line((margin, height-margin, width-margin, height-margin), fill="black", width=2)
    draw.text((8, 12), ylabel, fill="black")
    points = [(margin + int((width - 2*margin)*float(r["q"])/.2),
               height - margin - int((height - 2*margin)*float(r[metric]))) for r in rows]
    if len(points) > 1:
        draw.line(points, fill=(20, 90, 180), width=3)
    for x, y in points: draw.ellipse((x-5, y-5, x+5, y+5), fill=(20, 90, 180))
    draw.text((margin, height-32), "Nominal q (0 to 0.20)", fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); image.save(out_path)


def save_metric_bars(rows, metric, out_path, title):
    """Compare descriptive mean per-image metric values across methods."""
    from collections import defaultdict
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(float(row[metric]))
    names = list(grouped)
    means = [float(np.mean(grouped[name])) for name in names]
    width, height = 760, max(360, 70 + 34 * len(names))
    image = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(image)
    draw.text((20, 12), title, fill="black")
    left, bar_width = 220, 480
    for index, (name, value) in enumerate(zip(names, means)):
        y = 48 + index * 34
        draw.text((12, y + 5), name, fill="black")
        draw.rectangle((left, y, left + int(bar_width * max(0, min(1, value))), y + 22),
                       fill=(20, 90, 180))
        draw.text((left + bar_width + 8, y + 5), f"{value:.3f}", fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); image.save(out_path)
