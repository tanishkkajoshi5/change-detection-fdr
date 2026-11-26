# Data contract and module handoffs

## Dataset convention

`ChangeDataset(root, split)` reads `root/A/<id>`, `root/B/<id>`, and `root/label/<id>` for every filename in `root/list/<split>.txt`. It returns RGB float tensors in `[0,1]`, a binary float mask (`1=changed`), and the original filename. Inputs and mask must have identical spatial dimensions; resizing uses bilinear interpolation for RGB and nearest-neighbor for masks. Random horizontal/vertical flips are synchronized and enabled only for the training dataset.

## Split convention

`create_splits.py` shuffles original training image names using a recorded seed and creates `train_model.txt` and `calibration.txt`. The original `train.txt`, `val.txt`, and `test.txt` remain as given. The pipeline selects `train_model.txt` when present and checks that its IDs do not overlap calibration. Split before any crop/patch extraction.

## Model and map handoff

The model consumes two tensors shaped `[batch,3,height,width]` and returns one logit channel `[batch,1,height,width]`; sigmoid is the changed probability. Test `.npz` files preserve `image_id`, `probability`, `p_value`, and `mask` with the same spatial ordering. Calibration scores are saved in `calibration/unchanged_scores.npy` and contain only mask-zero scores.

## Statistical outputs

BH and Bonferroni accept an array of p-values and return a same-shaped boolean `reject` map, nominal q, cutoff threshold, family size m, and rejection count. Each test image is treated as one family of pixel hypotheses. This defines the computational family, but does not make pixels exchangeable or independent. Per-image metrics are listed as rows in the JSON file. Connected components use 8-connectivity from SciPy; object matching is greedy, one-to-one by descending IoU, with IoU at least 0.5 by default.

## Important limitations

Current conformal calibration is pooled pixel-level and does not model spatial correlation. Its validity assumptions are not established for these data. BH assumptions under arbitrary spatial dependence are not established either. Treat outputs as a research prototype and report empirical behavior without claiming formal FDR control. No region-level p-value method is currently implemented.
