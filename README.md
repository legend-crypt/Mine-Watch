# MineWatch-GH

Semantic segmentation pipeline for detecting illegal/artisanal small-scale mining
("galamsey") sites in Ghana from multi-band satellite imagery, with results
rendered on interactive maps.

Dataset Use: https://huggingface.co/datasets/ellaampy/SmallMinesDS

## Overview

Given a 13-band raster patch (optical + SAR + DEM), the model predicts a
pixel-level binary mask of mined area. Predictions can be compared against
ground-truth masks and plotted on real-world Folium maps using each patch's
true geographic footprint.

Pipeline: raw GeoTIFF patches → engineered spectral/radar/terrain indices →
U-Net segmentation → per-patch metrics → interactive map.

## Project layout

```
dataset.py    SmallMinesDataset, feature engineering, train/val/test split builder
model.py      U-Net architecture
train.py      Training/validation loops, metrics (accuracy, precision, recall, F1, IoU)
utils.py      Loaders, losses, normalizer, prediction/ground-truth collection, map builders
minewatch.ipynb   End-to-end notebook: train, evaluate, visualize
SmallMinesDS/     Dataset root (2016/, 2022/, each with IMAGE/ and MASK/ GeoTIFFs)
```

## Data

- **Source scenes:** 2016 and 2022 imagery over the same region, each as
  paired `IMAGE/IMG_GH_<id>_<year>.tif` / `MASK/MASK_GH_<id>_<year>.tif`
  GeoTIFFs.
- **Bands (13):** Blue, Green, Red, RedEdge1-3, NIR, RedEdge4, SWIR1-2,
  SAR VV/VH, DEM.
- **Engineered features (+11, → 24 channels total):** NDVI, SAVI, MSAVI,
  MNDWI, NDWI, NDBI, BSI, red-edge index, SAR cross-pol ratio (VH/VV),
  DEM-derived slope, and VV−VH — chosen to separate bare mining excavation
  from vegetation, water, and undisturbed terrain.
- **Splits** (`dataset.make_splits`): train = all of 2016 + 25% of 2022;
  val = 70% of 2022; test = remaining 5% of 2022 (seeded shuffle, so splits
  are reproducible). For the test split it also precomputes each patch's
  `(lat, lon)` center and WGS84 bounding-box footprint for later mapping.

## Model

Standard U-Net (`model.UNET`): 4-level encoder/decoder with skip
connections, configurable `in_channels` (24 for the full engineered feature
stack) and `out_channels` (1, raw logits — no sigmoid applied internally).

## Training

`train.train_loop` runs epochs of training + validation, tracking accuracy,
precision, recall, F1, and IoU via `torchmetrics`, and checkpoints to
`best_model.pth` whenever validation IoU improves. Loss is `FocalDiceLoss`
(`utils.py`) — a 50/50 blend of focal loss (handles the rarity of mine
pixels) and Dice loss (directly optimizes mask overlap).

## Evaluation & visualization

- `utils.collect_predictions` / `collect_ground_truth` run the trained model
  over test patches and pull matching masks, index-aligned with the test
  split's coordinates/bounds.
- `utils.build_mine_map` renders an overview Folium map: every test patch
  drawn as its true rectangular footprint, colored red/green by whether the
  predicted mine-pixel fraction crosses a threshold (default 50%), with
  predicted vs. ground-truth mine-area percentages in each popup.
- `utils.build_patch_map` renders the same info zoomed into a single patch.
- `display_image`, `display_predictions`, `visualize_loss_and_accuracy`
  provide quick inline plots for sanity-checking data and training curves.

Run the notebook ([minewatch.ipynb](minewatch.ipynb)) top to bottom to
reproduce training and generate `minewatch_map.html` /
`minewatch_patch_map.html`.

## Setup

```bash
pip install torch torchvision numpy matplotlib opencv-python rasterio \
            pillow torchmetrics tqdm folium
```

Place the dataset under `SmallMinesDS/<year>/{IMAGE,MASK}/` as described
above, matching the paths configured in the notebook (`TRAIN_IMG_DIR`,
`VAL_IMG_DIR`, etc.).

## Ideas / TODO

- Saliency maps to inspect which input regions/bands drive predictions.
- Confusion matrix for per-class error analysis.
- Estimate physical extent of damage (area) from predicted masks.
