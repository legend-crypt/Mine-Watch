"""
Dataset Package for Small Mines Dataset handling.

Reads multi-band GeoTIFFs with ``rasterio`` and pairs each image with its
corresponding mask.
Returns ``(image, mask)`` as float tensors with values in ``[0, 1]``.
"""

from __future__ import annotations

import math
import os
import random
import re
import tempfile
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset
import glob
from PIL import Image as PILImage


BLUE, GREEN, RED = 0, 1, 2
RE1, RE2, RE3 = 3, 4, 5
NIR, RE4 = 6, 7
SWIR1, SWIR2 = 8, 9
VV, VH = 10, 11
DEM = 12

EPS = 1e-8


def _band_normalize(
    band: np.ndarray, low: float = 1.0, high: float = 99.0
) -> np.ndarray:
    """Per-band percentile clip + linear scale to ``[0, 1]``.

    Unlike ``_percentile_stretch`` (which stretches jointly across bands for
    natural-looking RGB display), model-input bands are normalized
    independently since each has its own physical reflectance range.
    """
    lo, hi = np.percentile(band, [low, high])
    if hi <= lo:
        return np.zeros_like(band, dtype=np.float32)
    return np.clip((band - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _percentile_stretch(
    image: np.ndarray,
    low: float = 1.0,
    high: float = 99.0,
    gamma: float = 1.8,
) -> np.ndarray:
    """Contrast-stretch + gamma-correct a scene for natural-looking RGB.

    The [low, high] percentiles are computed jointly across all bands (not
    per-band) so the relative brightness ratios between R/G/B are preserved
    -- stretching each band independently flattens those ratios and makes
    vegetation look gray/muted instead of green. Gamma correction then
    brightens midtones the way display-oriented satellite composites do,
    since raw reflectance is much darker than the eye expects.
    """
    lo, hi = np.percentile(image, [low, high])
    out = (
        np.clip((image - lo) / (hi - lo), 0.0, 1.0)
        if hi > lo
        else np.zeros_like(image)
    )
    out = out ** (1.0 / gamma)
    return out * 255.0


class SmallMinesDataset(Dataset):
    """Pairs ``IMAGE/IMG_*.<ext>`` files with ``MASK/MASK_*.<ext>`` by id."""

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        rgb_bands: Tuple[int, int, int] = (3, 2, 1),
    ) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.rgb_bands = rgb_bands
        self.year = image_dir.split("/")[-2]

        if not os.path.isdir(image_dir):
            raise FileNotFoundError(f"image_dir does not exist: {image_dir}")
        if not os.path.isdir(mask_dir):
            raise FileNotFoundError(f"mask_dir does not exist: {mask_dir}")

        self.image_files = glob.glob(f"{image_dir}/*.tif")
        self.mask_files = glob.glob(f"{mask_dir}/*.tif")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, index: int):

        # image = self.retrieve_image(index)
        mask = self.retrieve_mask(index)
        patch = self.retrieve_patch(index)
        # image = self.retrieve_features(index)
        image = self.engineer_features(patch)

        if self.transform is not None:
            image = self.transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        return image, mask

    def retrieve_image(self, index: int) -> PILImage.Image:
        """Return the original image as a PIL Image."""
        img_path = f"{self.image_dir}/IMG_GH_{index+1:04d}_{self.year}.tif"
        # print(f"Loading image: {img_path}")
        with rasterio.open(img_path) as src:
            image = src.read(list(self.rgb_bands)).astype(np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        image = _percentile_stretch(image)
        img = PILImage.fromarray(
            np.transpose(image, (1, 2, 0)).astype(np.uint8)
        )
        return img.convert("RGB")

    def retrieve_image_cv2(self, index: int) -> PILImage.Image:
        """Return the image as a PIL Image, contrast-enhanced via OpenCV CLAHE.

        Alternative to ``retrieve_image`` for comparison: instead of a global
        percentile stretch + gamma, this normalizes the scene jointly to 8-bit
        then runs CLAHE on the LAB luminance channel only, boosting local
        contrast without shifting color balance the way per-channel
        enhancement would.
        """
        img_path = f"{self.image_dir}/IMG_GH_{index+1:04d}_{self.year}.tif"
        with rasterio.open(img_path) as src:
            image = src.read(list(self.rgb_bands)).astype(np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

        rgb = np.transpose(image, (1, 2, 0))
        rgb_u8 = cv2.normalize(rgb, None, 0, 255, cv2.NORM_MINMAX).astype(
            np.uint8
        )

        return PILImage.fromarray(rgb_u8).convert("RGB")

    def retrieve_mask(self, index: int) -> PILImage.Image:
        """Return the original mask as a PIL Image."""
        mask_path = f"{self.mask_dir}/MASK_GH_{index+1:04d}_{self.year}.tif"
        # print(f"Loading mask: {mask_path}")
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
        msk_pil = PILImage.fromarray(mask.astype(np.uint8) * 255)
        return msk_pil.convert("L")

    def retrieve_patch(self, index: int) -> np.ndarray:
        img_path = f"{self.image_dir}/IMG_GH_{index+1:04d}_{self.year}.tif"
        with rasterio.open(img_path) as src:
            raw = src.read(range(1, src.count + 1)).astype(np.float32)
        return raw

    def retrieve_bounds(
        self, index: int
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return the patch footprint as ((south, west), (north, east)) in WGS84.

        Source rasters are in a projected CRS (e.g. UTM), not lat/lon, so the
        bounds must be reprojected to EPSG:4326 before they mean anything on
        a Folium/Leaflet map.
        """
        img_path = f"{self.image_dir}/IMG_GH_{index+1:04d}_{self.year}.tif"
        with rasterio.open(img_path) as src:
            west, south, east, north = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds
            )
        return (south, west), (north, east)

    def retrieve_coordinates(self, index: int) -> Tuple[float, float]:
        """Return the (lat, lon) coordinates of the center of the patch."""
        (south, west), (north, east) = self.retrieve_bounds(index)
        return (south + north) / 2, (west + east) / 2

    def compute_ndvi(self, patch):
        """
        NDVI = (NIR - Red) / (NIR + Red)
        Range: [-1, 1]. Mining areas have very low / negative NDVI (no vegetation).
        """
        nir, red = patch[NIR], patch[RED]
        return (nir - red) / (nir + red + EPS)

    def compute_savi(self, patch, L=0.5):
        """
        SAVI = (NIR - Red) / (NIR + Red + L) * (1 + L)
        L=0.5 is standard for moderate vegetation density.
        Preferred over NDVI in low-vegetation / disturbed areas like mine sites.
        """
        nir, red = patch[NIR], patch[RED]
        return ((nir - red) / (nir + red + L + EPS)) * (1 + L)

    def compute_msavi(self, patch):
        """
        MSAVI = (2*NIR + 1 - sqrt((2*NIR+1)^2 - 8*(NIR-Red))) / 2
        Self-adjusting soil factor — better than SAVI in highly disturbed soils.
        """
        nir, red = patch[NIR], patch[RED]
        return (
            2 * nir
            + 1
            - np.sqrt(np.maximum((2 * nir + 1) ** 2 - 8 * (nir - red), 0))
        ) / 2

    def compute_mndwi(self, patch):
        """
        MNDWI = (Green - SWIR1) / (Green + SWIR1)
        Detects turbid water (mining ponds) and suppresses built-up areas.
        HIGH mndwi = water/mining pond. Helps separate mine ponds from bare soil.
        """
        green, swir1 = patch[GREEN], patch[SWIR1]
        return (green - swir1) / (green + swir1 + EPS)

    def compute_ndwi(self, patch):
        """
        NDWI = (Green - NIR) / (Green + NIR)
        General water body index. Mine tailings ponds are spectrally similar to water.
        Differentiates water bodies from dry mining excavations.
        """
        green, nir = patch[GREEN], patch[NIR]
        return (green - nir) / (green + nir + EPS)

    def compute_ndbi(self, patch):
        """
        NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
        Built-up / bare surface index. HIGH values = settlements, roads, bare soil, mines.
        Helps flag candidate mining pixels; combine with NDVI to separate from vegetation.
        Reduces false negatives for bare-excavation mining sites.
        """
        swir1, nir = patch[SWIR1], patch[NIR]
        return (swir1 - nir) / (swir1 + nir + EPS)

    def compute_bsi(self, patch):
        """
        BSI = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))
        Bare Soil Index. HIGH = disturbed/bare soil and open mining excavations.
        Mining areas have HIGH BSI; forest/crops have LOW BSI.
        Specifically useful for distinguishing galamsey pits from intact forest.
        """
        swir1, red, nir, blue = (
            patch[SWIR1],
            patch[RED],
            patch[NIR],
            patch[BLUE],
        )
        return ((swir1 + red) - (nir + blue)) / (
            (swir1 + red) + (nir + blue) + EPS
        )

    def compute_re_index(self, patch):
        """
        Red Edge index = (RE1 - Red) / (RE1 + Red)
        Red Edge bands are sensitive to vegetation stress and canopy structure.
        """
        re1, red = patch[RE1], patch[RED]
        return (re1 - red) / (re1 + red + EPS)

    def compute_sar_ratio(self, patch):
        """
        SAR Cross-pol ratio = VH / VV
        Mining pits, water bodies, and disturbed soil have distinct VH/VV ratios
        compared to forest (which has high cross-pol return due to volume scattering).
        """
        vv, vh = patch[VV], patch[VH]
        return vh / (vv + EPS)

    def compute_terrain_features(self, patch):
        """
        Derive slope magnitude from DEM using finite differences.
        Returns slope (H, W) — steeper = higher value.
        """
        dem = patch[DEM]
        dy = np.gradient(dem, axis=0)
        dx = np.gradient(dem, axis=1)
        slope = np.sqrt(dx**2 + dy**2)
        return slope

    def engineer_features(self, patch: np.ndarray) -> np.ndarray:
        """
        Takes a (13, H, W) raw patch and returns a (24, H, W) enriched array:

        Channels 1-13:  Original 13 bands (normalised)
        Channel 13:     NDVI
        Channel 14:     SAVI
        Channel 15:     MSAVI
        Channel 16:     MNDWI
        Channel 17:     NDWI
        Channel 18:     NDBI
        Channel 19:     BSI
        Channel 20:     Red Edge index (Band 5 — top Ghana contributor)
        Channel 21:     SAR cross-pol ratio (VH/VV)
        Channel 22:     Slope (DEM derivative)
        Channel 23:     VV - VH difference (SAR texture proxy)
        """
        indices = np.stack(
            [
                self.compute_ndvi(patch),  # 13
                self.compute_savi(patch),  # 14
                self.compute_msavi(patch),  # 15
                self.compute_mndwi(patch),  # 16
                self.compute_ndwi(patch),  # 17
                self.compute_ndbi(patch),  # 18
                self.compute_bsi(patch),  # 19
                self.compute_re_index(patch),  # 20
                self.compute_sar_ratio(patch),  # 21
                self.compute_terrain_features(patch),  # 22
                patch[VV] - patch[VH],  # 23 — VV-VH difference
            ],
            axis=0,
        )

        return torch.from_numpy(np.concatenate([patch, indices], axis=0))


def make_splits(
    img_dir_2016: str,
    mask_dir_2016: str,
    img_dir_2022: str,
    mask_dir_2022: str,
    train_transform: Optional[Callable] = None,
    train_mask_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    val_mask_transform: Optional[Callable] = None,
    test_transform: Optional[Callable] = None,
    test_mask_transform: Optional[Callable] = None,
    train_frac_2022: float = 0.25,
    val_frac_2022: float = 0.70,
    test_frac_2022: float = 0.05,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset, List[np.ndarray], List, List]:
    """Build train/val/test datasets across the 2016 and 2022 scenes.

    Train = all of 2016 plus ``train_frac_2022`` of 2022; val and test are
    disjoint slices of the remaining 2022 scenes. The 2022 split is a fixed
    random shuffle (seeded) so the same scenes land in the same split across
    runs, and rounding remainders are absorbed into the test slice so every
    2022 index is used exactly once.

    Train, val, and test each get their own transform (train typically
    carries augmentation; val/test typically don't), so three separate
    ``SmallMinesDataset`` instances are built over the 2022 directories --
    one per split -- even though they all read the same files. If
    ``test_transform``/``test_mask_transform`` are omitted they fall back to
    the val transform, since test usually shares val's plain preprocessing.
    """
    fracs = (train_frac_2022, val_frac_2022, test_frac_2022)
    if not math.isclose(sum(fracs), 1.0, abs_tol=1e-6):
        raise ValueError(
            f"2022 split fractions must sum to 1.0, got {sum(fracs)}"
        )

    if test_transform is None:
        test_transform = val_transform
    if test_mask_transform is None:
        test_mask_transform = val_mask_transform

    ds_2016 = SmallMinesDataset(
        img_dir_2016,
        mask_dir_2016,
        transform=train_transform,
        mask_transform=train_mask_transform,
    )
    ds_2022_train = SmallMinesDataset(
        img_dir_2022,
        mask_dir_2022,
        transform=train_transform,
        mask_transform=train_mask_transform,
    )
    ds_2022_val = SmallMinesDataset(
        img_dir_2022,
        mask_dir_2022,
        transform=val_transform,
        mask_transform=val_mask_transform,
    )
    ds_2022_test = SmallMinesDataset(
        img_dir_2022,
        mask_dir_2022,
        transform=test_transform,
        mask_transform=test_mask_transform,
    )

    indices = list(range(len(ds_2022_train)))
    random.Random(seed).shuffle(indices)

    n_train = round(len(indices) * train_frac_2022)
    n_val = round(len(indices) * val_frac_2022)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train_ds = ConcatDataset([ds_2016, Subset(ds_2022_train, train_idx)])
    val_ds = Subset(ds_2022_val, val_idx)
    test_ds = Subset(ds_2022_test, test_idx)
    test_rgbs = [
        (ds_2022_test.retrieve_image_cv2(i), ds_2022_test.retrieve_mask(i))
        for i in test_idx
    ]
    test_coords = [ds_2022_test.retrieve_coordinates(i) for i in test_idx]
    test_bounds = [ds_2022_test.retrieve_bounds(i) for i in test_idx]

    return train_ds, val_ds, test_ds, test_rgbs, test_coords, test_bounds
