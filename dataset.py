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
from typing import Callable, Optional, Tuple

import cv2
from matplotlib_inline.backend_inline import show
import numpy as np
import rasterio
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset
import glob
from PIL import Image as PILImage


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
        # 13-band stack (1-indexed, per SmallMines dataset spec):
        #   1-10: Sentinel-2 L2A [blue, green, red, red edge 1-3, NIR,
        #         red edge 4, swir1, swir2]
        #   11-12: Sentinel-1 RTC + speckle filtered [vv, vh]
        #   13: Copernicus DEM
        # Reading (3, 2, 1) maps Red/Green/Blue onto the R/G/B channels.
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
        # img_path = self.image_files[index]
        # mask_path = self.mask_files[index]
        # img_path = f"{self.image_dir}/IMG_GH_{index+1:04d}_{self.year}.tif"
        # mask_path = f"{self.mask_dir}/MASK_GH_{index+1:04d}_{self.year}.tif"
        # print(f"Loading image: {img_path}, mask: {mask_path}")

        # with rasterio.open(img_path) as src:
        #     image = src.read(list(self.rgb_bands)).astype(np.float32)
        #     print(f"Image size: {image.size}")
        # image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        # image = np.clip(image / _IMAGE_SCALE, 0.0, 1.0)
        # # (C, H, W) float tensor in [0, 1]
        # image_tensor = torch.from_numpy(image)

        # with rasterio.open(mask_path) as src:
        #     mask = src.read(1)
        # # Masks are 1-band uint8 with values 0 (background) and 255 (mine).
        # # Any positive value is treated as "mine" and returned as float {0, 1}.
        # mask_tensor = torch.from_numpy((mask > 0).astype(np.float32))
        # image = self.retrieve_image(index)
        mask = self.retrieve_mask(index)
        image = self.retrieve_image_cv2(index)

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

        # lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
        # l, a, b = cv2.split(lab)
        # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        # l = clahe.apply(l)
        # rgb_enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

        return PILImage.fromarray(rgb_u8).convert("RGB")

    def retrieve_mask(self, index: int) -> PILImage.Image:
        """Return the original mask as a PIL Image."""
        mask_path = f"{self.mask_dir}/MASK_GH_{index+1:04d}_{self.year}.tif"
        # print(f"Loading mask: {mask_path}")
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
        msk_pil = PILImage.fromarray(mask.astype(np.uint8) * 255)
        return msk_pil.convert("L")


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
) -> Tuple[Dataset, Dataset, Dataset]:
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

    return train_ds, val_ds, test_ds
