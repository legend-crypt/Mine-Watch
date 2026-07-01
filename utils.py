"""Shared utilities: loaders, checkpoints, metrics, predictions."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import torch
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import folium
from folium.plugins import MarkerCluster


EPS = 1e-8


def setup_folium(location, zoom=None, width=None, height=None):
    """Create a sized ``folium.Figure`` wrapping a base ``folium.Map``.

    Using ``folium.Figure`` (instead of just ``folium.Map``) gives explicit
    control over the rendered width/height, so the map isn't forced into a
    tiny inline default.
    """
    fig = folium.Figure(width=width, height=height)
    map_obj = folium.Map(location=location, zoom_start=zoom)
    map_obj.add_to(fig)
    return fig, map_obj


def build_mine_map(
    coordinates: Sequence[Tuple[float, float]],
    bounds: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    predictions: Optional[Sequence[np.ndarray]] = None,
    masks: Optional[Sequence[np.ndarray]] = None,
    center: Optional[Tuple[float, float]] = None,
    zoom: int = 8,
    width: str = "100%",
    height: str = "600px",
    pred_threshold: float = 0.5,
):
    """Render a Folium map of test patches as their real footprints.

    Each patch is drawn as a ``Rectangle`` outlining its actual bounding box
    (not an abstract circle sized by score), colored red/green by whether
    its predicted mine fraction clears ``pred_threshold``. A clustered pin
    sits at each patch's center so zoomed-out views still convey density
    without losing the true footprint once you zoom in. If ground-truth
    masks are also provided they're shown in the popup for comparison.
    """

    if center is None:
        center = coordinates[0]

    fig, map_obj = setup_folium(
        location=center, zoom=zoom, width=width, height=height
    )

    cluster = MarkerCluster().add_to(map_obj)

    for idx, (lat, lon) in enumerate(coordinates):
        (south, west), (north, east) = bounds[idx]

        if predictions is not None and idx < len(predictions):
            pred_mask = np.asarray(predictions[idx]).astype(np.float32)
            mine_fraction = float(pred_mask.mean()) if pred_mask.size else 0.0
            pred_mine_area_sqkm = get_mining_area(pred_mask)
            detected = mine_fraction >= pred_threshold
            color = "red" if detected else "green"
            popup_lines = [
                f"<b>Patch {idx}</b>",
                f"Lat, Lon: ({lat:.5f}, {lon:.5f})",
                f"Predicted mine area: {mine_fraction:.2%}",
                f"Predicted mine area: {pred_mine_area_sqkm:.2f} sq km",
            ]
            if masks is not None and idx < len(masks):
                gt_mask = np.asarray(masks[idx]).astype(np.float32)
                gt_fraction = float(gt_mask.mean()) if gt_mask.size else 0.0
                gt_mine_area_sqkm = get_mining_area(gt_mask)
                popup_lines.append(
                    f"Ground-truth mine area: {gt_fraction:.2%}"
                )
                popup_lines.append(
                    f"Ground-truth mine area: {gt_mine_area_sqkm:.2f} sq km"
                )
            tooltip = f"Patch {idx} — {mine_fraction:.1%} mine"
        else:
            color = "blue"
            popup_lines = [
                f"<b>Patch {idx}</b>",
                f"Lat, Lon: ({lat:.5f}, {lon:.5f})",
            ]
            tooltip = f"Patch {idx}"

        popup = folium.Popup("<br>".join(popup_lines), max_width=300)

        folium.Rectangle(
            bounds=[[south, west], [north, east]],
            color=color,
            weight=2,
            fill=True,
            fill_opacity=0.3,
            popup=popup,
            tooltip=tooltip,
        ).add_to(map_obj)

        folium.Marker(
            location=[lat, lon],
            popup=popup,
            tooltip=tooltip,
        ).add_to(cluster)

    return fig, map_obj


def build_patch_map(
    index: int,
    coordinates: Sequence[Tuple[float, float]],
    bounds: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    prediction: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    zoom: int = 15,
    width: str = "100%",
    height: str = "500px",
):
    """Render a single patch's real-world footprint: a pin at its center plus
    a rectangle outlining its actual bounding box -- the way a geocoder
    highlights a search result. ``coordinates``/``bounds`` must already be in
    WGS84 (lat, lon); see ``SmallMinesDataset.retrieve_bounds``.
    """
    lat, lon = coordinates[index]
    (south, west), (north, east) = bounds[index]

    fig, map_obj = setup_folium(
        location=(lat, lon), zoom=zoom, width=width, height=height
    )

    popup_lines = [f"<b>Patch {index}</b>", f"Center: ({lat:.5f}, {lon:.5f})"]
    if prediction is not None:
        pred_mask = np.asarray(prediction).astype(np.float32)
        mine_fraction = float(pred_mask.mean()) if pred_mask.size else 0.0
        popup_lines.append(f"Predicted mine area: {mine_fraction:.2%}")
        pred_mine_are_sqkm = get_mining_area(pred_mask)
        popup_lines.append(
            f"Predicted mine area: {pred_mine_are_sqkm:.2f} sq km"
        )
    if mask is not None:
        gt_mask = np.asarray(mask).astype(np.float32)
        gt_fraction = float(gt_mask.mean()) if gt_mask.size else 0.0
        popup_lines.append(f"Ground-truth mine area: {gt_fraction:.2%}")
        gt_mine_area_sqkm = get_mining_area(gt_mask)
        popup_lines.append(
            f"Ground-truth mine area: {gt_mine_area_sqkm:.2f} sq km"
        )

    folium.Rectangle(
        bounds=[[south, west], [north, east]],
        color="#3388ff",
        weight=2,
        fill=True,
        fill_opacity=0.2,
    ).add_to(map_obj)

    folium.Marker(
        location=(lat, lon),
        popup=folium.Popup("<br>".join(popup_lines), max_width=300),
        tooltip=f"Patch {index}",
    ).add_to(map_obj)

    return fig, map_obj


def collect_predictions(
    model: nn.Module,
    dataset,
    indices: Iterable[int],
    device,
    threshold: float = 0.5,
):
    """Run the trained model on the indexed test samples.

    Returns a list of (H, W) uint8 arrays (0/1) aligned with ``indices``.
    Bypasses the DataLoader so we can index arbitrary patches without
    re-shuffling and keep ordering consistent with ``test_coords``.
    """
    model.eval()
    preds_out = []
    with torch.no_grad():
        for idx in indices:
            img, _ = dataset[idx]
            x = img.unsqueeze(0).to(device)
            logits = model(x)
            mask = (
                (torch.sigmoid(logits) > threshold).cpu().squeeze(0).squeeze(0)
            )
            preds_out.append(mask.to(torch.uint8).numpy())
    return preds_out


def collect_ground_truth(dataset, indices: Iterable[int]):
    """Pull the ground-truth masks for the indexed test samples.

    Returns a list of (H, W) uint8 arrays (0/1) aligned with ``indices``.
    """
    gts = []
    for idx in indices:
        _, mask = dataset[idx]
        gts.append(mask.squeeze().cpu().to(torch.uint8).numpy())
    return gts


def get_loaders(
    train_ds,
    val_ds,
    test_ds,
    batch_size,
):
    """Build train + val ``DataLoader``s from paired IMAGE/MASK directories."""

    train_dataloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_dataloader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_dataloader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_dataloader, val_dataloader, test_dataloader


def display_image(img, mask, cmap=None):
    """Display an image and its corresponding mask side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img, cmap=cmap)
    axes[0].set_title("image")
    axes[0].axis("off")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("mask")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def display_predictions(img, mask, preds, cmap=None, idx=None):
    """Display a batch of images and their predicted masks side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    if idx is not None:
        fig.suptitle(f"Patch {idx}", fontsize=16)
    axes[0].imshow(img, cmap=cmap)
    axes[0].set_title("image")
    axes[0].axis("off")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("mask")
    axes[1].axis("off")
    axes[2].imshow(preds, cmap="gray")
    axes[2].set_title("predicted mask")
    axes[2].axis("off")
    plt.tight_layout()
    plt.show()


def visualize_loss_and_accuracy(train_metrics, val_metrics):
    """Visualize training and validation loss and accuracy over epochs."""
    train_losses = train_metrics["train_loss"]
    train_accuracies = train_metrics["train_accuracy"]
    train_f1_scores = train_metrics["train_f1_score"]
    train_iou_scores = train_metrics["train_iou_score"]
    train_recalls = train_metrics["train_recall"]
    train_precisions = train_metrics["train_precision"]
    val_losses = val_metrics["val_loss"]
    val_accuracies = val_metrics["val_accuracy"]
    val_f1_scores = val_metrics["val_f1_score"]
    val_iou_scores = val_metrics["val_iou_score"]
    val_recall = val_metrics["val_recall"]
    val_precision = val_metrics["val_precision"]
    """Visualize training and validation loss and accuracy over epochs."""
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.title("Loss over Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label="Training Accuracy")
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")
    plt.plot(epochs, train_f1_scores, label="Training F1 Score")
    plt.plot(epochs, val_f1_scores, label="Validation F1 Score")
    plt.plot(epochs, train_recalls, label="Training Recall")
    plt.plot(epochs, val_recall, label="Validation Recall")
    plt.plot(epochs, train_precisions, label="Training Precision")
    plt.plot(epochs, val_precision, label="Validation Precision")
    plt.title("Accuracy over Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    # Plot IoU Score
    plt.figure(figsize=(6, 5))
    plt.plot(epochs, train_iou_scores, label="Training IoU Score")
    plt.plot(epochs, val_iou_scores, label="Validation IoU Score")
    plt.title("IoU Score over Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("IoU Score")
    plt.legend()

    plt.tight_layout()
    plt.show()


class PerChannelNormalizer:
    """
    Computes per-channel mean/std from training data and applies standardisation.
    Call fit() once on training patches, then transform() on all splits.
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, patches: np.ndarray):
        """patches: (N, C, H, W)"""
        self.mean = patches.mean(axis=(0, 2, 3), keepdims=True)  # (1, C, 1, 1)
        self.std = patches.std(axis=(0, 2, 3), keepdims=True) + EPS
        print(
            f"Fitted normalizer on {len(patches)} patches, {patches.shape[1]} channels."
        )

    def transform(self, patch: np.ndarray) -> np.ndarray:
        """patch: (C, H, W) — single sample"""
        return (patch - self.mean[0]) / self.std[0]

    def save(self, path: str):
        np.savez(path, mean=self.mean, std=self.std)

    def load(self, path: str):
        data = np.load(path)
        self.mean, self.std = data["mean"], data["std"]


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        # logits:  (B, 1, H, W) raw model output — no sigmoid yet
        # targets: (B, 1, H, W) binary mask

        # BCE with logits is numerically stable (applies sigmoid internally)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )  # (B, 1, H, W)

        # Convert logits to probabilities for the focusing term
        probs = torch.sigmoid(logits)

        # For positive pixels (target=1): p_t = prob
        # For negative pixels (target=0): p_t = 1 - prob
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # Alpha weighting
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal weight
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        loss = focal_weight * bce
        return loss.mean()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, focal_weight=0.5):
        super().__init__()
        self.focal = FocalLoss(alpha, gamma)
        self.focal_weight = focal_weight

    def forward(self, logits, targets):
        # Focal component
        focal = self.focal(logits, targets)

        # Dice component
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum(dim=(2, 3))
        dice = 1 - (2 * intersection + smooth) / (
            probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth
        )

        return (
            self.focal_weight * focal + (1 - self.focal_weight) * dice.mean()
        )


def get_mining_area(pred_mask: np.ndarray, resolution: float = 10.0) -> float:
    """Calculate the estimated mining area in square meters from a predicted mask.

    Args:
        pred_mask (np.ndarray): A binary mask of shape (H, W) where 1 indicates mining areas and 0 indicates non-mining areas.
        resolution (float): The spatial resolution of the satellite imagery in meters per pixel. Default is 10.0 meters.
    """
    num_mining_pixels = np.sum(pred_mask)

    area_sqkm = num_mining_pixels * (resolution**2) / 1e6
    return area_sqkm
