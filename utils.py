"""Shared utilities: loaders, checkpoints, metrics, predictions."""

from __future__ import annotations

import torch
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def save_checkpoint(state, filename="my_checkpoint.pth"):
    print("=> Saving checkpoint")
    torch.save(state, filename)


def load_checkpoint(checkpoint, model):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])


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


def save_predictions_as_imgs(
    loader, model, folder="saved_images/", device=None
):
    """Save predicted and ground-truth masks for visual inspection."""
    import os

    os.makedirs(folder, exist_ok=True)
    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device)
        with torch.no_grad():
            preds = (torch.sigmoid(model(x)) > 0.5).float()
        torchvision.utils.save_image(preds, f"{folder}/pred_{idx}.png")
        torchvision.utils.save_image(y.unsqueeze(1), f"{folder}/{idx}.png")
    model.train()


def display_image(img, mask):
    """Display an image and its corresponding mask side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img)
    axes[0].set_title("image")
    axes[0].axis("off")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("mask")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()
