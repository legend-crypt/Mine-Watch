"""Training loop for the Small Mines U-Net.

Uses 2016 imagery for training and 2022 imagery for validation
(matches the on-disk layout under ``SmallMinesDS/``).
"""

from __future__ import annotations

import torch
from tqdm.auto import tqdm
import torch.nn as nn
import torch.optim as optim
from model import UNET
from utils import save_predictions_as_imgs
from torch.utils.data import DataLoader
import torch.functional as F


# Hyperparameters


def train_fn(
    dataloader: DataLoader,
    model: UNET,
    optimizer: optim,
    loss_fn: nn.BCEWithLogitsLoss,
    epoch: int,
    num_epochs: int,
    device,
):
    running_train_loss = 0.0
    train_samples_processed = 0
    num_correct = 0.0
    num_pixels = 0
    dice_score = 0.0
    loop = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{num_epochs} [Training]",
        leave=False,
    )
    model.train()
    for _, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.float().to(device=device)

        batch_size = data.size(0)
        preds = model(data)
        loss = loss_fn(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * batch_size
        train_samples_processed += batch_size
        display_loss = running_train_loss / train_samples_processed
        loop.set_postfix(loss=f"{display_loss:.4f}")
        preds = (torch.sigmoid(preds) > 0.5).float()
        num_correct += (preds == targets).sum().item()
        num_pixels += torch.numel(preds)
        dice_score += (2 * (preds * targets).sum().item()) / (
            (preds + targets).sum().item() + 1e-8
        )

    train_loss = running_train_loss / len(dataloader.dataset)
    print(
        f"Epoch {epoch+1}/{num_epochs} Train Loss: {train_loss:.4f} | Train Accuracy: {(num_correct/num_pixels):.2%}| Dice Score: {(dice_score/len(dataloader)):.2%}"
    )


def check_accuracy(
    dataloader: DataLoader,
    model: UNET,
    loss_fn: nn.BCEWithLogitsLoss,
    epoch,
    num_epochs,
    device,
):
    """Compute pixel accuracy and Dice score on a validation loader."""
    num_correct = 0
    num_pixels = 0
    dice_score = 0.0
    running_val_loss = 0.0
    val_samples_processed = 0.0
    loader = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{num_epochs} [Validation]",
        leave=False,
    )
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x)
            batch_size = x.size(0)
            val_loss_item = loss_fn(preds, y)
            running_val_loss += val_loss_item.item() * batch_size
            val_samples_processed += batch_size
            display_loss = running_val_loss / val_samples_processed
            preds = (torch.sigmoid(preds) > 0.5).float()
            num_correct += (preds == y).sum().item()
            num_pixels += torch.numel(preds)
            dice_score += (2 * (preds * y).sum().item()) / (
                (preds + y).sum().item() + 1e-8
            )
            loader.set_postfix(
                acc=f"{num_correct/num_pixels:.2%}",
                loss=f"{display_loss:.2f}",
            )
    val_accuracy = num_correct / num_pixels
    val_loss = running_val_loss / len(dataloader.dataset)
    print(
        f"Epoch {epoch+1}/{num_epochs} | Val Loss {val_loss:.4f} | Val Acc {val_accuracy:.2%}| Dice Score {dice_score/len(dataloader):.2%}"
    )
    # print(
    #     f"Got {num_correct}/{num_pixels} with acc "
    #     f"{num_correct / num_pixels * 100:.2f}"
    # )
    # print(f"Dice score: {dice_score / max(len(loader), 1)}")


def train_loop(
    model: UNET,
    loss_fn: nn.BCEWithLogitsLoss,
    optimizer: optim.Adam,
    EPOCHS: int,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    device,
) -> UNET:
    # model = UNET(in_channels=3, out_channels=1).to(device)
    # BCEWithLogitsLoss is numerically stable and pairs with UNet
    # forward outputs (which end in sigmoid).

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        train_fn(
            train_dataloader, model, optimizer, loss_fn, epoch, EPOCHS, device
        )
        check_accuracy(val_dataloader, model, loss_fn, epoch, EPOCHS, device)

    save_predictions_as_imgs(
        val_dataloader, model, folder="saved_images/", device=device
    )
    return model
