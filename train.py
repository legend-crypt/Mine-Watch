"""Training loop for the Small Mines U-Net."""

from __future__ import annotations

import torch
from tqdm.auto import tqdm
import torch.nn as nn
import torch.optim as optim
from model import UNET
from torch.utils.data import DataLoader
import torch.functional as F
import torchmetrics


def train_fn(
    dataloader: DataLoader,
    model: UNET,
    optimizer: optim,
    loss_fn: nn.BCEWithLogitsLoss,
    epoch: int,
    num_epochs: int,
    device,
):
    """
    Train the model for one epoch and return the average loss, accuracy, and Dice score.
    """
    running_train_loss = 0.0
    train_samples_processed = 0
    loop = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{num_epochs} [Training]",
        leave=False,
    )
    model.train()
    accuracy_metric = torchmetrics.Accuracy(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)

    precision_metric = torchmetrics.Precision(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    recall_metric = torchmetrics.Recall(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    f1_metric = torchmetrics.F1Score(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    iou_metric = torchmetrics.JaccardIndex(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)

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
        preds = (torch.sigmoid(preds) > 0.5).float()
        iou_metric.update(preds, targets)
        f1_metric.update(preds, targets)
        accuracy_metric.update(preds, targets)
        precision_metric.update(preds, targets)
        recall_metric.update(preds, targets)
        loop.set_postfix(
            acc=f"{accuracy_metric.compute().item():.2%}",
            loss=f"{display_loss:.4f}",
        )

    iou_score = iou_metric.compute()
    f1_score = f1_metric.compute()
    accuracy = accuracy_metric.compute()
    precision = precision_metric.compute()
    recall = recall_metric.compute()

    train_loss = running_train_loss / len(dataloader.dataset)
    print(
        f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Train Accuracy: {accuracy:.2%} | Train IoU: {iou_score:.2%} | Train F1 Score: {f1_score:.2%} | Train Precision: {precision:.2%} | Train Recall: {recall:.2%}"
    )
    return {
        "train_loss": train_loss,
        "train_accuracy": accuracy.item(),
        "train_iou_score": iou_score.item(),
        "train_f1_score": f1_score.item(),
        "train_precision": precision.item(),
        "train_recall": recall.item(),
    }


def check_accuracy(
    dataloader: DataLoader,
    model: UNET,
    loss_fn: nn.BCEWithLogitsLoss,
    epoch,
    num_epochs,
    device,
):
    """Compute pixel accuracy and Dice score on a validation loader."""
    running_val_loss = 0.0
    val_samples_processed = 0.0
    loader = tqdm(
        dataloader,
        desc=f"Epoch {epoch+1}/{num_epochs} [Validation]",
        leave=False,
    )
    model.eval()
    accuracy_metric = torchmetrics.Accuracy(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)

    precision_metric = torchmetrics.Precision(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    recall_metric = torchmetrics.Recall(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    f1_metric = torchmetrics.F1Score(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)
    iou_metric = torchmetrics.JaccardIndex(
        task="multiclass", num_classes=2, average="macro"
    ).to(device)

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
            iou_metric.update(preds, y)
            f1_metric.update(preds, y)
            accuracy_metric.update(preds, y)
            precision_metric.update(preds, y)
            recall_metric.update(preds, y)
            loader.set_postfix(
                acc=f"{accuracy_metric.compute().item():.2%}",
                loss=f"{display_loss:.2f}",
            )
    val_loss = running_val_loss / len(dataloader.dataset)
    iou_score = iou_metric.compute()
    f1_score = f1_metric.compute()
    accuracy = accuracy_metric.compute()
    precision = precision_metric.compute()
    recall = recall_metric.compute()

    print(
        f"Epoch {epoch+1}/{num_epochs} | Val Loss {val_loss:.4f} | Val Acc {accuracy:.2%}| IoU Score {iou_score:.2%} | F1 Score {f1_score:.2%} | Accuracy {accuracy:.2%} | Precision {precision:.2%} | Recall {recall:.2%}"
    )
    return {
        "val_loss": val_loss,
        "val_accuracy": accuracy.item(),
        "val_iou_score": iou_score.item(),
        "val_f1_score": f1_score.item(),
        "val_precision": precision.item(),
        "val_recall": recall.item(),
    }


def train_loop(
    model: UNET,
    loss_fn: nn.BCEWithLogitsLoss,
    optimizer: optim.Adam,
    scheduler: optim.lr_scheduler,
    EPOCHS: int,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    device,
) -> tuple[UNET, dict[str, list[float]], dict[str, list[float]]]:
    best_dice_score = -1.0
    train_metrics = {
        "train_loss": [],
        "train_accuracy": [],
        "train_iou_score": [],
        "train_f1_score": [],
        "train_precision": [],
        "train_recall": [],
    }
    val_metrics = {
        "val_loss": [],
        "val_accuracy": [],
        "val_iou_score": [],
        "val_f1_score": [],
        "val_precision": [],
        "val_recall": [],
    }

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        train_metric = train_fn(
            train_dataloader, model, optimizer, loss_fn, epoch, EPOCHS, device
        )
        train_metrics["train_loss"].append(train_metric["train_loss"])
        train_metrics["train_accuracy"].append(train_metric["train_accuracy"])
        train_metrics["train_iou_score"].append(
            train_metric["train_iou_score"]
        )
        train_metrics["train_f1_score"].append(train_metric["train_f1_score"])
        train_metrics["train_precision"].append(
            train_metric["train_precision"]
        )
        train_metrics["train_recall"].append(train_metric["train_recall"])
        val_metric = check_accuracy(
            val_dataloader, model, loss_fn, epoch, EPOCHS, device
        )
        scheduler.step()
        val_metrics["val_loss"].append(val_metric["val_loss"])
        val_metrics["val_accuracy"].append(val_metric["val_accuracy"])
        val_metrics["val_iou_score"].append(val_metric["val_iou_score"])
        val_metrics["val_f1_score"].append(val_metric["val_f1_score"])
        val_metrics["val_precision"].append(val_metric["val_precision"])
        val_metrics["val_recall"].append(val_metric["val_recall"])
        if val_metric["val_iou_score"] > best_dice_score:
            best_dice_score = val_metric["val_iou_score"]
            torch.save(model.state_dict(), "best_model.pth")
            print(f"Saved best model with IoU score: {best_dice_score:.4f}")

    return (model, train_metrics, val_metrics)
