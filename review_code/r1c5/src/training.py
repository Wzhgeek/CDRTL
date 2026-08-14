# -*- coding: utf-8 -*-
"""SET-SVD-1D-CNN 训练协议。"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from typing import Dict, Tuple, Optional, List
from sklearn.model_selection import train_test_split


def _get_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _set_seeds(seed: int, deterministic: bool = True):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state_dict = None

    def step(self, val_loss: float, epoch: int, state_dict: dict) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self.best_state_dict = {k: v.cpu().clone() for k, v in state_dict.items()}
        else:
            self.counter += 1
        return self.counter >= self.patience


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item(); n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    probs, labels = [], []
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        loss = criterion(logits, by)
        total_loss += loss.item(); n += 1
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(by.cpu().numpy())
    return total_loss / max(n, 1), np.concatenate(probs), np.concatenate(labels)


def train_fold(model, train_dataset, test_dataset, config, fold_info, device):
    train_cfg = config.get("training", {})
    batch_size = train_cfg.get("batch_size", 32)
    lr = train_cfg.get("learning_rate", 1e-3)
    weight_decay = train_cfg.get("weight_decay", 1e-4)
    max_epochs = train_cfg.get("max_epochs", 100)
    patience = train_cfg.get("early_stopping_patience", 15)
    val_fraction = train_cfg.get("validation_fraction", 0.20)

    # 从 train 内部划分 validation
    n_train = len(train_dataset)
    n_val = max(1, int(n_train * val_fraction))
    labels_np = train_dataset.tensors[1].numpy()
    indices = np.arange(n_train)
    train_idx, val_idx = train_test_split(
        indices, test_size=n_val, stratify=labels_np,
        random_state=train_cfg.get("seed", 42),
    )
    train_sub = Subset(train_dataset, train_idx)
    val_sub = Subset(train_dataset, val_idx)

    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    stopper = EarlyStopping(patience=patience)

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, _, _ = evaluate_loader(model, val_loader, criterion, device)
        if stopper.step(val_loss, epoch, model.state_dict()):
            break

    # Load best checkpoint
    if stopper.best_state_dict is not None:
        model.load_state_dict(stopper.best_state_dict)

    # Test
    _, test_probs, test_labels = evaluate_loader(model, test_loader, criterion, device)
    from .metrics import compute_binary_metrics
    fold_metrics = compute_binary_metrics(test_labels, test_probs)
    fold_metrics["best_epoch"] = stopper.best_epoch
    fold_metrics["val_loss"] = float(stopper.best_loss)

    return {
        "best_epoch": stopper.best_epoch,
        "fold_metrics": fold_metrics,
        "probs": test_probs,
        "labels": test_labels,
    }


def run_patient_folds(model_factory, features, labels, manifest_patient, config, device, folds_to_run=None):
    x_tensor = torch.from_numpy(features).float().unsqueeze(1)  # (N, 1, 230)
    y_tensor = torch.from_numpy(labels).long()

    all_oof = []
    fold_metrics_list = []

    if folds_to_run is None:
        folds_to_run = list(range(5))

    for fold_idx in folds_to_run:
        test_mask = manifest_patient["fold"].values == fold_idx
        train_mask = ~test_mask

        train_ds = TensorDataset(x_tensor[train_mask], y_tensor[train_mask])
        test_ds = TensorDataset(x_tensor[test_mask], y_tensor[test_mask])

        model = model_factory()
        result = train_fold(model, train_ds, test_ds, config, {"fold": fold_idx}, device)

        result["fold_metrics"]["fold"] = fold_idx
        result["fold_metrics"]["n_train"] = int(train_mask.sum())
        result["fold_metrics"]["n_test"] = int(test_mask.sum())
        fold_metrics_list.append(result["fold_metrics"])

        test_rows = manifest_patient[test_mask]
        for j, (_, row) in enumerate(test_rows.iterrows()):
            all_oof.append({
                "row_id": int(row["row_id"]),
                "window_id": int(row["window_id"]),
                "channel_id": int(row["channel_id"]),
                "fold": fold_idx,
                "y_true": int(row["label"]),
                "y_probability": float(result["probs"][j]),
                "y_pred": int(result["probs"][j] >= 0.5),
            })

    # Patient-level metrics
    from .metrics import compute_binary_metrics
    if not all_oof:
        ppm = {"Accuracy": 0.0, "Precision": 0.0, "Sensitivity": 0.0, "Specificity": 0.0, "F1": 0.0, "AUC": 0.0}
    else:
        oof_sorted = sorted(all_oof, key=lambda r: r["row_id"])
        yt = np.array([r["y_true"] for r in oof_sorted])
        yp = np.array([r["y_probability"] for r in oof_sorted])
        ppm = compute_binary_metrics(yt, yp)

    return {
        "fold_metrics": fold_metrics_list,
        "oof_predictions": all_oof,
        "per_patient_metrics": ppm,
        "n_channel_samples": len(labels),
    }
