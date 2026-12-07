"""Random Forest and compact 1D-CNN training primitives."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class FoGCNN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


class AdvancedFoGCNN(nn.Module):
    """Baseline-shaped CNN or compact parallel multi-scale variant."""

    def __init__(self, channels: int, dropout: float = 0.3, multiscale: bool = False):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(channels, 16, kernel_size=k, padding=k // 2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
                for k in (3, 7, 15)
            ])
            self.features = nn.Sequential(
                nn.Conv1d(48, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 96, kernel_size=3, padding=1), nn.BatchNorm1d(96), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(96, 1))
        else:
            self.branches = None
            self.features = nn.Sequential(
                nn.Conv1d(channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.branches is not None:
            x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.head(self.features(x)).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss computed from logits without probability clipping."""

    def __init__(self, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be none, mean, or sum")
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.to(dtype=logits.dtype)
        log_pt = -torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss = -torch.pow(1.0 - torch.exp(log_pt), self.gamma) * log_pt
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss


def fit_random_forest(x_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[RandomForestClassifier, float]:
    model = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=4)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    return model, time.perf_counter() - start


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0


def fit_channel_scaler(training_windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel z-score statistics from training windows only."""
    train = np.asarray(training_windows, dtype=np.float32)
    if train.ndim != 3 or not np.isfinite(train).all():
        raise ValueError("training_windows must be finite [n, channels, samples]")
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std[std < 1e-8] = 1.0
    return mean, std


def fit_cnn(windows: np.ndarray, y: np.ndarray, train_indices: np.ndarray, val_indices: np.ndarray, model_path: Path, seed: int = 42, max_epochs: int = 30, patience: int = 5, requested_batch_size: int = 64) -> tuple[FoGCNN, dict[str, Any], np.ndarray, float, str, int]:
    """Fit scaler on training windows only, select checkpoint by validation F1."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = np.asarray(windows[train_indices], dtype=np.float32)
    mean, std = fit_channel_scaler(train)
    # Persist exact train-only scaling values with the model checkpoint.
    x_train = np.nan_to_num((train - mean) / std, copy=False)
    x_val = np.nan_to_num((windows[val_indices].astype(np.float32) - mean) / std, copy=False)
    y_train, y_val = y[train_indices].astype(np.float32), y[val_indices].astype(np.float32)
    pos, neg = max(int(y_train.sum()), 1), max(int(len(y_train) - y_train.sum()), 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_np = y[val_indices].astype(np.int64)
    batch_size = requested_batch_size
    oom_retries = 0
    while True:
        model = FoGCNN(windows.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
        history = {"train_loss": [], "validation_loss": [], "validation_f1": []}
        best_f1, best_loss, best_state, best_epoch, stale = -1.0, float("inf"), None, 0, 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            for epoch in range(1, max_epochs + 1):
                model.train()
                total_loss, seen = 0.0, 0
                for xb, yb in loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(yb)
                    seen += len(yb)
                model.eval()
                with torch.no_grad():
                    logits = model(x_val_t)
                    val_loss = float(criterion(logits, torch.from_numpy(y_val_np.astype(np.float32)).to(device)))
                    val_prob = torch.sigmoid(logits).cpu().numpy()
                val_f1 = _binary_f1(y_val_np, (val_prob >= 0.5).astype(np.int64))
                history["train_loss"].append(total_loss / max(seen, 1))
                history["validation_loss"].append(val_loss)
                history["validation_f1"].append(val_f1)
                if (val_f1, -val_loss) > (best_f1, -best_loss):
                    best_f1, best_loss = val_f1, val_loss
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch, stale = epoch, 0
                else:
                    stale += 1
                if stale >= patience:
                    break
        except RuntimeError as exc:
            if device.type == "cuda" and "out of memory" in str(exc).lower() and batch_size > 16:
                oom_retries += 1
                batch_size = 32 if batch_size > 32 else 16
                torch.cuda.empty_cache()
                continue
            raise
        if device.type == "cuda":
            torch.cuda.synchronize()
        training_seconds = time.perf_counter() - start
        assert best_state is not None
        model.load_state_dict(best_state)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "mean": mean, "std": std, "channels": int(windows.shape[1]), "seed": seed, "best_epoch": best_epoch}, model_path)
        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(torch.from_numpy(x_val).to(device))).cpu().numpy()
        details = {"history": history, "best_epoch": best_epoch, "epochs_run": len(history["train_loss"]), "best_validation_f1": best_f1, "pos_weight": neg / pos, "batch_size": batch_size, "oom_retries": oom_retries, "device": str(device), "parameter_count": sum(p.numel() for p in model.parameters()), "checkpoint_bytes": model_path.stat().st_size}
        return model, details, probabilities, training_seconds, str(device), batch_size


def predict_cnn(model: FoGCNN, windows: np.ndarray, indices: np.ndarray, model_path: Path, batch_size: int = 64) -> tuple[np.ndarray, float]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    mean, std = checkpoint["mean"], checkpoint["std"]
    result = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(indices), batch_size):
            batch = windows[indices[offset:offset + batch_size]].astype(np.float32)
            batch = np.nan_to_num((batch - mean) / std, copy=False)
            logits = model(torch.from_numpy(batch).to(device))
            result.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.asarray(result), time.perf_counter() - start
