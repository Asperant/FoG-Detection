"""Deterministic time/frequency features for filtered FoG windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EPSILON = 1e-12
LOCOMOTION_BAND = (0.5, 3.0)
FREEZING_BAND = (3.0, 8.0)
FEATURE_NAMES = ("mean", "std", "rms", "min", "max", "signal_energy", "spectral_energy", "dominant_frequency_hz", "locomotion_band_power", "freezing_band_power")


def _one_sided_power(windows: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    n = windows.shape[-1]
    spectrum = np.fft.rfft(windows, axis=-1)
    power = np.abs(spectrum) ** 2 / n
    if n % 2 == 0:
        power[..., 1:-1] *= 2.0
    else:
        power[..., 1:] *= 2.0
    return np.fft.rfftfreq(n, d=1.0 / fs_hz), power


def extract_features(windows: np.ndarray, channels: list[str], fs_hz: float = 60.0, epsilon: float = EPSILON) -> tuple[np.ndarray, list[str]]:
    """Extract per-channel statistics/power and ankle acceleration FI.

    Spectral power is |rFFT(x)|^2/N with one-sided interior bins doubled,
    so summing bins equals sum(x^2) (Parseval). No window taper is applied.
    Band powers therefore have a 0.5 Hz bin resolution for 120 samples.
    """
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != len(channels):
        raise ValueError("windows must have shape [n_windows, n_channels, n_samples]")
    if not np.isfinite(values).all():
        raise ValueError("Feature input contains non-finite values")
    freqs, power = _one_sided_power(values, fs_hz)
    names: list[str] = []
    columns: list[np.ndarray] = []
    for c, channel in enumerate(channels):
        x, p = values[:, c, :], power[:, c, :]
        loc = p[:, (freqs >= LOCOMOTION_BAND[0]) & (freqs < LOCOMOTION_BAND[1])].sum(axis=1)
        freeze = p[:, (freqs >= FREEZING_BAND[0]) & (freqs <= FREEZING_BAND[1])].sum(axis=1)
        items = [x.mean(axis=1), x.std(axis=1), np.sqrt(np.mean(x * x, axis=1)), x.min(axis=1), x.max(axis=1), np.sum(x * x, axis=1), p.sum(axis=1), freqs[np.argmax(p, axis=1)], loc, freeze]
        for suffix, item in zip(FEATURE_NAMES, items):
            names.append(f"{channel}__{suffix}")
            columns.append(np.asarray(item))

    # FI is defined for selected ankle acceleration axes and vector magnitude.
    for position in ("ankleL", "ankleR"):
        accel_names = [f"{position}_acc_{axis}" for axis in "xyz"]
        indices = [channels.index(c) for c in accel_names if c in channels]
        if len(indices) != 3:
            continue
        derived = [(channels[i], values[:, i, :]) for i in indices]
        derived.append((f"{position}_acc_magnitude", np.sqrt(np.sum(values[:, indices, :] ** 2, axis=1))))
        for name, x in derived:
            _, p = _one_sided_power(x, fs_hz)
            loc = p[:, (freqs >= LOCOMOTION_BAND[0]) & (freqs < LOCOMOTION_BAND[1])].sum(axis=1)
            freeze = p[:, (freqs >= FREEZING_BAND[0]) & (freqs <= FREEZING_BAND[1])].sum(axis=1)
            fi = np.divide(freeze, loc, out=np.zeros_like(freeze), where=loc > epsilon)
            names.append(f"{name}__freezing_index")
            columns.append(fi)

    matrix = np.column_stack(columns).astype(np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Feature extraction produced NaN or infinite values")
    return matrix, names


def cache_features(matrix: np.ndarray, names: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, features=np.asarray(matrix, dtype=np.float32), names=np.asarray(names, dtype="U"))


def load_feature_cache(path: Path) -> tuple[np.ndarray, list[str]]:
    cache = np.load(path, allow_pickle=False)
    return cache["features"].astype(np.float64), cache["names"].tolist()
