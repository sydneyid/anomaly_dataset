"""Data loading and sliding-window preprocessing."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd


WINDOW_SIZE = 25


def load_telemetry(path: Path) -> np.ndarray:
    """Return the univariate telemetry channel (column 0) from a .npy file."""
    data = np.load(path)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array in {path}, got shape {data.shape}")
    return data[:, 0].astype(np.float32)


def make_sliding_windows(
    series: np.ndarray,
    window_size: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (window_size)-length windows where the first (window_size - 1) steps
    are inputs and the last step is the prediction target.
    """
    if len(series) < window_size:
        return (
            np.empty((0, window_size), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    windows = np.lib.stride_tricks.sliding_window_view(series, window_size)
    targets = windows[:, -1].copy()
    return windows.astype(np.float32), targets.astype(np.float32)


def node_features_from_windows(windows: np.ndarray) -> np.ndarray:
    """
    Convert windows to graph node features.

    The final time step is masked to zero so the model cannot trivially copy it.
    Shape: (n_windows, window_size, 1)
    """
    features = windows[..., np.newaxis].copy()
    features[:, -1, 0] = 0.0
    return features


def load_labels(labels_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Parse labeled_anomalies.csv into channel -> list of (start, end) segments."""
    df = pd.read_csv(labels_path)
    labels: dict[str, list[tuple[int, int]]] = {}
    for _, row in df.iterrows():
        sequences = ast.literal_eval(row["anomaly_sequences"])
        labels[row["chan_id"]] = [(int(s), int(e)) for s, e in sequences]
    return labels


def list_channels(data_dir: Path, split: str = "train") -> list[str]:
    split_dir = data_dir / split
    return sorted(p.stem for p in split_dir.glob("*.npy"))
