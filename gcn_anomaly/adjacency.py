"""Adjacency-matrix construction and hyperparameter search."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


def hyperparameter_edge_indices(window_size: int) -> list[tuple[int, int]]:
    """Indices (i, j) above the first upper diagonal in an upper-triangular graph."""
    return [
        (i, j)
        for i in range(window_size)
        for j in range(i + 2, window_size)
    ]


def build_adjacency(
    window_size: int,
    extra_edges: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build the constrained upper-triangular adjacency matrix.

    - Main diagonal: self connections (1)
    - First upper diagonal: sequential connections (1)
    - Above first upper diagonal: optional hyperparameter edges (0/1)
    """
    adjacency = np.zeros((window_size, window_size), dtype=np.float32)
    np.fill_diagonal(adjacency, 1.0)

    for i in range(window_size - 1):
        adjacency[i, i + 1] = 1.0

    if extra_edges is not None:
        edge_indices = hyperparameter_edge_indices(window_size)
        for enabled, (i, j) in zip(extra_edges, edge_indices):
            if enabled:
                adjacency[i, j] = 1.0

    return adjacency


def normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """Symmetric normalization: D^{-1/2} A D^{-1/2}."""
    degree = np.sum(adjacency, axis=1)
    degree_inv_sqrt = np.power(degree, -0.5, where=degree > 0, out=np.zeros_like(degree))
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    d_mat = np.diag(degree_inv_sqrt)
    return d_mat @ adjacency @ d_mat


@dataclass(frozen=True)
class AdjacencyConfig:
  """Serializable adjacency hyperparameter configuration."""

  extra_edges: tuple[int, ...]

  def to_matrix(self, window_size: int) -> np.ndarray:
      return build_adjacency(window_size, np.array(self.extra_edges, dtype=np.float32))

  def to_normalized(self, window_size: int) -> np.ndarray:
      return normalize_adjacency(self.to_matrix(window_size))


def random_adjacency_configs(
    window_size: int,
    n_samples: int,
    rng: np.random.Generator,
    edge_probability: float = 0.15,
) -> list[AdjacencyConfig]:
    """Sample random adjacency hyperparameter configurations."""
    n_edges = len(hyperparameter_edge_indices(window_size))
    configs: list[AdjacencyConfig] = []

    # Always include the baseline temporal grid (no extra edges).
    configs.append(AdjacencyConfig(extra_edges=tuple(0 for _ in range(n_edges))))

    for _ in range(n_samples - 1):
        edges = (rng.random(n_edges) < edge_probability).astype(np.int8)
        configs.append(AdjacencyConfig(extra_edges=tuple(int(v) for v in edges)))

    return configs


def autocorrelation_adjacency(
    series: np.ndarray,
    window_size: int,
    max_lag: int | None = None,
) -> AdjacencyConfig:
    """
    Build extra edges using lag autocorrelation (inspired by GCN-AC follow-up work).

    Connect node i to i+lag when autocorrelation at lag exceeds the median.
    """
    if len(series) < 4:
        return AdjacencyConfig(extra_edges=tuple(0 for _ in hyperparameter_edge_indices(window_size)))

    centered = series - np.mean(series)
    variance = np.var(centered)
    if variance < 1e-12:
        return AdjacencyConfig(extra_edges=tuple(0 for _ in hyperparameter_edge_indices(window_size)))

    max_lag = max_lag or window_size - 2
    lags = np.arange(2, max_lag + 1)
    autocorr = []
    for lag in lags:
        autocorr.append(np.sum(centered[:-lag] * centered[lag:]) / ((len(centered) - lag) * variance))
    autocorr = np.asarray(autocorr)
    threshold = np.median(autocorr)

    edge_indices = hyperparameter_edge_indices(window_size)
    edges = []
    for i, j in edge_indices:
        lag = j - i
        if lag < 2:
            edges.append(0)
            continue
        lag_idx = lag - 2
        if lag_idx < len(autocorr):
            edges.append(int(autocorr[lag_idx] >= threshold))
        else:
            edges.append(0)

    return AdjacencyConfig(extra_edges=tuple(edges))
