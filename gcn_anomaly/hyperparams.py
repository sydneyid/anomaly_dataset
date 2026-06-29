"""Hyperparameter search space for GCN anomaly detection (Kiprit et al.)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .adjacency import AdjacencyConfig, hyperparameter_edge_indices, random_adjacency_configs


@dataclass(frozen=True)
class ModelHyperparams:
    """One full model configuration to evaluate."""

    adjacency: AdjacencyConfig
    gcn_hidden: int
    dense_hidden: int

    def key(self) -> tuple:
        return (self.adjacency.extra_edges, self.gcn_hidden, self.dense_hidden)


@dataclass
class HyperparamSearchConfig:
    """
    Raster search space from the paper / follow-up work (Table 1).

    Configurations are the cartesian product of architecture options times
    randomly sampled adjacency matrices per architecture.
    """

    window_size: int = 25
    gcn_hidden_options: tuple[int, ...] = (64, 256)
    dense_hidden_options: tuple[int, ...] = (64, 256)
    adjacency_samples_per_arch: int = 25
    edge_probability: float = 0.15
    random_seed: int = 42
    include_baseline_adjacency: bool = True

    def generate_configs(self, channel_seed: int = 0) -> list[ModelHyperparams]:
        rng = np.random.default_rng(self.random_seed + channel_seed)
        n_free_edges = len(hyperparameter_edge_indices(self.window_size))
        baseline = AdjacencyConfig(extra_edges=tuple(0 for _ in range(n_free_edges)))

        configs: list[ModelHyperparams] = []
        seen: set[tuple] = set()

        for gcn_h, dense_h in product(self.gcn_hidden_options, self.dense_hidden_options):
            adjacency_list: list[AdjacencyConfig] = []

            if self.include_baseline_adjacency:
                adjacency_list.append(baseline)

            sampled = random_adjacency_configs(
                self.window_size,
                n_samples=max(1, self.adjacency_samples_per_arch),
                rng=rng,
                edge_probability=self.edge_probability,
            )
            adjacency_list.extend(sampled)

            for adjacency in adjacency_list:
                candidate = ModelHyperparams(
                    adjacency=adjacency,
                    gcn_hidden=gcn_h,
                    dense_hidden=dense_h,
                )
                key = candidate.key()
                if key not in seen:
                    seen.add(key)
                    configs.append(candidate)

        return configs
