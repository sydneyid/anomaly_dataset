"""Non-parametric dynamic thresholding (Hundman et al., telemanom)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ThresholdConfig:
    """Defaults match telemanom config.yaml used on NASA SMAP/MSL."""

    smoothing_perc: float = 0.05
    error_buffer: int = 100
    batch_size: int = 70
    window_size: int = 30
    p: float = 0.13
    sd_lim: float = 12.0
    l_s: int = 24  # GCN window offset (window_size - 1), telemanom uses 250 for LSTM


def _consecutive_groups(indices: np.ndarray) -> list[np.ndarray]:
    if len(indices) == 0:
        return []
    groups = []
    start = int(indices[0])
    prev = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
            continue
        groups.append(np.arange(start, prev + 1))
        start = idx
        prev = idx
    groups.append(np.arange(start, prev + 1))
    return groups


def smooth_errors(errors: np.ndarray, config: ThresholdConfig) -> np.ndarray:
    span = int(config.batch_size * config.window_size * config.smoothing_perc)
    span = max(2, span)
    return pd.Series(errors).ewm(span=span, adjust=False).mean().to_numpy()


class _ErrorWindow:
    """Single batch window – mirrors telemanom ErrorWindow."""

    def __init__(
        self,
        e_s: np.ndarray,
        y_true: np.ndarray,
        start_idx: int,
        end_idx: int,
        window_num: int,
        config: ThresholdConfig,
    ):
        self.config = config
        self.window_num = window_num
        self.start_idx = start_idx
        self.i_anom = np.array([], dtype=int)
        self.i_anom_inv = np.array([], dtype=int)

        self.e_s = e_s[start_idx:end_idx]
        self.y_true = y_true[start_idx:end_idx]
        self.mean_e_s = float(np.mean(self.e_s))
        self.sd_e_s = float(np.std(self.e_s))
        self.e_s_inv = np.array([self.mean_e_s + (self.mean_e_s - e) for e in self.e_s])

        self.sd_values = float(np.std(self.y_true))
        perc_high, perc_low = np.percentile(self.y_true, [95, 5])
        self.inter_range = perc_high - perc_low

        self.epsilon = self.mean_e_s + config.sd_lim * self.sd_e_s
        self.epsilon_inv = self.epsilon
        self.sd_threshold = config.sd_lim
        self.sd_threshold_inv = config.sd_lim
        self.non_anom_max = -1e18
        self.non_anom_max_inv = -1e18

        self.num_to_ignore = config.l_s * 2
        if len(y_true) < 2500:
            self.num_to_ignore = config.l_s
        if len(y_true) < 1800:
            self.num_to_ignore = 0

    def find_epsilon(self, inverse: bool = False) -> None:
        e_s = self.e_s_inv if inverse else self.e_s
        max_score = -np.inf

        for z in np.arange(2.5, self.config.sd_lim, 0.5):
            epsilon = self.mean_e_s + self.sd_e_s * z
            pruned = e_s[e_s < epsilon]
            i_anom = np.where(e_s >= epsilon)[0]
            if len(i_anom) == 0:
                continue

            groups = _consecutive_groups(i_anom)
            e_seq = [(int(g[0]), int(g[-1])) for g in groups if g[0] != g[-1]]
            if not e_seq:
                continue

            mean_decrease = (self.mean_e_s - float(np.mean(pruned))) / self.mean_e_s if self.mean_e_s > 0 else 0.0
            sd_decrease = (self.sd_e_s - float(np.std(pruned))) / self.sd_e_s if self.sd_e_s > 0 else 0.0
            score = (mean_decrease + sd_decrease) / (len(e_seq) ** 2 + len(i_anom))

            if score >= max_score and len(e_seq) <= 5 and len(i_anom) < 0.5 * len(e_s):
                max_score = score
                if inverse:
                    self.sd_threshold_inv = z
                    self.epsilon_inv = epsilon
                else:
                    self.sd_threshold = z
                    self.epsilon = epsilon

    def compare_to_epsilon(self, all_i_anom: np.ndarray, inverse: bool = False) -> None:
        e_s = self.e_s_inv if inverse else self.e_s
        epsilon = self.epsilon_inv if inverse else self.epsilon

        if not (
            self.sd_e_s > 0.05 * self.sd_values
            or float(np.max(self.e_s)) > 0.05 * self.inter_range
            or float(np.max(self.e_s)) > 0.05
        ):
            return

        i_anom = np.where((e_s >= epsilon) & (e_s > 0.05 * self.inter_range))[0]
        if len(i_anom) == 0:
            return

        buffer = np.arange(1, self.config.error_buffer + 1)
        i_anom = np.sort(
            np.unique(
                np.concatenate(
                    [
                        i_anom,
                        np.array([i + b for i in i_anom for b in buffer]).flatten(),
                        np.array([i - b for i in i_anom for b in buffer]).flatten(),
                    ]
                )
            )
        )
        i_anom = i_anom[(i_anom < len(e_s)) & (i_anom >= 0)]

        if self.window_num == 0:
            i_anom = i_anom[i_anom >= self.num_to_ignore]
        else:
            i_anom = i_anom[i_anom >= len(e_s) - self.config.batch_size]

        i_anom = np.sort(np.unique(i_anom))
        if len(i_anom) == 0:
            return

        batch_position = self.window_num * self.config.batch_size
        window_indices = np.arange(0, len(e_s)) + batch_position
        adj_i_anom = i_anom + batch_position
        window_indices = np.setdiff1d(window_indices, np.append(all_i_anom, adj_i_anom))
        candidate_indices = np.unique(window_indices - batch_position)
        non_anom_max = float(np.max(np.take(e_s, candidate_indices))) if len(candidate_indices) else 0.0

        if inverse:
            self.i_anom_inv = i_anom
            self.non_anom_max_inv = non_anom_max
        else:
            self.i_anom = i_anom
            self.non_anom_max = non_anom_max

    def prune_anoms(self, inverse: bool = False) -> None:
        i_anom = self.i_anom_inv if inverse else self.i_anom
        e_s = self.e_s_inv if inverse else self.e_s
        non_anom_max = self.non_anom_max_inv if inverse else self.non_anom_max

        groups = _consecutive_groups(i_anom)
        e_seq = [g for g in groups if len(g) > 1]
        if not e_seq:
            if inverse:
                self.i_anom_inv = np.array([], dtype=int)
            else:
                self.i_anom = np.array([], dtype=int)
            return

        seq_max = np.array([float(np.max(e_s[g[0] : g[-1] + 1])) for g in e_seq])
        order = np.argsort(seq_max)[::-1]
        seq_max_sorted = np.append(seq_max[order], non_anom_max)

        remove = set()
        for idx in range(len(seq_max_sorted) - 1):
            high = seq_max_sorted[idx]
            low = seq_max_sorted[idx + 1]
            if high <= 0:
                continue
            if (high - low) / high < self.config.p:
                remove.add(int(order[idx]))

        keep_groups = [g for k, g in enumerate(e_seq) if k not in remove]
        if not keep_groups:
            if inverse:
                self.i_anom_inv = np.array([], dtype=int)
            else:
                self.i_anom = np.array([], dtype=int)
            return

        kept = np.sort(np.concatenate(keep_groups))
        if inverse:
            self.i_anom_inv = kept
        else:
            self.i_anom = kept


def detect_anomalies(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    config: ThresholdConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """
    Batch-wise non-parametric thresholding following telemanom/errors.py.
    """
    config = config or ThresholdConfig()
    config.l_s = max(1, config.l_s)

    errors = np.abs(y_true - y_pred).astype(np.float64)
    e_s = smooth_errors(errors, config).copy()

    if len(e_s) > config.l_s:
        e_s[: config.l_s] = float(np.mean(e_s[: config.l_s * 2]))

    n_batches = int((len(y_true) - config.batch_size * config.window_size) / config.batch_size)
    if n_batches < 0:
        n_batches = 0

    all_i_anom = np.array([], dtype=int)

    for batch_num in range(n_batches + 1):
        prior_idx = batch_num * config.batch_size
        idx = config.window_size * config.batch_size + batch_num * config.batch_size
        if batch_num == n_batches:
            idx = len(y_true)

        window = _ErrorWindow(e_s, y_true, prior_idx, idx, batch_num, config)
        window.find_epsilon()
        window.find_epsilon(inverse=True)
        window.compare_to_epsilon(all_i_anom)
        window.compare_to_epsilon(all_i_anom, inverse=True)
        window.prune_anoms()
        window.prune_anoms(inverse=True)

        combined = np.sort(np.unique(np.append(window.i_anom, window.i_anom_inv))).astype(int)
        if len(combined):
            all_i_anom = np.append(all_i_anom, combined + prior_idx)

    all_i_anom = np.sort(np.unique(all_i_anom)).astype(int)
    groups = _consecutive_groups(all_i_anom)
    segments = [(int(g[0]), int(g[-1])) for g in groups if len(g) > 1]

    # Map from prediction-index space to original telemetry indices.
    segments = [(s + config.l_s, e + config.l_s) for s, e in segments]
    return errors, e_s, segments
