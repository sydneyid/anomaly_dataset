"""End-to-end GCN anomaly detection pipeline."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adjacency import normalize_adjacency
from .data import (
    WINDOW_SIZE,
    load_labels,
    load_telemetry,
    make_sliding_windows,
    node_features_from_windows,
)
from .hyperparams import HyperparamSearchConfig, ModelHyperparams
from .metrics import compute_segment_metrics, precision_recall_fbeta
from .model import build_model, train_model
from .tf_utils import clear_tf_session
from .threshold import ThresholdConfig, detect_anomalies


@dataclass
class TrainConfig:
    window_size: int = WINDOW_SIZE
    epochs: int = 35
    batch_size: int = 64
    patience: int = 10
    learning_rate: float = 1e-3
    validation_split: float = 0.2
    random_seed: int = 42
    verbose: int = 0
    tune_hyperparams: bool = True
    search: HyperparamSearchConfig = field(default_factory=HyperparamSearchConfig)


@dataclass
class ChannelResult:
    channel_id: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f05: float
    val_loss: float
    normalized_error: float
    best_gcn_hidden: int = 0
    best_dense_hidden: int = 0
    n_extra_edges: int = 0


def _split_train_val(features, targets, validation_split: float, seed: int):
    n = len(features)
    if n < 10:
        return features, targets, features[:0], targets[:0]

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    n_val = max(1, int(n * validation_split))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    return (
        features[train_idx],
        targets[train_idx],
        features[val_idx],
        targets[val_idx],
    )


def _prepare_training_data(train_series: np.ndarray, window_size: int, seed: int, validation_split: float):
    windows, targets = make_sliding_windows(train_series, window_size)
    features = node_features_from_windows(windows)
    return _split_train_val(features, targets, validation_split, seed)


def _model_configs(config: TrainConfig, channel_id: str) -> list[ModelHyperparams]:
    if not config.tune_hyperparams:
        from .adjacency import AdjacencyConfig, hyperparameter_edge_indices

        n_edges = len(hyperparameter_edge_indices(config.window_size))
        baseline = AdjacencyConfig(extra_edges=tuple(0 for _ in range(n_edges)))
        return [
            ModelHyperparams(
                adjacency=baseline,
                gcn_hidden=config.search.gcn_hidden_options[0],
                dense_hidden=config.search.dense_hidden_options[0],
            )
        ]

    search = config.search
    search.window_size = config.window_size
    return search.generate_configs(channel_seed=hash(channel_id) % 10_000)


def _search_best_model(
    train_series: np.ndarray,
    config: TrainConfig,
    channel_id: str,
) -> tuple[ModelHyperparams, float, object]:
    x_train, y_train, x_val, y_val = _prepare_training_data(
        train_series,
        config.window_size,
        config.random_seed,
        config.validation_split,
    )

    best_params: ModelHyperparams | None = None
    best_weights: list[np.ndarray] | None = None
    best_loss = np.inf

    candidates = _model_configs(config, channel_id)
    if config.verbose:
        print(f"  Searching {len(candidates)} hyperparameter configurations...")

    for idx, params in enumerate(candidates):
        clear_tf_session()
        adjacency_norm = normalize_adjacency(params.adjacency.to_matrix(config.window_size))
        try:
            model = build_model(
                config.window_size,
                adjacency_norm,
                gcn_hidden=params.gcn_hidden,
                dense_hidden=params.dense_hidden,
                learning_rate=config.learning_rate,
            )
            history = train_model(
                model,
                x_train,
                y_train,
                x_val,
                y_val,
                epochs=config.epochs,
                batch_size=config.batch_size,
                patience=config.patience,
                verbose=0,
            )
            val_loss = float(min(history.history["val_loss"]))
        except Exception as exc:
            if config.verbose:
                print(f"    [{idx + 1}/{len(candidates)}] skipped (training error: {exc})")
            if "model" in locals():
                del model
            clear_tf_session()
            continue

        if val_loss < best_loss:
            best_loss = val_loss
            best_params = params
            best_weights = model.get_weights()
            if config.verbose:
                n_edges = int(sum(params.adjacency.extra_edges))
                print(
                    f"    [{idx + 1}/{len(candidates)}] new best val_loss={val_loss:.5f} "
                    f"(gcn={params.gcn_hidden}, dense={params.dense_hidden}, extra_edges={n_edges})"
                )

        del model
        clear_tf_session()

    assert best_params is not None and best_weights is not None

    clear_tf_session()
    adjacency_norm = normalize_adjacency(best_params.adjacency.to_matrix(config.window_size))
    best_model = build_model(
        config.window_size,
        adjacency_norm,
        gcn_hidden=best_params.gcn_hidden,
        dense_hidden=best_params.dense_hidden,
        learning_rate=config.learning_rate,
    )
    # Subclassed models must run a forward pass before set_weights sees all variables.
    dummy = np.zeros((1, config.window_size, 1), dtype=np.float32)
    best_model(dummy, training=False)
    best_model.set_weights(best_weights)
    return best_params, best_loss, best_model


def _predict_series(model, test_series: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    windows, targets = make_sliding_windows(test_series, window_size)
    features = node_features_from_windows(windows)
    if len(features) == 0:
        return np.array([]), np.array([])

    predictions = model.predict(features, verbose=0).reshape(-1)
    return targets, predictions


def run_channel(
    channel_id: str,
    data_dir: Path,
    labels: dict[str, list[tuple[int, int]]],
    config: TrainConfig,
    threshold_config: ThresholdConfig | None = None,
) -> ChannelResult:
    train_series = load_telemetry(data_dir / "train" / f"{channel_id}.npy")
    test_series = load_telemetry(data_dir / "test" / f"{channel_id}.npy")

    best_params, val_loss, model = _search_best_model(train_series, config, channel_id)

    y_true, y_pred = _predict_series(model, test_series, config.window_size)
    if len(y_true) == 0:
        return ChannelResult(
            channel_id=channel_id,
            tp=0,
            fp=0,
            fn=len(labels.get(channel_id, [])),
            precision=0.0,
            recall=0.0,
            f05=0.0,
            val_loss=val_loss,
            normalized_error=0.0,
        )

    threshold_config = threshold_config or ThresholdConfig(l_s=config.window_size - 1)
    threshold_config.l_s = config.window_size - 1

    errors, _, pred_segments = detect_anomalies(y_true, y_pred, threshold_config)
    normalized_error = float(np.mean(errors) / max(np.ptp(test_series), 1e-6))

    true_segments = labels.get(channel_id, [])
    counts = compute_segment_metrics(pred_segments, true_segments)
    scores = precision_recall_fbeta(counts["tp"], counts["fp"], counts["fn"], beta=0.5)

    result = ChannelResult(
        channel_id=channel_id,
        tp=counts["tp"],
        fp=counts["fp"],
        fn=counts["fn"],
        precision=scores["precision"],
        recall=scores["recall"],
        f05=scores["f0.5"],
        val_loss=val_loss,
        normalized_error=normalized_error,
        best_gcn_hidden=best_params.gcn_hidden,
        best_dense_hidden=best_params.dense_hidden,
        n_extra_edges=int(sum(best_params.adjacency.extra_edges)),
    )

    del model
    clear_tf_session()
    gc.collect()
    return result


def run_all_channels(
    data_dir: Path,
    labels_path: Path,
    config: TrainConfig,
    channels: list[str] | None = None,
    threshold_config: ThresholdConfig | None = None,
) -> list[ChannelResult]:
    labels = load_labels(labels_path)
    if channels is None:
        channels = sorted((data_dir / "train").glob("*.npy"))
        channels = [p.stem for p in channels]

    results = []
    for channel_id in channels:
        if config.verbose:
            print(f"Processing {channel_id}...")
        results.append(run_channel(channel_id, data_dir, labels, config, threshold_config))
    return results


def summarize_results(results: list[ChannelResult]) -> dict[str, float]:
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    fn = sum(r.fn for r in results)
    scores = precision_recall_fbeta(tp, fp, fn, beta=0.5)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **scores,
    }
