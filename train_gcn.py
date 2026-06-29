#!/usr/bin/env python3
"""Train and evaluate the GCN anomaly detector on NASA SMAP/MSL data."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Must be set before TensorFlow initializes (Colab/CUDA fallback).
if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from gcn_anomaly.data import list_channels
from gcn_anomaly.hyperparams import HyperparamSearchConfig
from gcn_anomaly.pipeline import TrainConfig, run_all_channels, summarize_results
from gcn_anomaly.threshold import ThresholdConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GCN forecasting + non-parametric thresholding for NASA telemetry anomalies."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path(__file__).resolve().parent / "labeled_anomalies.csv",
    )
    parser.add_argument("--window-size", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument(
        "--gcn-hidden",
        type=int,
        nargs="+",
        default=[64, 256],
        help="GCN hidden sizes to search (paper: 64, 256).",
    )
    parser.add_argument(
        "--dense-hidden",
        type=int,
        nargs="+",
        default=[64, 256],
        help="Dense hidden sizes to search (paper: 64, 256).",
    )
    parser.add_argument(
        "--adjacency-samples",
        type=int,
        default=25,
        help="Random adjacency matrices sampled per architecture combo (paper uses 750).",
    )
    parser.add_argument("--edge-probability", type=float, default=0.15)
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip hyperparameter search; use baseline temporal graph only.",
    )
    parser.add_argument(
        "--channels",
        nargs="*",
        default=None,
        help="Optional subset of channel IDs (e.g. P-1 S-1). Defaults to all channels.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU training (use if Colab GPU throws CUDA_ERROR_INVALID_HANDLE).",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from gcn_anomaly.tf_utils import configure_tensorflow

    configure_tensorflow(use_gpu=not args.cpu)
    if args.cpu:
        print("Running on CPU (--cpu)")
    else:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        print(f"TensorFlow devices: {gpus if gpus else ['CPU']}")

    channels = args.channels or list_channels(args.data_dir, "train")

    search = HyperparamSearchConfig(
        window_size=args.window_size,
        gcn_hidden_options=tuple(args.gcn_hidden),
        dense_hidden_options=tuple(args.dense_hidden),
        adjacency_samples_per_arch=args.adjacency_samples,
        edge_probability=args.edge_probability,
        random_seed=args.seed,
    )

    config = TrainConfig(
        window_size=args.window_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        learning_rate=args.learning_rate,
        validation_split=args.validation_split,
        random_seed=args.seed,
        verbose=1 if args.verbose else 0,
        tune_hyperparams=not args.no_tune,
        search=search,
    )

    n_configs = len(search.generate_configs()) if config.tune_hyperparams else 1
    print(f"Hyperparameter search: {n_configs} configs per channel")
    print(f"  GCN hidden options: {search.gcn_hidden_options}")
    print(f"  Dense hidden options: {search.dense_hidden_options}")
    print(f"  Adjacency samples/arch: {search.adjacency_samples_per_arch}")
    print(f"  Architecture: 1x GCN + 2x Dense (paper Fig. 3)")
    print()

    results = run_all_channels(
        data_dir=args.data_dir,
        labels_path=args.labels,
        config=config,
        channels=channels,
        threshold_config=ThresholdConfig(l_s=args.window_size - 1),
    )

    print("\nPer-channel results:")
    print("channel      TP  FP  FN  prec   rec   F0.5  gcn  dense edges")
    print("-" * 65)
    for result in results:
        print(
            f"{result.channel_id:<10}  "
            f"{result.tp:3d} {result.fp:3d} {result.fn:3d}  "
            f"{result.precision:5.3f} {result.recall:5.3f} {result.f05:5.3f}  "
            f"{result.best_gcn_hidden:4d} {result.best_dense_hidden:5d} {result.n_extra_edges:5d}"
        )

    totals = summarize_results(results)
    print("\nFinal totals:")
    print(f"  True Positives:  {totals['tp']}")
    print(f"  False Positives: {totals['fp']}")
    print(f"  False Negatives: {totals['fn']}")
    print(f"  Precision:       {totals['precision']:.4f}")
    print(f"  Recall:          {totals['recall']:.4f}")
    print(f"  F0.5:            {totals['f0.5']:.4f}")


if __name__ == "__main__":
    main()
