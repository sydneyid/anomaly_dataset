"""TensorFlow GPU/session helpers for long hyperparameter search loops."""

from __future__ import annotations

import gc
import os

import tensorflow as tf
from tensorflow import keras


def configure_tensorflow(use_gpu: bool = True) -> None:
    """Enable memory growth and avoid grabbing all GPU RAM (important on Colab)."""
    if not use_gpu or os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        return

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Devices already initialized – memory growth cannot be set.
            pass


def clear_tf_session() -> None:
    """Release Keras models and GPU handles between search trials."""
    keras.backend.clear_session()
    gc.collect()
