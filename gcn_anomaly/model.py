"""GCN forecasting model: 1 GCN layer + 2 dense layers (paper architecture)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


class GCNAnomalyModel(keras.Model):
    """
    Paper architecture (Fig. 3):
      GCN layer -> Flatten -> Dense -> Dense -> scalar prediction

    Exactly three learnable layers: one GCN convolution and two dense layers.
    """

    def __init__(
        self,
        window_size: int,
        adjacency_norm: tf.Tensor,
        gcn_hidden: int = 64,
        dense_hidden: int = 64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.adjacency_norm = tf.constant(adjacency_norm, dtype=tf.float32)

        # GCN weight matrix W: (input_features, gcn_hidden)
        self.gcn_kernel = self.add_weight(
            name="gcn_kernel",
            shape=(1, gcn_hidden),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.dense1 = keras.layers.Dense(dense_hidden, activation="relu", name="dense1")
        # Second dense layer produces the forecast (no separate output head).
        self.dense2 = keras.layers.Dense(1, activation=None, name="dense2")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        # inputs: (batch, window_size, 1)
        # H = ReLU(A_norm @ X @ W)
        propagated = tf.einsum("ij,bjf->bif", self.adjacency_norm, inputs)
        hidden = tf.nn.relu(tf.matmul(propagated, self.gcn_kernel))
        flat = tf.reshape(hidden, (tf.shape(hidden)[0], self.window_size * tf.shape(hidden)[-1]))
        return self.dense2(self.dense1(flat))


def build_model(
    window_size: int,
    adjacency_norm,
    gcn_hidden: int = 64,
    dense_hidden: int = 64,
    learning_rate: float = 1e-3,
) -> GCNAnomalyModel:
    model = GCNAnomalyModel(
        window_size=window_size,
        adjacency_norm=adjacency_norm,
        gcn_hidden=gcn_hidden,
        dense_hidden=dense_hidden,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_model(
    model: GCNAnomalyModel,
    x_train,
    y_train,
    x_val,
    y_val,
    epochs: int = 35,
    batch_size: int = 64,
    patience: int = 10,
    verbose: int = 0,
) -> keras.callbacks.History:
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            min_delta=3e-4,
        )
    ]
    return model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
