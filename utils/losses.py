"""
Custom Keras losses for IntelliStock.

make_hybrid_loss returns a loss function that combines:
  - Huber loss (magnitude accuracy, robust to earnings-day spikes)
  - Directional penalty: relu(-y_true * y_pred) is zero when pred and true
    have the same sign, and positive when they disagree. This directly
    penalises wrong-direction predictions across all 3 horizons.
"""

import tensorflow as tf


class WeightedSparseCCE(tf.keras.losses.Loss):
    """
    SparseCategoricalCrossentropy with per-class weights for multi-horizon targets.

    y_true : (batch, N_HORIZONS)  int32
    y_pred : (batch, N_HORIZONS, n_classes)  float32

    Class weights are applied per position before reducing over horizons,
    so the loss function handles the (batch, N_HORIZONS) shape correctly
    without requiring external sample weights in the data pipeline.
    """
    def __init__(self, class_weights, name="weighted_sparse_cce", **kwargs):
        super().__init__(name=name, reduction="sum_over_batch_size", **kwargs)
        self._cw = list(class_weights)
        self.cw  = tf.constant(class_weights, dtype=tf.float32)   # (n_classes,)

    def call(self, y_true, y_pred):
        # base_loss : (batch, N_HORIZONS)
        base_loss = tf.keras.losses.sparse_categorical_crossentropy(
            y_true, y_pred, from_logits=False
        )
        # per-position class weight : (batch, N_HORIZONS)
        per_weight = tf.gather(self.cw, tf.cast(y_true, tf.int32))
        # reduce over horizons → (batch,)
        return tf.reduce_mean(base_loss * per_weight, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg["class_weights"] = self._cw
        return cfg


def make_hybrid_loss(alpha: float = 0.5, delta: float = 1.0):
    """
    Factory returning a Keras-compatible loss function.

    alpha : weight on directional penalty (0 = pure Huber, 0.5 = recommended)
    delta : Huber transition point (same default as tf.keras.losses.Huber)
    """
    def hybrid_directional_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        abs_err = tf.abs(y_true - y_pred)
        huber = tf.where(
            abs_err <= delta,
            0.5 * tf.square(abs_err),
            delta * (abs_err - 0.5 * delta),
        )
        huber_loss  = tf.reduce_mean(huber)
        dir_penalty = tf.reduce_mean(tf.nn.relu(-y_true * y_pred))
        return huber_loss + alpha * dir_penalty

    hybrid_directional_loss.__name__ = f"hybrid_dir_loss_a{alpha:.2f}"
    return hybrid_directional_loss
