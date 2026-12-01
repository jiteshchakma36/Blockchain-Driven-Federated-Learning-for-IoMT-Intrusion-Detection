"""
Classifiers from Section 3.4 of the BFLIDS paper.

* CNN    : 2 Conv1D layers, Adaptive Max Pooling (Eq. 8), 3 fully-connected layers, 1 dropout layer (Fig. 3)
* BiLSTM : 2 stacked Bidirectional LSTMs (Fig. 4) + additive attention (Eq. 10-12)
           + residual connection (Eq. 13-14) + softmax head

Both take a flat feature vector (batch, n_features) so the same data feeds centralized and federated training.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config


# ----------------------------------------------------------------------------
@keras.utils.register_keras_serializable(package="bflids")
class AdaptiveMaxPool1D(layers.Layer):
    """Max-pool a (B, L, C) tensor to a FIXED length `output_size` regardless of L (Eq. 8)."""

    def __init__(self, output_size, **kwargs):
        super().__init__(**kwargs)
        self.output_size = int(output_size)

    def build(self, input_shape):
        length = int(input_shape[1])
        self.out_len = min(self.output_size, length)
        self.stride = max(length // self.out_len, 1)
        self.kernel = length - (self.out_len - 1) * self.stride
        super().build(input_shape)

    def call(self, x):
        return tf.nn.max_pool1d(x, ksize=self.kernel, strides=self.stride, padding="VALID")

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.out_len, input_shape[2])

    def get_config(self):
        cfg = super().get_config(); cfg.update({"output_size": self.output_size}); return cfg


@keras.utils.register_keras_serializable(package="bflids")
class AdditiveAttention(layers.Layer):
    """e_t = v^T tanh(W h_t + b);  a = softmax(e) over time;  context = sum_t a_t h_t   (Eq. 10-11)."""

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name="W", shape=(d, self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, h):                                   # h: (B, T, d)
        e = tf.tensordot(tf.tanh(tf.tensordot(h, self.W, axes=1) + self.b), self.v, axes=1)  # (B, T, 1)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(a * h, axis=1)              # context vector (B, d)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        cfg = super().get_config(); cfg.update({"units": self.units}); return cfg


# ----------------------------------------------------------------------------
def _compile(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn(n_features, n_classes, lr=config.LEARNING_RATE):
    inp = keras.Input(shape=(n_features,), name="features")
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Conv1D(32, 3, padding="same", activation="relu", name="conv1")(x)
    x = AdaptiveMaxPool1D(32, name="adaptive_pool1")(x)
    x = layers.Conv1D(64, 3, padding="same", activation="relu", name="conv2")(x)
    x = AdaptiveMaxPool1D(16, name="adaptive_pool2")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    x = layers.Dense(64, activation="relu", name="fc2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="fc3_output")(x)
    return _compile(keras.Model(inp, out, name="AdaptiveMaxPool_CNN"), lr)


def build_bilstm(n_features, n_classes, lr=config.LEARNING_RATE, units=64):
    inp = keras.Input(shape=(n_features,), name="features")
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Bidirectional(layers.LSTM(units, return_sequences=True), name="bilstm1")(x)
    x = layers.Dropout(0.2)(x)
    h = layers.Bidirectional(layers.LSTM(units, return_sequences=True), name="bilstm2")(x)   # (B, T, 2u)

    context = AdditiveAttention(units, name="attention")(h)                  # Eq. 10-11
    h_pool = layers.GlobalAveragePooling1D()(h)                              # summary of hidden states
    h_res = layers.Add(name="residual_add")([h_pool,                         # Eq. 13: h + f(h)
                                             layers.Dense(2 * units, name="residual_fc")(h_pool)])
    z = layers.Concatenate(name="context_residual_concat")([context, h_res])  # Eq. 12/14: [c ; h_res]
    z = layers.Dense(64, activation="relu", name="dense1")(z)
    z = layers.Dropout(0.3)(z)
    out = layers.Dense(n_classes, activation="softmax", name="output")(z)
    return _compile(keras.Model(inp, out, name="Attention_Residual_BiLSTM"), lr)


MODEL_BUILDERS = {"cnn": build_cnn, "bilstm": build_bilstm}


def build_model(name, n_features, n_classes, lr=config.LEARNING_RATE):
    if name not in MODEL_BUILDERS:
        raise ValueError(f"unknown model '{name}', choose from {list(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](n_features, n_classes, lr)


if __name__ == "__main__":
    for n in MODEL_BUILDERS:
        build_model(n, 50, 15).summary()
