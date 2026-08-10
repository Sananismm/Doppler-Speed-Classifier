from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np


def tensorflow_available() -> bool:
    return importlib.util.find_spec("tensorflow") is not None


def _tf():
    try:
        import tensorflow as tf
        return tf
    except ModuleNotFoundError as error:
        raise RuntimeError("TensorFlow is required for neural-model training/evaluation; install requirements.txt") from error


def build_cnn_original_reproduced(input_shape: tuple[int, int], num_classes: int, config: dict[str, Any]):
    tf = _tf()
    layers = tf.keras.layers
    regularizers = tf.keras.regularizers
    weight_decay = float(config["training"].get("weight_decay", 1e-4))
    dropout = float(config["training"].get("dropout_rate", 0.4))
    noise = float(config["training"].get("input_noise_stddev", 0.01))
    reg = regularizers.l2(weight_decay) if weight_decay else None
    model = tf.keras.Sequential([
        layers.Input(shape=input_shape), layers.GaussianNoise(noise),
        layers.Conv1D(32, 9, padding="same", activation="relu", kernel_regularizer=reg), layers.BatchNormalization(), layers.MaxPooling1D(2), layers.SpatialDropout1D(0.10),
        layers.Conv1D(64, 9, padding="same", activation="relu", kernel_regularizer=reg), layers.BatchNormalization(), layers.MaxPooling1D(2), layers.SpatialDropout1D(0.15),
        layers.Conv1D(96, 7, padding="same", activation="relu", kernel_regularizer=reg), layers.BatchNormalization(), layers.MaxPooling1D(2), layers.SpatialDropout1D(0.20),
        layers.Conv1D(128, 5, padding="same", activation="relu", kernel_regularizer=reg), layers.BatchNormalization(), layers.MaxPooling1D(2), layers.SpatialDropout1D(0.25),
        layers.GlobalAveragePooling1D(), layers.Dense(96, activation="relu", kernel_regularizer=reg), layers.BatchNormalization(), layers.Dropout(dropout), layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(float(config["training"].get("learning_rate", 1e-3)), clipnorm=1.0), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn_improved(input_shape: tuple[int, int], num_classes: int, config: dict[str, Any]):
    tf = _tf()
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(float(config["training"].get("weight_decay", 1e-4)))
    inputs = layers.Input(shape=input_shape)
    x = layers.GaussianNoise(float(config["training"].get("input_noise_stddev", 0.01)))(inputs)
    for filters, kernel in [(32, 9), (64, 7), (96, 5)]:
        residual = x
        x = layers.Conv1D(filters, kernel, padding="same", use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Conv1D(filters, kernel, padding="same", use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        if residual.shape[-1] != filters:
            residual = layers.Conv1D(filters, 1, padding="same", use_bias=False)(residual)
        x = layers.Add()([x, residual])
        x = layers.Activation("swish")(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.SpatialDropout1D(0.15)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="swish", kernel_regularizer=reg)(x)
    x = layers.Dropout(float(config["training"].get("dropout_rate", 0.4)))(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(float(config["training"].get("learning_rate", 1e-3)), clipnorm=1.0), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_spectrogram_cnn(input_shape: tuple[int, int, int], num_classes: int, config: dict[str, Any]):
    tf = _tf()
    layers = tf.keras.layers
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(float(config["training"].get("learning_rate", 1e-3))), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def model_parameter_count(model: Any) -> int:
    return int(model.count_params())


def train_model(model: Any, x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray, output_dir: str | Path, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    tf = _tf()
    tf.keras.utils.set_random_seed(int(seed))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, mode="min"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(config["training"].get("early_stopping_patience", 8)), restore_best_weights=True, mode="min"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, mode="min"),
    ]
    started = time.perf_counter()
    history = model.fit(x_train, y_train, validation_data=(x_validation, y_validation), batch_size=int(config["training"].get("batch_size", 32)), epochs=int(config["training"].get("epochs", 50)), callbacks=callbacks, verbose=2)
    elapsed = time.perf_counter() - started
    model.save(checkpoint)
    return {"checkpoint": str(checkpoint), "training_seconds": elapsed, "parameter_count": model_parameter_count(model), "epochs_ran": len(history.history.get("loss", [])), "history": history.history}


def predict_model(model_path: str | Path, x: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, float]:
    tf = _tf()
    model = tf.keras.models.load_model(model_path, compile=False)
    started = time.perf_counter()
    probabilities = model.predict(x, batch_size=batch_size, verbose=0)
    return np.asarray(probabilities), time.perf_counter() - started
