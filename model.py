"""CNN architecture. Rescaling and augmentation live inside the model, so the
same saved file can be used directly for inference on raw 0-255 images."""
from tensorflow import keras
from tensorflow.keras import layers

from common import IMG_SIZE


def build_model(seed: int = 42) -> keras.Model:
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    # Augmentation layers are only active during training.
    x = layers.RandomFlip("horizontal", seed=seed)(x)
    x = layers.RandomRotation(0.08, seed=seed)(x)
    x = layers.RandomZoom(0.1, seed=seed)(x)
    for filters in (16, 32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model
