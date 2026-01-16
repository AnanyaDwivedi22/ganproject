import tensorflow as tf
from tensorflow.keras import layers, models

def build_discriminator():
    model = models.Sequential()

    # Input: 128x128 grayscale image
    model.add(layers.Input(shape=(128, 128, 1)))

    model.add(layers.Conv2D(64, kernel_size=3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, kernel_size=3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(256, kernel_size=3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))

    return model

# Test discriminator
if __name__ == "__main__":
    disc = build_discriminator()
    disc.summary()
