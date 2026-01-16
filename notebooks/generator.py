import tensorflow as tf
from tensorflow.keras import layers, models

def build_generator():
    model = models.Sequential()

    # Start from random noise
    model.add(layers.Dense(16 * 16 * 256, input_dim=100))
    model.add(layers.Reshape((16, 16, 256)))

    # Upsampling layers
    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(128, kernel_size=3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(64, kernel_size=3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(32, kernel_size=3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    # Final image (128x128x1)
    model.add(layers.Conv2D(1, kernel_size=3, padding="same", activation="tanh"))

    return model

# Test generator
if __name__ == "__main__":
    gen = build_generator()
    gen.summary()
