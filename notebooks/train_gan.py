import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers

from generator import build_generator
from discriminator import build_discriminator

# Paths
DATA_PATH = "dataset/processed"
OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Hyperparameters
LATENT_DIM = 100
BATCH_SIZE = 32
EPOCHS = 50
IMG_SHAPE = (128, 128, 1)

# Load dataset
def load_data():
    images = []
    for file in os.listdir(DATA_PATH):
        img = np.load(os.path.join(DATA_PATH, file))
        images.append(img)
    images = np.array(images)
    images = np.expand_dims(images, axis=-1)
    return images

X_train = load_data()

# Build models
generator = build_generator()
discriminator = build_discriminator()

# Compile discriminator
discriminator.compile(
    loss="binary_crossentropy",
    optimizer=optimizers.Adam(0.0002, 0.5),
    metrics=["accuracy"]
)

# Build GAN
discriminator.trainable = False

gan_input = tf.keras.Input(shape=(LATENT_DIM,))
gan_output = discriminator(generator(gan_input))
gan = tf.keras.Model(gan_input, gan_output)

gan.compile(
    loss="binary_crossentropy",
    optimizer=optimizers.Adam(0.0002, 0.5)
)

# Training loop
for epoch in range(EPOCHS):
    idx = np.random.randint(0, X_train.shape[0], BATCH_SIZE)
    real_images = X_train[idx]

    noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
    fake_images = generator.predict(noise, verbose=0)

    real_labels = np.ones((BATCH_SIZE, 1))
    fake_labels = np.zeros((BATCH_SIZE, 1))

    d_loss_real = discriminator.train_on_batch(real_images, real_labels)
    d_loss_fake = discriminator.train_on_batch(fake_images, fake_labels)

    noise = np.random.normal(0, 1, (BATCH_SIZE, LATENT_DIM))
    g_loss = gan.train_on_batch(noise, real_labels)

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | D loss: {d_loss_real[0]:.4f} | G loss: {g_loss:.4f}")

        sample_noise = np.random.normal(0, 1, (1, LATENT_DIM))
        generated_image = generator.predict(sample_noise, verbose=0)

        img = (generated_image[0] + 1) / 2.0
        img = (img * 255).astype(np.uint8)

        tf.keras.preprocessing.image.save_img(
            f"{OUTPUT_PATH}/epoch_{epoch}.png",
            img
        )

print("Training completed!")
