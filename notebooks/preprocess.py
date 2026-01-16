import os
import cv2
import numpy as np

# Paths
input_folder = "dataset/images"
output_folder = "dataset/processed"

# Create output folder if not exists
os.makedirs(output_folder, exist_ok=True)

# Image size for GAN
IMG_SIZE = 128

count = 0

for img_name in os.listdir(input_folder):
    img_path = os.path.join(input_folder, img_name)

    # Read image in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    # Resize image
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Normalize image (-1 to 1)
    img = img / 127.5 - 1.0

    # Save as numpy file
    save_path = os.path.join(output_folder, f"{count}.npy")
    np.save(save_path, img)

    count += 1

print(f"Preprocessing complete! Total images processed: {count}")
