#  GAN Project – Chest X-Ray Image Generation

##  Project Overview
This project implements a **Generative Adversarial Network (GAN)** to generate synthetic **chest X-ray images** using deep learning.  
The objective is to learn meaningful patterns from real medical images and generate realistic synthetic samples, helping in scenarios where medical data is limited.

---

##  What is a GAN?
A **Generative Adversarial Network (GAN)** consists of two neural networks trained together:

- **Generator** → Creates fake X-ray images from random noise  
- **Discriminator** → Classifies images as real or fake  

Both networks train in a competitive process, improving image quality over time.

---

##  Project Structure

```text
ganproject/
├── dataset/
│   └── images/            # NOT uploaded (large size)
│
├── models/
│   ├── generator_sample.h5
│   └── discriminator_sample.h5
│
├── notebooks/
│   ├── preprocess.py
│   ├── generator.py
│   ├── discriminator.py
│   └── train_gan.py
│
├── outputs/
│   └── epoch_*.png
│
├── .gitignore
└── README.md

📊 Dataset Details
Dataset: Chest X-Ray Images (Pneumonia)
Source: Kaggle
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Why the dataset is not included
Dataset size is very large (>1GB)
GitHub has strict file size limits
Industry best practice is to share dataset links instead


 Dataset Setup (Local)
Download dataset from Kaggle
Extract the dataset folder
Copy X-ray images into:
dataset/images/


 Image Preprocessing
Resize images to 128×128
Normalize pixel values
Convert to grayscale
Run:
python notebooks/preprocess.py


 Model Architecture
Generator
Input: Random noise vector
CNN + upsampling layers
Output: Synthetic X-ray image
Discriminator
CNN-based binary classifier
Predicts real vs fake images


Training the GAN
Run:
python notebooks/train_gan.py
Generated images will be saved in the outputs/ folder.


 Model Files
Large trained model files are not uploaded due to GitHub size limits.
Sample model files are included for reference.


Technologies Used
Python
TensorFlow / Keras
NumPy
OpenCV
Matplotlib


Learning Outcomes
GAN implementation from scratch
Medical image preprocessing
Adversarial training
Handling large datasets professionally


Resume Description
Implemented a Generative Adversarial Network (GAN) using TensorFlow to generate synthetic chest X-ray images, focusing on medical data augmentation and deep learning best practices.


Project Status
Completed
GitHub-ready
Resume-ready


