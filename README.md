# ganproject
GAN project for medical image generation
GAN Project – Chest X-Ray Image Generation
Project Overview
This project implements a Generative Adversarial Network (GAN) to generate synthetic chest X-ray images using deep learning. The objective is to learn meaningful patterns from real medical images and generate realistic synthetic samples, helping in scenarios where medical data is limited.

What is a GAN?
A GAN consists of two neural networks:
Generator → creates fake X-ray images from random noise
Discriminator  → classifies images as real or fake
Both networks train together in a competitive process, improving image quality over time.

ganproject/
│
├── dataset/
│   ├── images/              # (NOT uploaded – too large)
│   └── processed/           # Preprocessed .npy files
│
├── models/
│   ├── generator_sample.h5
│   └── discriminator_sample.h5
│
├── notebooks/
│   ├── preprocess.py        # Image preprocessing
│   ├── generator.py         # Generator architecture
│   ├── discriminator.py     # Discriminator architecture
│   └── train_gan.py         # GAN training loop
│
├── outputs/
│   └── epoch_*.png           # Generated images during training
│
├── .gitignore
└── README.md

Dataset Used
Chest X-Ray Images (Pneumonia)
 Source: Kaggle
 https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
 Why dataset is NOT uploaded to GitHub
Dataset size is very large (>1GB)
GitHub has strict file size limits
Uploading medical datasets is not best practice
Industry standard approach is to:
Share the dataset link
Provide instructions to recreate locally

Dataset Setup (Local)
Download dataset from Kaggle
Extract the folder
Copy X-ray images into:
dataset/images/

Image Preprocessing
Resize images to 128×128
Normalize pixel values
Convert to grayscale
Save processed data for faster training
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
Large trained models are not uploaded due to GitHub size limits.
Sample model files are included for reference.
To generate full models, run the training script locally.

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
