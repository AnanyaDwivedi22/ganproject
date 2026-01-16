# 🧠 GAN Project – Chest X-Ray Image Generation

## 📌 Project Overview
This project implements a **Generative Adversarial Network (GAN)** to generate synthetic **chest X-ray images** using deep learning.  
The objective is to learn meaningful patterns from real medical images and generate realistic synthetic samples, helping in scenarios where medical data is limited.

---

## ❓ What is a GAN?
A **Generative Adversarial Network (GAN)** consists of two neural networks trained together:

- **Generator** → Creates fake X-ray images from random noise  
- **Discriminator** → Classifies images as real or fake  

Both networks train in a competitive process, improving image quality over time.

---

## 🗂️ Project Structure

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


