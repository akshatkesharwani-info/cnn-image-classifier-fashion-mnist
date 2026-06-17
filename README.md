# 👕 CNN Image Classifier — Fashion MNIST

![Python](https://img.shields.io/badge/Python-3.x-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview
Builds and trains a Convolutional Neural Network to classify grayscale 28×28 clothing images into 10 categories (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) using the Fashion-MNIST dataset (60,000 train / 10,000 test images).

## Dataset
- Fashion-MNIST — built into `keras.datasets`, no external download needed

## Tech Stack
Python · TensorFlow · Keras · NumPy · Matplotlib · Seaborn · Scikit-learn (evaluation metrics)

## Model Architecture
```
Conv2D(32) → MaxPooling2D → Conv2D(64) → MaxPooling2D → Flatten → Dropout(0.3) → Dense(128) → Dense(10, softmax)
```
Trained with the Adam optimizer and early stopping (patience=3) over up to 15 epochs.

## Approach
1. Loaded Fashion-MNIST directly from Keras and visualized sample images per class
2. Normalized pixel values to [0,1] and reshaped to add the channel dimension
3. Built a 2-convolutional-layer CNN with dropout regularization
4. Trained with early stopping on validation loss to prevent overfitting
5. Plotted training/validation accuracy and loss curves
6. Evaluated with a full classification report and a 10×10 confusion matrix

## Key Results & Insights
- **Final test accuracy: 91%** — a strong result for a lightweight 2-conv-layer CNN
- Footwear and structurally distinct items are classified almost perfectly: Trouser (99% precision), Sandal (98%), Bag (98%), Sneaker (95%), Ankle boot (97%)
- Shirt is by far the weakest class (precision 0.79, recall 0.69) — the confusion matrix shows 132 Shirts misclassified as T-shirts and 75 as Coats
- Training curves show healthy learning through epoch 8–10, with validation accuracy plateauing around 91–92% while training accuracy keeps climbing — a sign of mild overfitting that early stopping correctly caught
- The error pattern is the textbook-known Fashion-MNIST difficulty: confusion clusters almost entirely among the four visually-similar "upper body" classes (T-shirt, Pullover, Coat, Shirt), while footwear and structurally unique items are nearly flawless

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook cnn_fashion_mnist.ipynb
```

## Project Structure
```
cnn-image-classifier-fashion-mnist/
├── notebooks/cnn_fashion_mnist.ipynb
├── images/  (samples.png, training_curves.png, cm.png)
├── requirements.txt
└── README.md
```

## Author
Akshat Kesharwani — [LinkedIn](https://linkedin.com/in/akshat-kesharwani-b0452b346) · [Portfolio](https://akshatkesharwani-info.github.io)
