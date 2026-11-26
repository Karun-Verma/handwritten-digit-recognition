# Handwritten Digit Recognition using Deep Learning

A beginner-friendly deep learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Features
- Downloads the MNIST dataset automatically.
- Trains a CNN using TensorFlow/Keras.
- Saves the trained model as `digit_model.keras`.
- Runs a Streamlit web app where users can draw a digit and get a prediction.

## Requirements
- Python 3.10 or 3.11 recommended
- See `requirements.txt`

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

This creates `digit_model.keras`.

## Run the app

```bash
streamlit run app/main.py
```

Open the local address shown in the terminal. Draw a single digit and click **Predict**.

## How it works
1. MNIST provides 28×28 grayscale images of handwritten digits.
2. The CNN learns visual patterns such as lines, curves, and shapes.
3. The model outputs probabilities for digits 0 through 9.
4. The app displays the digit with the highest probability.

## Project structure

```text
handwritten_digit_recognition/
├── app/
│   └── main.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Upload to GitHub

Create a new empty repository on GitHub, then run these commands from this project folder:

```bash
git init
git add .
git commit -m "Add handwritten digit recognition CNN project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/handwritten-digit-recognition.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.
