# Lung and Colon Cancer Detection

Academic machine-learning / deep-learning project by **Sandeep Kaur** for classifying lung and colon histopathology images.

> Honest note: this repository contains a clean, runnable implementation written for portfolio presentation of the project described on my resume. It does **not** claim a dataset size, accuracy, or clinical performance. No medical dataset is included, and this is **not** a medical device or diagnostic tool.

## What it does
- Loads images from class folders (`train/`, `validation/`, `test/`)
- Preprocesses and augments images
- Defines a convolutional neural network (CNN)
- Trains, evaluates with a classification report and confusion matrix, and saves the model
- Predicts the class of a single image

## Dataset layout (bring your own licensed dataset)
```
data/
  train/<class_name>/*.jpg
  validation/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

## Run
```bash
pip install -r requirements.txt
python train.py --data data --epochs 20
python evaluate.py --data data/test --model models/cancer_classifier.keras
python predict.py --image sample.jpg --model models/cancer_classifier.keras
python -m pytest -q
```

## Skills shown
Python, deep learning, image preprocessing, model training/evaluation, visualisation, clean project structure.
