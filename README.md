# Lung and Colon Cancer Detection

Academic machine-learning / deep-learning project by **Sandeep Kaur** for classifying lung and colon histopathology images using a **ResNet50** model built with **TensorFlow / Keras**.

> This is an academic project, not a medical device or diagnostic tool. No medical dataset is included in this private repository; use only a dataset you are licensed to use.

## Project details provided by Sandeep Kaur

| Component | Details |
|---|---|
| Model | ResNet50 |
| Framework | TensorFlow / Keras |
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 10 |
| Learning rate | 0.001 |
| Classification | 3 classes |
| Lung classification accuracy | 96% |
| Colon classification accuracy | 93% |

The accuracy figures above are the results reported by Sandeep Kaur for her project runs. They are not presented as clinical performance.

## What it does

- Loads images from class folders (`train/`, `validation/`, `test/`)
- Resizes images to 224 × 224 and applies augmentation during training
- Uses ResNet50 transfer learning with a 3-class softmax output
- Trains for 10 epochs by default, with batch size 32 and Adam learning rate 0.001
- Evaluates with a classification report and confusion matrix
- Predicts the class of a single image

## Dataset layout (bring your own licensed dataset)

```text
data/
  train/<class_name>/*.jpg
  validation/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

The training script expects exactly 3 class folders, matching the project configuration.

## Run

```bash
pip install -r requirements.txt
python train.py --data data
python evaluate.py --data data/test --model models/cancer_classifier.keras
python predict.py --image sample.jpg --model models/cancer_classifier.keras
python -m pytest -q
```

Training defaults can be overridden when needed, for example:

```bash
python train.py --data data --epochs 10 --batch-size 32 --learning-rate 0.001
```

## Skills shown

Python, TensorFlow/Keras, ResNet50 transfer learning, image preprocessing, model training and evaluation, clean project structure.
