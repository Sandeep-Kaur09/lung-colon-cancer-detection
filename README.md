# Lung and Colon Cancer Detection

Academic machine-learning / deep-learning project by **Sandeep Kaur** for
classifying lung and colon histopathology images into **3 classes** using
**ResNet50 transfer learning** with **TensorFlow / Keras**.

> This is an academic project, not a medical device or diagnostic tool.
> No medical dataset is included in this private repository; use only a
> dataset you are licensed to use.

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

The accuracy figures are the results reported by Sandeep Kaur for her
project runs. They are not presented as clinical performance. See
[RESULTS.md](RESULTS.md) for the results table and method summary.

## Architecture

```text
Input image (224 × 224 × 3)
        │
ResNet50 preprocessing (preprocess_input)
        │
ResNet50 base, ImageNet weights, top removed, frozen
        │
Global Average Pooling
        │
Dense 256, ReLU
        │
Dropout 0.5
        │
Dense 3, Softmax
```

- Optimizer: Adam, learning rate 0.001
- Loss: categorical cross-entropy
- Metric: accuracy
- Separate Lung and Colon models are trained with the same architecture.

## Data pipeline

- Training augmentation: rotation 20°, zoom 0.2, horizontal flip
- Validation: 20% split from each training folder
- Test data: no augmentation, unshuffled for evaluation
- Batch size: 32

Expected dataset layout:

```text
Lung/
  train/<class_name>/*.jpg
  test/<class_name>/*.jpg
Colon/
  train/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

Each dataset must contain exactly 3 class folders.

## Project structure

```text
lung-colon-cancer-detection/
├── main.py                 # Sandeep's standalone end-to-end script
├── train.py                # Modular training entry point
├── evaluate.py             # Test accuracy, report, confusion matrix
├── predict.py              # Ranked prediction for one image
├── RESULTS.md              # Reported results table
├── requirements.txt
├── src/
│   ├── config.py           # Project settings and reported results
│   ├── preprocessing.py    # Image loading and data generators
│   ├── model.py            # ResNet50 model builder
│   └── plots.py            # Accuracy/loss and confusion-matrix plots
└── tests/
    ├── test_config.py
    ├── test_preprocessing.py
    └── test_plots.py
```

## Run

```bash
pip install -r requirements.txt

# Sandeep's original end-to-end script: trains and evaluates both models
python main.py

# Or use the modular entry points
python train.py --dataset all
python train.py --dataset Lung
python evaluate.py --dataset Lung --model lung_cancer_model.keras
python predict.py --image sample.jpg --model lung_cancer_model.keras --classes classes.json

# Tests
python -m pytest -q
```

`classes.json` for prediction must list the 3 class names in the same
order as the model's output layer.

## Evaluation

Each model is evaluated on its test folder with:

- Test accuracy and loss
- Scikit-learn classification report
- Confusion matrix
- Training/validation accuracy and loss plots by epoch

## Skills shown

Python, machine learning, deep learning, TensorFlow/Keras, ResNet50
transfer learning, image preprocessing and augmentation, model training,
model evaluation, data visualisation, and clean modular project structure.
