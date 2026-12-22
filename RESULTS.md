# Project Results

Results reported by **Sandeep Kaur** for her Lung and Colon Cancer
Detection project runs.

| Component | Details |
|---|---|
| Model | ResNet50 |
| Framework | TensorFlow / Keras |
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 10 |
| Learning rate | 0.001 |
| Classification | 3 classes |

| Dataset | Reported classification accuracy |
|---|---:|
| Lung | 96% |
| Colon | 93% |

## How the results were produced

- Separate Lung and Colon models were trained with the same ResNet50
  transfer-learning architecture.
- Training images used ResNet50 preprocessing with rotation, zoom, and
  horizontal-flip augmentation.
- Twenty percent of each training folder was held out for validation.
- Each trained model was evaluated on its test folder using test accuracy,
  a scikit-learn classification report, and a confusion matrix.
- Training accuracy/loss and validation accuracy/loss were plotted by epoch.

> These are academic project results reported by the project author. They
> are not clinical performance claims, and this project is not a medical
> device or diagnostic tool.
