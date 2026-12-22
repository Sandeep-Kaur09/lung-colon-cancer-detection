"""Evaluate a trained Lung or Colon ResNet50 model."""

import argparse

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.config import DATASETS
from src.preprocessing import load_data


def evaluate_model(model, test_data, name):
    """Evaluate a model and print accuracy, report, and confusion matrix."""
    loss, accuracy = model.evaluate(test_data)
    print(f"\n{name} Test Accuracy: {accuracy * 100:.2f}%")
    print(f"{name} Test Loss: {loss:.4f}")

    test_data.reset()
    predictions = model.predict(test_data)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_data.classes
    class_names = list(test_data.class_indices.keys())

    report = classification_report(
        true_classes, predicted_classes, target_names=class_names
    )
    matrix = confusion_matrix(true_classes, predicted_classes)
    print("\nClassification Report:")
    print(report)
    print("\nConfusion Matrix:")
    print(matrix)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix,
        "class_names": class_names,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--model", required=True, help="Path to the .keras model file")
    parser.add_argument("--train-dir", help="Override the configured train folder")
    parser.add_argument("--test-dir", help="Override the configured test folder")
    args = parser.parse_args()

    from tensorflow.keras.models import load_model

    paths = DATASETS[args.dataset]
    _, _, test_data = load_data(
        args.train_dir or paths["train"], args.test_dir or paths["test"]
    )
    model = load_model(args.model)
    evaluate_model(model, test_data, args.dataset)


if __name__ == "__main__":
    main()
