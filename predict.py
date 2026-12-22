"""Predict the class of one image with a trained ResNet50 model.

Academic project only. The output is a model prediction, not a medical
diagnosis, and must not be used for clinical decisions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.preprocessing import prepare_image_for_model


def predict_image(model, image_path, class_names):
    """Return ranked ``(class_name, probability)`` predictions for one image."""
    if len(class_names) != 3:
        raise ValueError(f"Expected 3 class names, found {len(class_names)}")
    probabilities = model.predict(prepare_image_for_model(image_path))[0]
    ranking = np.argsort(probabilities)[::-1]
    return [(class_names[index], float(probabilities[index])) for index in ranking]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", required=True, help="Path to the .keras model file")
    parser.add_argument(
        "--classes",
        required=True,
        help="JSON file containing the 3 class names in model-output order",
    )
    args = parser.parse_args()

    from tensorflow.keras.models import load_model

    class_names = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    model = load_model(args.model)
    predictions = predict_image(model, args.image, class_names)

    print("Ranked model predictions:")
    for class_name, probability in predictions:
        print(f"- {class_name}: {probability:.2%}")
    print("Academic project only - not for medical diagnosis.")


if __name__ == "__main__":
    main()
