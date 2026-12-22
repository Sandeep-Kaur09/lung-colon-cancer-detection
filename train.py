"""Train the Lung and Colon ResNet50 models.

Defaults are Sandeep Kaur's project settings: 224x224 images, batch size
32, 10 epochs, Adam learning rate 0.001, and 3 classes.
"""

import argparse
from pathlib import Path

from src.config import BATCH_SIZE, DATASETS, EPOCHS
from src.model import build_model
from src.preprocessing import load_data


def train_model(name, train_data, val_data, epochs=EPOCHS, output_dir="."):
    """Train one model, save it as ``<name>_cancer_model.keras``, and return it."""
    model = build_model()
    print(f"\nTraining {name} Cancer Detection Model")
    history = model.fit(train_data, validation_data=val_data, epochs=epochs)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{name.lower()}_cancer_model.keras"
    model.save(model_path)
    print(f"Saved model to {model_path}")
    return model, history


def train_dataset(name, paths, epochs=EPOCHS, batch_size=BATCH_SIZE, output_dir="."):
    """Load one dataset, train its model, and return model, history, and test data."""
    print(f"\nStarting {name} Cancer Detection")
    train_data, val_data, test_data = load_data(
        paths["train"], paths["test"], batch_size=batch_size
    )
    model, history = train_model(
        name, train_data, val_data, epochs=epochs, output_dir=output_dir
    )
    return model, history, test_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS, "all"],
        default="all",
        help="Train Lung, Colon, or both models (default: all).",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    selected = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}
    for name, paths in selected.items():
        train_dataset(
            name,
            paths,
            epochs=args.epochs,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        )
    print("\nCancer Detection Model Training Completed!")


if __name__ == "__main__":
    main()
