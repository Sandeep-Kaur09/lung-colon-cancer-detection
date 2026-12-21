import argparse
import json
from pathlib import Path

from src.config import BATCH_SIZE, EPOCHS, IMAGE_SIZE, LEARNING_RATE, NUM_CLASSES
from src.model import build_model
from src.preprocessing import discover_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    classes = discover_classes(Path(args.data) / "train")
    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} class folders, found {len(classes)}: {classes}"
        )

    train_generator = ImageDataGenerator(
        rescale=1 / 255,
        rotation_range=15,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
    )
    validation_generator = ImageDataGenerator(rescale=1 / 255)

    train_data = train_generator.flow_from_directory(
        Path(args.data) / "train",
        target_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        classes=classes,
    )
    validation_data = validation_generator.flow_from_directory(
        Path(args.data) / "validation",
        target_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        classes=classes,
    )

    model = build_model(
        num_classes=NUM_CLASSES,
        learning_rate=args.learning_rate,
    )
    model.fit(train_data, validation_data=validation_data, epochs=args.epochs)

    Path("models").mkdir(exist_ok=True)
    model.save("models/cancer_classifier.keras")
    Path("models/classes.json").write_text(json.dumps(classes, indent=2))
    print("Saved ResNet50 model for classes:", classes)


if __name__ == "__main__":
    main()
