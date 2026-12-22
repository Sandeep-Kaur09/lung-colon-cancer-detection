"""Plotting helpers for training history and evaluation results."""

from pathlib import Path


def _history_values(history, key):
    values = history.history.get(key) if hasattr(history, "history") else None
    if not values:
        raise ValueError(f"Training history does not contain '{key}'")
    return values


def plot_results(history, name, save_path=None, show=False):
    """Plot training/validation accuracy and loss, as in the original code.

    By default the figure is returned without opening a window, which makes
    the function safe to use in scripts and automated runs. Pass
    ``save_path`` to save a PNG, or ``show=True`` to display it.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(_history_values(history, "accuracy"), label="Training")
    plt.plot(_history_values(history, "val_accuracy"), label="Validation")
    plt.title(f"{name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(_history_values(history, "loss"), label="Training")
    plt.plot(_history_values(history, "val_loss"), label="Validation")
    plt.title(f"{name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return figure


def plot_confusion_matrix(matrix, class_names, name, save_path=None, show=False):
    """Plot a labelled confusion matrix for one dataset."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray(matrix)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix shape must match the class names")

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), labels=class_names, rotation=30, ha="left")
    axis.set_yticks(range(len(class_names)), labels=class_names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"{name} Confusion Matrix")

    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return figure
