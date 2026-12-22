import pytest

from src.plots import plot_confusion_matrix, plot_results


class FakeHistory:
    history = {
        "accuracy": [0.80, 0.90],
        "val_accuracy": [0.78, 0.88],
        "loss": [0.50, 0.30],
        "val_loss": [0.55, 0.35],
    }


def test_plot_results_can_save_png(tmp_path):
    output = tmp_path / "lung_training.png"
    figure = plot_results(FakeHistory(), "Lung", save_path=output)
    assert output.exists()
    assert output.stat().st_size > 0
    figure.clear()


def test_plot_confusion_matrix_validates_shape():
    with pytest.raises(ValueError):
        plot_confusion_matrix([[1, 0]], ["a", "b", "c"], "Lung")
