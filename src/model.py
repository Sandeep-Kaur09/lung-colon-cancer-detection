"""ResNet50 transfer-learning model.

Architecture follows Sandeep Kaur's code: ImageNet ResNet50 base with the
top removed and frozen, global average pooling, a 256-unit ReLU dense
layer, 0.5 dropout, and a 3-class softmax output.
"""

from src.config import (
    DENSE_UNITS,
    DROPOUT_RATE,
    INPUT_SHAPE,
    LEARNING_RATE,
    NUM_CLASSES,
)


def build_model(
    num_classes=NUM_CLASSES,
    input_shape=INPUT_SHAPE,
    learning_rate=LEARNING_RATE,
    dense_units=DENSE_UNITS,
    dropout_rate=DROPOUT_RATE,
    trainable_base=False,
):
    """Build and compile the ResNet50 classifier."""
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = trainable_base

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(dense_units, activation="relu")(x)
    x = Dropout(dropout_rate)(x)
    predictions = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
