"""ResNet50 transfer-learning model for 3-class image classification."""

from src.config import INPUT_SHAPE, LEARNING_RATE, NUM_CLASSES


def build_model(
    num_classes=NUM_CLASSES,
    input_shape=INPUT_SHAPE,
    learning_rate=LEARNING_RATE,
    trainable_base=False,
):
    """Build and compile the ResNet50 model.

    Images supplied to the model are scaled to the 0-1 range by the data
    pipeline. They are converted back to 0-255 inside the model so that
    Keras' ResNet50 preprocessing can be applied correctly.
    """
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(255.0)(inputs)
    x = layers.Lambda(preprocess_input, name="resnet50_preprocessing")(x)

    base_model = ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base_model.trainable = trainable_base
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="lung_colon_resnet50")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
