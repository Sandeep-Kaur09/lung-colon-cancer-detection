"""Project configuration provided by Sandeep Kaur."""

MODEL_NAME = "ResNet50"
FRAMEWORK = "TensorFlow / Keras"
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 3

# Results reported by Sandeep Kaur for her project runs.
REPORTED_LUNG_ACCURACY = 0.96
REPORTED_COLON_ACCURACY = 0.93
