import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D


def build_model():

    model = Sequential([

        # Input image
        Input(shape=(256, 256, 3)),

        # Feature extraction
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        # Deep feature extraction
        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        # Image reconstruction
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        # Enhanced output image
        Conv2D(
            3,
            (3, 3),
            activation="sigmoid",
            padding="same"
        )
    ])

    # Compile the model
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

    print("\nCNN model created successfully!")