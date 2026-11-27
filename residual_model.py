import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    Add,
    Activation,
    ReLU
)


# ==========================================
# COMBINED LOSS FUNCTION
# ==========================================

def combined_loss(y_true, y_pred):

    mae_loss = tf.reduce_mean(
        tf.abs(y_true - y_pred)
    )

    ssim_loss = 1.0 - tf.reduce_mean(
        tf.image.ssim(
            y_true,
            y_pred,
            max_val=1.0
        )
    )

    return 0.8 * mae_loss + 0.2 * ssim_loss


# ==========================================
# RESIDUAL BLOCK
# ==========================================

def residual_block(x, filters=32):

    shortcut = x

    x = Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    x = Conv2D(
        filters,
        (3, 3),
        padding="same"
    )(x)

    x = Add()([shortcut, x])

    x = Activation("relu")(x)

    return x


# ==========================================
# BUILD ADVANCED CNN MODEL
# ==========================================

def build_residual_model():

    inputs = Input(
        shape=(256, 256, 3)
    )

    # Initial feature extraction
    x = Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    )(inputs)

    # Deep residual learning
    for _ in range(4):

        x = residual_block(x, 32)

    # Learn image correction
    correction = Conv2D(
        3,
        (3, 3),
        padding="same",
        kernel_initializer="zeros",
        bias_initializer="zeros"
    )(x)

    # Global skip connection
    outputs = Add()([
        inputs,
        correction
    ])

    # Keep pixel values between 0 and 1
    outputs = ReLU(
        max_value=1.0
    )(outputs)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="Residual_Image_Enhancement"
    )

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss=combined_loss,
        metrics=["mae"]
    )

    return model


# ==========================================
# TEST MODEL
# ==========================================

if __name__ == "__main__":

    model = build_residual_model()

    model.summary()

    print("\n========================================")

    print("Advanced Residual CNN created successfully!")

    print("Total parameters:", model.count_params())

    print("========================================")