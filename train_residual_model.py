import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from residual_model import build_residual_model

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

tf.keras.utils.set_random_seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent

outputs_dir = BASE_DIR / "outputs"
models_dir = BASE_DIR / "models"

outputs_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)

dataset_path = outputs_dir / "augmented_dataset.npz"

# ==========================================
# LOAD AUGMENTED DATASET
# ==========================================

print("Loading augmented dataset...")

with np.load(dataset_path) as data:

    X_train = data["X_train"].astype(np.float32) / 255.0
    Y_train = data["Y_train"].astype(np.float32) / 255.0

    X_val = data["X_val"].astype(np.float32) / 255.0
    Y_val = data["Y_val"].astype(np.float32) / 255.0

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("Input shape:", X_train.shape)
print("Target shape:", Y_train.shape)

# ==========================================
# BUILD RESIDUAL CNN
# ==========================================

model = build_residual_model()

print("\nResidual CNN loaded successfully!")
print("Trainable parameters:", model.count_params())

# ==========================================
# TRAINING CALLBACKS
# ==========================================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.000001,
    verbose=1
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(
        models_dir / "residual_best_model.keras"
    ),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    str(outputs_dir / "residual_training_log.csv")
)

# ==========================================
# TRAIN ADVANCED MODEL
# ==========================================

print("\n========================================")
print("STARTING ADVANCED RESIDUAL CNN TRAINING")
print("========================================\n")

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    epochs=50,
    batch_size=2,
    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint,
        csv_logger
    ],
    verbose=1
)

# ==========================================
# SAVE FINAL TRAINED MODEL
# ==========================================

model.save(
    str(
        models_dir /
        "residual_enhancement_model.keras"
    )
)

print("\nAdvanced model saved successfully!")

# ==========================================
# TRAINING PERFORMANCE GRAPH
# ==========================================

epochs = range(
    1,
    len(history.history["loss"]) + 1
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

# Combined loss graph
axes[0].plot(
    epochs,
    history.history["loss"],
    label="Training Loss"
)

axes[0].plot(
    epochs,
    history.history["val_loss"],
    label="Validation Loss"
)

axes[0].set_title("Residual CNN Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Combined MAE + SSIM Loss")
axes[0].legend()
axes[0].grid(True)

# MAE graph
axes[1].plot(
    epochs,
    history.history["mae"],
    label="Training MAE"
)

axes[1].plot(
    epochs,
    history.history["val_mae"],
    label="Validation MAE"
)

axes[1].set_title("Mean Absolute Error")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE")
axes[1].legend()
axes[1].grid(True)

plt.suptitle(
    "Advanced Residual CNN Training Performance",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    outputs_dir / "residual_training_graph.png",
    dpi=150
)

# ==========================================
# FINAL TRAINING SUMMARY
# ==========================================

print("\n========================================")
print("RESIDUAL CNN TRAINING COMPLETED")
print("========================================")

print("Training samples:", len(X_train))
print("Epochs completed:", len(history.history["loss"]))

print(
    "Best validation loss:",
    min(history.history["val_loss"])
)

print("\nModel saved successfully!")
print("Training graph saved successfully!")
print("Training log saved successfully!")

print("========================================")

plt.show()