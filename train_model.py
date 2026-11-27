import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from cnn_model import build_model

# Set random seed
tf.keras.utils.set_random_seed(42)

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
processed_dir = BASE_DIR / "dataset" / "processed"
low_quality_dir = BASE_DIR / "dataset" / "low_quality"

# Output directories
models_dir = BASE_DIR / "models"
outputs_dir = BASE_DIR / "outputs"

models_dir.mkdir(exist_ok=True)
outputs_dir.mkdir(exist_ok=True)

# Store image pairs
X = []
Y = []
filenames = []

print("Loading dataset...")

# Load matching image pairs
for file in sorted(processed_dir.glob("image_*.png")):

    clean = cv2.imread(str(file))
    degraded = cv2.imread(str(low_quality_dir / file.name))

    if clean is None or degraded is None:
        continue

    # Convert BGR to RGB
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    degraded = cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)

    # Normalize pixel values
    clean = clean.astype(np.float32) / 255.0
    degraded = degraded.astype(np.float32) / 255.0

    X.append(degraded)
    Y.append(clean)
    filenames.append(file.name)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)

print("Total image pairs:", len(X))

if len(X) < 10:
    raise ValueError("Not enough image pairs for training.")

# Shuffle dataset
indices = np.random.default_rng(42).permutation(len(X))

X = X[indices]
Y = Y[indices]
filenames = np.array(filenames)[indices]

# Split dataset
train_end = round(len(X) * 0.70)
val_end = train_end + round(len(X) * 0.15)

X_train = X[:train_end]
Y_train = Y[:train_end]

X_val = X[train_end:val_end]
Y_val = Y[train_end:val_end]

X_test = X[val_end:]
Y_test = Y[val_end:]

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

# Save unseen test dataset
np.savez_compressed(
    outputs_dir / "test_dataset.npz",
    X_test=X_test,
    Y_test=Y_test,
    filenames=filenames[val_end:]
)

# Build CNN model
model = build_model()

# Early stopping
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nStarting CNN training...\n")

# Train model
history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    epochs=20,
    batch_size=2,
    callbacks=[early_stop],
    verbose=1
)

# Save trained model
model.save(
    str(models_dir / "image_enhancement_model.keras")
)

print("\nModel saved successfully!")

# Plot training performance
plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Training Performance")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save training graph
plt.savefig(
    outputs_dir / "training_graph.png",
    dpi=150
)

print("\n========================================")
print("CNN training completed successfully!")
print("Trained model saved in models folder.")
print("Training graph saved in outputs folder.")
print("========================================")

plt.show()