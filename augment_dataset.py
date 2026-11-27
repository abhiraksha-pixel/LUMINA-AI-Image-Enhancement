import cv2
import numpy as np

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

processed_dir = BASE_DIR / "dataset" / "processed"
low_quality_dir = BASE_DIR / "dataset" / "low_quality"

outputs_dir = BASE_DIR / "outputs"
outputs_dir.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

X = []
Y = []
filenames = []

# ==========================================
# LOAD ORIGINAL IMAGE PAIRS
# ==========================================

print("Loading original dataset...")

for file in sorted(processed_dir.glob("image_*.png")):

    clean = cv2.imread(str(file))

    degraded = cv2.imread(
        str(low_quality_dir / file.name)
    )

    if clean is None or degraded is None:
        continue

    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    degraded = cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)

    X.append(degraded)
    Y.append(clean)
    filenames.append(file.name)

X = np.array(X)
Y = np.array(Y)
filenames = np.array(filenames)

print("Total original image pairs:", len(X))

# ==========================================
# REPRODUCE VERSION 1 DATASET SPLIT
# ==========================================

indices = np.random.default_rng(42).permutation(len(X))

X = X[indices]
Y = Y[indices]
filenames = filenames[indices]

train_end = round(len(X) * 0.70)
val_end = train_end + round(len(X) * 0.15)

X_train = X[:train_end]
Y_train = Y[:train_end]

X_val = X[train_end:val_end]
Y_val = Y[train_end:val_end]

# Verify that the original test split is unchanged
with np.load(outputs_dir / "test_dataset.npz") as test:

    if not np.array_equal(
        filenames[val_end:], test["filenames"]
    ):
        raise ValueError("Test dataset split mismatch.")

# ==========================================
# IMAGE DEGRADATION FUNCTION
# ==========================================

def degrade_image(image):

    # Occasionally include clean images
    # to teach the model detail preservation
    if rng.random() < 0.10:
        return image.copy()

    blur_size = int(rng.choice([1, 3, 5, 7]))

    blurred = cv2.GaussianBlur(
        image,
        (blur_size, blur_size),
        0
    )

    noise_level = rng.uniform(0, 25)

    noise = rng.normal(
        0,
        noise_level,
        blurred.shape
    )

    degraded = np.clip(
        blurred.astype(np.float32) + noise,
        0,
        255
    ).astype(np.uint8)

    return degraded


# ==========================================
# DATA AUGMENTATION
# ==========================================

X_augmented = []
Y_augmented = []

print("\nGenerating augmented training images...")

for i, clean in enumerate(Y_train):

    # Preserve original training pair
    X_augmented.append(X_train[i])
    Y_augmented.append(clean)

    # Generate seven additional variations
    for j in range(7):

        augmented = clean.copy()

        # Horizontal flipping
        if rng.random() > 0.5:
            augmented = cv2.flip(augmented, 1)

        # Vertical flipping
        if rng.random() > 0.5:
            augmented = cv2.flip(augmented, 0)

        # Random rotation
        angle = int(rng.choice([0, 1, 2, 3]))

        augmented = np.rot90(
            augmented,
            angle
        ).copy()

        # Generate corresponding degraded image
        degraded = degrade_image(augmented)

        X_augmented.append(degraded)
        Y_augmented.append(augmented)

    print(
        f"Processed image {i+1}/{len(Y_train)}"
    )

# ==========================================
# CONVERT TO NUMPY ARRAYS
# ==========================================

X_augmented = np.array(
    X_augmented,
    dtype=np.uint8
)

Y_augmented = np.array(
    Y_augmented,
    dtype=np.uint8
)

# ==========================================
# SAVE AUGMENTED DATASET
# ==========================================

print("\nSaving augmented dataset...")

np.savez_compressed(
    outputs_dir / "augmented_dataset.npz",

    X_train=X_augmented,
    Y_train=Y_augmented,

    X_val=X_val,
    Y_val=Y_val
)

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========================================")
print("DATA AUGMENTATION COMPLETED")
print("========================================")

print("Original training images:", len(X_train))
print("Augmented training images:", len(X_augmented))
print("Validation images:", len(X_val))
print("Testing images:", len(X[val_end:]))

print("\nDataset saved successfully!")
print("File: outputs/augmented_dataset.npz")

print("========================================")