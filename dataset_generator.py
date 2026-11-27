import cv2
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
original_dir = BASE_DIR / "dataset" / "original"
processed_dir = BASE_DIR / "dataset" / "processed"
low_quality_dir = BASE_DIR / "dataset" / "low_quality"

# Create output directories
processed_dir.mkdir(parents=True, exist_ok=True)
low_quality_dir.mkdir(parents=True, exist_ok=True)

# Supported image formats
extensions = {".jpg", ".jpeg", ".png"}

# Find all images
image_files = sorted([
    file for file in original_dir.rglob("*")
    if file.is_file() and file.suffix.lower() in extensions
])

print(f"Total images found: {len(image_files)}")

rng = np.random.default_rng(42)
count = 0

for file in image_files:

    # Load original image
    image = cv2.imread(str(file))

    if image is None:
        print(f"Skipping invalid image: {file.name}")
        continue

    # Resize image
    image = cv2.resize(image, (256, 256))

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(image, (7, 7), 0)

    # Generate Gaussian noise
    noise = rng.normal(0, 15, image.shape)

    # Create degraded image
    degraded = np.clip(
        blurred.astype(np.float32) + noise,
        0, 255
    ).astype(np.uint8)

    # Generate matching filenames
    filename = f"image_{count + 1:03d}.png"

    # Save image pairs
    clean_saved = cv2.imwrite(
        str(processed_dir / filename), image
    )

    degraded_saved = cv2.imwrite(
        str(low_quality_dir / filename), degraded
    )

    if not (clean_saved and degraded_saved):
        raise IOError(f"Failed to save {filename}")

    count += 1

    print(f"Processed {count}/{len(image_files)}: {file.name}")

print("\n========================================")
print("Dataset generation completed!")
print(f"Total image pairs generated: {count}")
print("========================================")