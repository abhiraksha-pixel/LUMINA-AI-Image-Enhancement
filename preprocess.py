import cv2
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Image path
image_path = BASE_DIR / "dataset" / "original" / "sample.jpg"

# Load image
image = cv2.imread(str(image_path))

if image is None:
    print("Error: Image not found!")
    exit()

# Resize image
image = cv2.resize(image, (256, 256))

# Apply Gaussian blur
blurred = cv2.GaussianBlur(image, (7, 7), 0)

# Generate Gaussian noise
noise = np.random.normal(0, 15, image.shape)

# Add noise to blurred image
noisy = np.clip(
    blurred.astype(np.float32) + noise,
    0, 255
).astype(np.uint8)

# Create output directories
processed_dir = BASE_DIR / "dataset" / "processed"
low_quality_dir = BASE_DIR / "dataset" / "low_quality"

processed_dir.mkdir(parents=True, exist_ok=True)
low_quality_dir.mkdir(parents=True, exist_ok=True)

# Save images
cv2.imwrite(str(processed_dir / "sample.png"), image)
cv2.imwrite(str(low_quality_dir / "sample.png"), noisy)

# Display images
cv2.imshow("Original Image", image)
cv2.imshow("Blurred Image", blurred)
cv2.imshow("Low Quality Image", noisy)

print("Preprocessing completed successfully!")
print("Low-quality image generated successfully!")
print("Images saved in dataset folder.")

cv2.waitKey(0)
cv2.destroyAllWindows()