import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model and dataset paths
model_path = (
    BASE_DIR / "models" / "image_enhancement_model.keras"
)

test_path = BASE_DIR / "outputs" / "test_dataset.npz"

output_dir = BASE_DIR / "outputs" / "enhanced_images"
output_dir.mkdir(parents=True, exist_ok=True)

# Load trained CNN model
print("Loading trained CNN model...")

model = tf.keras.models.load_model(
    str(model_path),
    compile=False
)

# Load test dataset
data = np.load(test_path)

X_test = data["X_test"]
Y_test = data["Y_test"]

print("Total test images:", len(X_test))

# Generate enhanced images
print("Enhancing test images...")

predictions = model.predict(X_test, batch_size=2)
predictions = np.clip(predictions, 0, 1)

# Calculate PSNR using TensorFlow
before_psnr = tf.image.psnr(
    Y_test, X_test, max_val=1.0
).numpy()

after_psnr = tf.image.psnr(
    Y_test, predictions, max_val=1.0
).numpy()

# Calculate SSIM using TensorFlow
before_ssim = tf.image.ssim(
    Y_test, X_test, max_val=1.0
).numpy()

after_ssim = tf.image.ssim(
    Y_test, predictions, max_val=1.0
).numpy()

# Display individual results
for i in range(len(X_test)):

    plt.imsave(
        output_dir / f"enhanced_{i+1:02d}.png",
        predictions[i]
    )

    print(f"\nImage {i+1}")
    print(f"PSNR Before: {before_psnr[i]:.2f} dB")
    print(f"PSNR After : {after_psnr[i]:.2f} dB")
    print(f"SSIM Before: {before_ssim[i]:.4f}")
    print(f"SSIM After : {after_ssim[i]:.4f}")

# Display average results
print("\n========================================")
print("AI IMAGE ENHANCEMENT RESULTS")
print("========================================")

print(f"Average PSNR Before: {np.mean(before_psnr):.2f} dB")
print(f"Average PSNR After : {np.mean(after_psnr):.2f} dB")

print(f"Average SSIM Before: {np.mean(before_ssim):.4f}")
print(f"Average SSIM After : {np.mean(after_ssim):.4f}")

print("========================================")

# Display image comparison
num_images = min(3, len(X_test))

fig, axes = plt.subplots(
    num_images,
    3,
    figsize=(12, 4 * num_images),
    squeeze=False
)

for i in range(num_images):

    axes[i, 0].imshow(Y_test[i])
    axes[i, 0].set_title("Original Image")

    axes[i, 1].imshow(X_test[i])
    axes[i, 1].set_title(
        f"Low Quality\nPSNR: {before_psnr[i]:.2f} dB"
    )

    axes[i, 2].imshow(predictions[i])
    axes[i, 2].set_title(
        f"AI Enhanced\nPSNR: {after_psnr[i]:.2f} dB"
    )

    for ax in axes[i]:
        ax.axis("off")

plt.suptitle(
    "AI-Based Image Enhancement Results",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=3.0)

plt.savefig(
    BASE_DIR / "outputs" / "image_comparison.png",
    dpi=150
)

print("\nImage enhancement completed successfully!")

plt.show()