import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

models_dir = BASE_DIR / "models"
outputs_dir = BASE_DIR / "outputs"

hybrid_dir = outputs_dir / "hybrid_images"
hybrid_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD ADVANCED AI MODEL
# ==========================================

print("Loading Advanced Residual CNN...")

model = tf.keras.models.load_model(
    models_dir / "residual_enhancement_model.keras",
    compile=False
)

print("Model loaded successfully!")

# ==========================================
# ADAPTIVE SHARPENING
# ==========================================

def adaptive_sharpen(image, strength=0.8):

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=1.0
    )

    details = image - blurred

    # Reduce sharpening in smooth regions
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    edge_x = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    edge_y = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    edge_strength = np.sqrt(
        edge_x ** 2 + edge_y ** 2
    )

    edge_mask = np.clip(
        edge_strength / 0.4,
        0,
        1
    )

    edge_mask = cv2.GaussianBlur(
        edge_mask,
        (3, 3),
        0
    )

    edge_mask = edge_mask[:, :, np.newaxis]

    sharpened = (
        image +
        strength * details * edge_mask
    )

    return np.clip(sharpened, 0, 1)


# ==========================================
# HYBRID AI ENHANCEMENT
# ==========================================

def hybrid_enhance(
    original_input,
    ai_output,
    enhancement_strength=0.95,
    sharpening_strength=0.8
):

    # Blend AI output with input image
    blended = (
        enhancement_strength * ai_output +
        (1 - enhancement_strength) * original_input
    )

    # Apply adaptive sharpening
    enhanced = adaptive_sharpen(
        blended,
        sharpening_strength
    )

    return np.clip(enhanced, 0, 1)


# ==========================================
# IMAGE QUALITY METRICS
# ==========================================

def calculate_psnr(original, predicted):

    return float(
        tf.image.psnr(
            original,
            predicted,
            max_val=1.0
        ).numpy()
    )


def calculate_ssim(original, predicted):

    return float(
        tf.image.ssim(
            original,
            predicted,
            max_val=1.0
        ).numpy()
    )


def calculate_sharpness(image):

    image = np.clip(
        image * 255,
        0,
        255
    ).astype(np.uint8)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


# ==========================================
# LOAD TEST DATASET
# ==========================================

with np.load(outputs_dir / "test_dataset.npz") as data:

    X_test = data["X_test"].astype(np.float32)
    Y_test = data["Y_test"].astype(np.float32)
    filenames = data["filenames"]

if X_test.max() > 1.0:
    X_test /= 255.0

if Y_test.max() > 1.0:
    Y_test /= 255.0

print("Testing images:", len(X_test))

# ==========================================
# GENERATE AI ENHANCED IMAGES
# ==========================================

print("\nGenerating AI predictions...")

ai_predictions = model.predict(
    X_test,
    batch_size=2
)

ai_predictions = np.clip(
    ai_predictions,
    0,
    1
)

# ==========================================
# APPLY HYBRID ENHANCEMENT
# ==========================================

hybrid_predictions = []

print("\nApplying adaptive sharpening...")

for i in range(len(X_test)):

    enhanced = hybrid_enhance(
        X_test[i],
        ai_predictions[i],
        enhancement_strength=0.95,
        sharpening_strength=0.8
    )

    hybrid_predictions.append(enhanced)

    save_image = (
        enhanced * 255
    ).astype(np.uint8)

    save_image = cv2.cvtColor(
        save_image,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(
        str(
            hybrid_dir /
            f"hybrid_{filenames[i]}"
        ),
        save_image
    )

    print(
        f"Enhanced image {i+1}/{len(X_test)}"
    )

hybrid_predictions = np.array(
    hybrid_predictions
)

# ==========================================
# PERFORMANCE EVALUATION
# ==========================================

ai_psnr = []
hybrid_psnr = []

ai_ssim = []
hybrid_ssim = []

ai_sharpness = []
hybrid_sharpness = []

for i in range(len(X_test)):

    ai_psnr.append(
        calculate_psnr(
            Y_test[i],
            ai_predictions[i]
        )
    )

    hybrid_psnr.append(
        calculate_psnr(
            Y_test[i],
            hybrid_predictions[i]
        )
    )

    ai_ssim.append(
        calculate_ssim(
            Y_test[i],
            ai_predictions[i]
        )
    )

    hybrid_ssim.append(
        calculate_ssim(
            Y_test[i],
            hybrid_predictions[i]
        )
    )

    ai_sharpness.append(
        calculate_sharpness(
            ai_predictions[i]
        )
    )

    hybrid_sharpness.append(
        calculate_sharpness(
            hybrid_predictions[i]
        )
    )

# ==========================================
# PRINT RESULTS
# ==========================================

print("\n========================================")
print("HYBRID ENHANCEMENT RESULTS")
print("========================================")

print("\nAVERAGE PSNR")

print(f"Residual CNN : {np.mean(ai_psnr):.2f} dB")
print(f"Hybrid AI    : {np.mean(hybrid_psnr):.2f} dB")

print("\nAVERAGE SSIM")

print(f"Residual CNN : {np.mean(ai_ssim):.4f}")
print(f"Hybrid AI    : {np.mean(hybrid_ssim):.4f}")

print("\nAVERAGE SHARPNESS")

print(f"Residual CNN : {np.mean(ai_sharpness):.2f}")
print(f"Hybrid AI    : {np.mean(hybrid_sharpness):.2f}")

# ==========================================
# VISUAL IMAGE COMPARISON
# ==========================================

num_images = min(3, len(X_test))

fig, axes = plt.subplots(
    num_images,
    4,
    figsize=(16, 12),
    squeeze=False
)

for i in range(num_images):

    images = [
        Y_test[i],
        X_test[i],
        ai_predictions[i],
        hybrid_predictions[i]
    ]

    titles = [
        "Original Image",

        "Degraded Image",

        f"Residual CNN\n"
        f"PSNR: {ai_psnr[i]:.2f} dB\n"
        f"SSIM: {ai_ssim[i]:.4f}",

        f"Hybrid AI Enhancement\n"
        f"PSNR: {hybrid_psnr[i]:.2f} dB\n"
        f"SSIM: {hybrid_ssim[i]:.4f}"
    ]

    for j in range(4):

        axes[i, j].imshow(images[j])

        axes[i, j].set_title(
            titles[j],
            fontsize=11
        )

        axes[i, j].axis("off")

fig.suptitle(
    "Hybrid AI Image Enhancement Comparison",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94],
    h_pad=3.0
)

plt.savefig(
    outputs_dir / "hybrid_comparison.png",
    dpi=150
)

print("\n========================================")
print("HYBRID ENHANCEMENT COMPLETED")
print("========================================")

print("Enhanced images saved successfully!")
print("Comparison graph saved successfully!")

print("========================================")

plt.show()