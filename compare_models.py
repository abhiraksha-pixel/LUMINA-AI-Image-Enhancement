import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import csv

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

models_dir = BASE_DIR / "models"
outputs_dir = BASE_DIR / "outputs"

comparison_dir = outputs_dir / "model_comparison"
comparison_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD BOTH AI MODELS
# ==========================================

print("Loading Version 1 CNN...")

model_v1 = tf.keras.models.load_model(
    models_dir / "image_enhancement_model.keras",
    compile=False
)

print("Loading Version 2 Residual CNN...")

model_v2 = tf.keras.models.load_model(
    models_dir / "residual_enhancement_model.keras",
    compile=False
)

print("Both models loaded successfully!")

# ==========================================
# LOAD ORIGINAL TEST DATASET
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
# GENERATE AI PREDICTIONS
# ==========================================

print("\nGenerating Version 1 predictions...")

pred_v1 = model_v1.predict(
    X_test,
    batch_size=2
)

print("\nGenerating Version 2 predictions...")

pred_v2 = model_v2.predict(
    X_test,
    batch_size=2
)

pred_v1 = np.clip(pred_v1, 0, 1)
pred_v2 = np.clip(pred_v2, 0, 1)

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
# EVALUATE ALL TEST IMAGES
# ==========================================

results = []

for i in range(len(X_test)):

    original = Y_test[i]
    degraded = X_test[i]

    v1 = pred_v1[i]
    v2 = pred_v2[i]

    result = {
        "Image": str(filenames[i]),

        "Degraded_PSNR": calculate_psnr(
            original, degraded
        ),

        "V1_PSNR": calculate_psnr(
            original, v1
        ),

        "V2_PSNR": calculate_psnr(
            original, v2
        ),

        "Degraded_SSIM": calculate_ssim(
            original, degraded
        ),

        "V1_SSIM": calculate_ssim(
            original, v1
        ),

        "V2_SSIM": calculate_ssim(
            original, v2
        ),

        "Original_Sharpness": calculate_sharpness(
            original
        ),

        "Degraded_Sharpness": calculate_sharpness(
            degraded
        ),

        "V1_Sharpness": calculate_sharpness(v1),

        "V2_Sharpness": calculate_sharpness(v2)
    }

    results.append(result)

    # Save enhanced Version 2 image

    enhanced = (v2 * 255).astype(np.uint8)

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(
        str(
            comparison_dir /
            f"V2_{filenames[i]}"
        ),
        enhanced
    )

# ==========================================
# SAVE EVALUATION RESULTS
# ==========================================

with open(
    outputs_dir / "model_comparison_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# ==========================================
# CALCULATE AVERAGE PERFORMANCE
# ==========================================

def average(metric):

    return np.mean([
        row[metric] for row in results
    ])


psnr_values = [
    average("Degraded_PSNR"),
    average("V1_PSNR"),
    average("V2_PSNR")
]

ssim_values = [
    average("Degraded_SSIM"),
    average("V1_SSIM"),
    average("V2_SSIM")
]

sharpness_values = [
    average("Original_Sharpness"),
    average("Degraded_Sharpness"),
    average("V1_Sharpness"),
    average("V2_Sharpness")
]

# ==========================================
# PRINT PERFORMANCE COMPARISON
# ==========================================

print("\n========================================")
print("MODEL PERFORMANCE COMPARISON")
print("========================================")

print("\nAVERAGE PSNR")

print(f"Degraded Image : {psnr_values[0]:.2f} dB")
print(f"Version 1 CNN  : {psnr_values[1]:.2f} dB")
print(f"Version 2 CNN  : {psnr_values[2]:.2f} dB")

print("\nAVERAGE SSIM")

print(f"Degraded Image : {ssim_values[0]:.4f}")
print(f"Version 1 CNN  : {ssim_values[1]:.4f}")
print(f"Version 2 CNN  : {ssim_values[2]:.4f}")

print("\nAVERAGE SHARPNESS")

print(f"Original Image : {sharpness_values[0]:.2f}")
print(f"Degraded Image : {sharpness_values[1]:.2f}")
print(f"Version 1 CNN  : {sharpness_values[2]:.2f}")
print(f"Version 2 CNN  : {sharpness_values[3]:.2f}")

# ==========================================
# DISPLAY IMAGE COMPARISON
# ==========================================

num_images = min(3, len(X_test))

fig, axes = plt.subplots(
    num_images,
    4,
    figsize=(16, 4 * num_images),
    squeeze=False
)

for i in range(num_images):

    images = [
        Y_test[i],
        X_test[i],
        pred_v1[i],
        pred_v2[i]
    ]

    titles = [
        "Original Image",

        f"Degraded Image\n"
        f"PSNR: {results[i]['Degraded_PSNR']:.2f} dB\n"
        f"SSIM: {results[i]['Degraded_SSIM']:.4f}",

        f"Version 1 CNN\n"
        f"PSNR: {results[i]['V1_PSNR']:.2f} dB\n"
        f"SSIM: {results[i]['V1_SSIM']:.4f}",

        f"Version 2 Residual CNN\n"
        f"PSNR: {results[i]['V2_PSNR']:.2f} dB\n"
        f"SSIM: {results[i]['V2_SSIM']:.4f}"
    ]

    for j in range(4):

        axes[i, j].imshow(images[j])
        axes[i, j].set_title(titles[j], fontsize=11)
        axes[i, j].axis("off")

fig.suptitle(
    "AI Image Enhancement - V1 vs V2 Comparison",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95],
    h_pad=3.0
)

plt.savefig(
    outputs_dir / "v1_vs_v2_comparison.png",
    dpi=150
)

# ==========================================
# PERFORMANCE COMPARISON GRAPHS
# ==========================================

fig2, axes2 = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

labels = ["Degraded", "CNN V1", "CNN V2"]

colors = [
    "#ef4444",
    "#3b82f6",
    "#22c55e"
]

# PSNR graph

bars = axes2[0].bar(
    labels,
    psnr_values,
    color=colors
)

axes2[0].bar_label(bars, fmt="%.2f")
axes2[0].set_title("Average PSNR")
axes2[0].set_ylabel("PSNR (dB)")
axes2[0].set_ylim(0, max(psnr_values) * 1.2)

# SSIM graph

bars = axes2[1].bar(
    labels,
    ssim_values,
    color=colors
)

axes2[1].bar_label(bars, fmt="%.4f")
axes2[1].set_title("Average SSIM")
axes2[1].set_ylim(0, 1.1)

# Sharpness graph

bars = axes2[2].bar(
    ["Original", "Degraded", "V1", "V2"],
    sharpness_values,
    color=["#64748b"] + colors
)

axes2[2].bar_label(bars, fmt="%.1f")
axes2[2].set_title("Average Sharpness")
axes2[2].set_ylabel("Laplacian Variance")

axes2[2].set_ylim(
    0,
    max(sharpness_values) * 1.2
)

fig2.suptitle(
    "AI Model Performance Analysis",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.93])

plt.savefig(
    outputs_dir / "model_performance_comparison.png",
    dpi=150
)

print("\n========================================")
print("MODEL EVALUATION COMPLETED")
print("========================================")

print("Comparison images saved!")
print("Performance graphs saved!")
print("CSV evaluation report saved!")

print("========================================")

plt.show()