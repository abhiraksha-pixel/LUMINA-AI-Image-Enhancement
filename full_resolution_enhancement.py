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
original_dir = BASE_DIR / "dataset" / "original"

full_res_dir = outputs_dir / "full_resolution"

full_res_dir.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# LOAD ADVANCED AI MODEL
# ==========================================

def load_model():

    return tf.keras.models.load_model(
        models_dir / "residual_enhancement_model.keras",
        compile=False
    )


# ==========================================
# GENERATE TILE POSITIONS
# ==========================================

def tile_positions(length, tile_size, stride):

    positions = list(
        range(0, length - tile_size + 1, stride)
    )

    last = length - tile_size

    if positions[-1] != last:

        positions.append(last)

    return positions


# ==========================================
# FULL RESOLUTION AI PROCESSING
# ==========================================

def enhance_full_resolution(
    image,
    model,
    tile_size=256,
    overlap=64,
    progress_callback=None
):

    if not 0 <= overlap < tile_size:

        raise ValueError("Invalid overlap value.")

    image = image.astype(np.float32)

    height, width = image.shape[:2]

    stride = tile_size - overlap

    # Pad small images
    pad_h = max(0, tile_size - height)
    pad_w = max(0, tile_size - width)

    padded = cv2.copyMakeBorder(
        image,
        0,
        pad_h,
        0,
        pad_w,
        cv2.BORDER_REFLECT_101
    )

    padded_h, padded_w = padded.shape[:2]

    # Output and blending arrays
    output = np.zeros_like(
        padded,
        dtype=np.float32
    )

    weights = np.zeros(
        (padded_h, padded_w, 1),
        dtype=np.float32
    )

    # Smooth tile blending window
    window = np.hanning(tile_size)

    window = np.outer(
        window,
        window
    ).astype(np.float32)

    window = np.maximum(
        window,
        0.001
    )

    window = window[:, :, np.newaxis]

    y_positions = tile_positions(
        padded_h, tile_size, stride
    )

    x_positions = tile_positions(
        padded_w, tile_size, stride
    )

    total_tiles = (
        len(y_positions) * len(x_positions)
    )

    count = 0

    print("Total image patches:", total_tiles)

    # Process every overlapping patch
    for y in y_positions:

        for x in x_positions:

            patch = padded[
                y:y + tile_size,
                x:x + tile_size
            ]

            prediction = model(
                patch[np.newaxis, ...],
                training=False
            ).numpy()[0]

            prediction = np.clip(
                prediction,
                0,
                1
            )

            output[
                y:y + tile_size,
                x:x + tile_size
            ] += prediction * window

            weights[
                y:y + tile_size,
                x:x + tile_size
            ] += window

            count += 1

            print(
                f"Processing patch {count}/{total_tiles}"
            )

            if progress_callback is not None:

                progress_callback(
                    count / total_tiles
                )

    # Reconstruct full-resolution image
    output = output / np.maximum(
        weights,
        0.000001
    )

    output = output[:height, :width]

    return np.clip(output, 0, 1)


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

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    edge_x = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0
    )

    edge_y = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1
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
# COMPLETE HYBRID ENHANCEMENT
# ==========================================

def enhance_image(
    image,
    model,
    ai_strength=0.95,
    sharpening_strength=0.8,
    progress_callback=None
):

    if ai_strength == 0:

        blended = image.copy()

    else:

        ai_output = enhance_full_resolution(
            image,
            model,
            progress_callback=progress_callback
        )

        blended = (
            ai_strength * ai_output +
            (1 - ai_strength) * image
        )

    enhanced = adaptive_sharpen(
        blended,
        sharpening_strength
    )

    return np.clip(enhanced, 0, 1)


# ==========================================
# SIMULATE IMAGE DEGRADATION
# ==========================================

def degrade_image(image):

    blurred = cv2.GaussianBlur(
        image,
        (7, 7),
        0
    )

    rng = np.random.default_rng(42)

    noise = rng.normal(
        0,
        15 / 255.0,
        image.shape
    )

    degraded = np.clip(
        blurred + noise,
        0,
        1
    )

    return degraded.astype(np.float32)


# ==========================================
# SAVE IMAGE
# ==========================================

def save_image(image, path):

    image = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(str(path), image)


# ==========================================
# TEST FULL RESOLUTION ENHANCEMENT
# ==========================================

if __name__ == "__main__":

    print("Loading Advanced Residual CNN...")

    model = load_model()

    print("Model loaded successfully!")

    image_files = sorted([
        file for file in original_dir.iterdir()
        if file.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".webp"
        ]
    ])

    if not image_files:

        raise FileNotFoundError(
            "No images found in dataset/original"
        )

    # Select first original photograph
    image_path = image_files[0]

    print("\nSelected image:", image_path.name)

    original = cv2.imread(str(image_path))

    if original is None:

        raise ValueError("Unable to read image.")

    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    original = (
        original.astype(np.float32) / 255.0
    )

    height, width = original.shape[:2]

    print(f"Original resolution: {width} x {height}")

    # Limit first test to manageable size
    max_dimension = 1024

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        original = cv2.resize(
            original,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    height, width = original.shape[:2]

    print(f"Testing resolution: {width} x {height}")

    # Create degraded photograph
    degraded = degrade_image(original)

    # Enhance without further resizing
    enhanced = enhance_image(
        degraded,
        model,
        ai_strength=0.95,
        sharpening_strength=0.8
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    save_image(
        original,
        full_res_dir / "original.png"
    )

    save_image(
        degraded,
        full_res_dir / "degraded.png"
    )

    save_image(
        enhanced,
        full_res_dir / "enhanced.png"
    )

    # ======================================
    # CALCULATE IMAGE QUALITY
    # ======================================

    degraded_psnr = float(
        tf.image.psnr(
            original,
            degraded,
            max_val=1.0
        ).numpy()
    )

    enhanced_psnr = float(
        tf.image.psnr(
            original,
            enhanced,
            max_val=1.0
        ).numpy()
    )

    degraded_ssim = float(
        tf.image.ssim(
            original,
            degraded,
            max_val=1.0
        ).numpy()
    )

    enhanced_ssim = float(
        tf.image.ssim(
            original,
            enhanced,
            max_val=1.0
        ).numpy()
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 7)
    )

    axes[0].imshow(original)

    axes[0].set_title(
        f"Original Image\n{width} x {height}"
    )

    axes[1].imshow(degraded)

    axes[1].set_title(
        f"Degraded Image\n"
        f"PSNR: {degraded_psnr:.2f} dB\n"
        f"SSIM: {degraded_ssim:.4f}"
    )

    axes[2].imshow(enhanced)

    axes[2].set_title(
        f"Full Resolution AI Enhancement\n"
        f"PSNR: {enhanced_psnr:.2f} dB\n"
        f"SSIM: {enhanced_ssim:.4f}"
    )

    for ax in axes:

        ax.axis("off")

    plt.suptitle(
        "Full Resolution Hybrid AI Enhancement",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    plt.savefig(
        outputs_dir /
        "full_resolution_comparison.png",
        dpi=150
    )

    print("\n========================================")
    print("FULL RESOLUTION ENHANCEMENT COMPLETED")
    print("========================================")

    print(f"Input resolution: {width} x {height}")

    print(
        f"Output resolution: "
        f"{enhanced.shape[1]} x {enhanced.shape[0]}"
    )

    print(f"\nDegraded PSNR: {degraded_psnr:.2f} dB")
    print(f"Enhanced PSNR: {enhanced_psnr:.2f} dB")

    print(f"\nDegraded SSIM: {degraded_ssim:.4f}")
    print(f"Enhanced SSIM: {enhanced_ssim:.4f}")

    print("\nImages saved successfully!")
    print("========================================")

    plt.show()