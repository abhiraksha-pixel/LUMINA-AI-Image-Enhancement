
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import io

from PIL import Image, ImageOps
from pathlib import Path

from src.full_resolution_enhancement import (
    enhance_full_resolution,
    adaptive_sharpen
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Image Enhancement Studio",
    page_icon="📸",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ==========================================
# CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    min-height: 45px;
}

.stDownloadButton > button {
    background-color: #15803d;
    color: white;
    border-radius: 10px;
    border: none;
}

.hero {
    padding: 30px;
    border-radius: 16px;
    background: linear-gradient(
        120deg, #172554, #312e81
    );
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin: 0;
}

.hero p {
    color: #cbd5e1;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD AI MODELS
# ==========================================

@st.cache_resource
def load_ai_model(model_name):

    if model_name == "Basic CNN - V1":

        path = (
            MODELS_DIR /
            "image_enhancement_model.keras"
        )

    else:

        path = (
            MODELS_DIR /
            "residual_enhancement_model.keras"
        )

    return tf.keras.models.load_model(
        path,
        compile=False
    )


# ==========================================
# IMAGE UTILITY FUNCTIONS
# ==========================================

def to_uint8(image):

    return np.round(
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)


def image_to_bytes(image):

    buffer = io.BytesIO()

    Image.fromarray(
        to_uint8(image)
    ).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def calculate_psnr(original, enhanced):

    return float(
        tf.image.psnr(
            original,
            enhanced,
            max_val=1.0
        ).numpy()
    )


def calculate_ssim(original, enhanced):

    if min(original.shape[:2]) < 11:
        return None

    return float(
        tf.image.ssim(
            original,
            enhanced,
            max_val=1.0
        ).numpy()
    )


def calculate_sharpness(image):

    gray = cv2.cvtColor(
        to_uint8(image),
        cv2.COLOR_RGB2GRAY
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


# ==========================================
# BLUR AND NOISE SIMULATION
# ==========================================

def simulate_degradation(
    image,
    blur_size,
    noise_level
):

    blurred = cv2.GaussianBlur(
        image,
        (blur_size, blur_size),
        0
    )

    rng = np.random.default_rng(42)

    noise = rng.normal(
        0,
        noise_level / 255.0,
        blurred.shape
    )

    degraded = np.clip(
        blurred + noise,
        0,
        1
    )

    return degraded.astype(np.float32)


# ==========================================
# QUICK AI ENHANCEMENT
# ==========================================

def quick_enhance(image, model):

    resized = cv2.resize(
        image,
        (256, 256),
        interpolation=cv2.INTER_AREA
    )

    prediction = model(
        resized[np.newaxis, ...],
        training=False
    ).numpy()[0]

    return np.clip(prediction, 0, 1)


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>📸 AI Image Enhancement Studio</h1>
    <p>
    Deep Residual Learning | Adaptive Sharpening |
    Full-Resolution Image Restoration
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

with st.sidebar:

    st.title("⚙️ Enhancement Settings")

    model_name = st.selectbox(
        "Select AI Model",
        [
            "Advanced Residual CNN - V2",
            "Basic CNN - V1"
        ]
    )

    processing_mode = st.radio(
        "Processing Resolution",
        [
            "Full Resolution",
            "Quick Enhancement (256 × 256)"
        ]
    )

    operation_mode = st.radio(
        "Operation Mode",
        [
            "Enhance Uploaded Image",
            "Simulate Blur and Noise"
        ]
    )

    st.divider()

    ai_strength = st.slider(
        "AI Enhancement Strength",
        min_value=0,
        max_value=100,
        value=80,
        step=5
    )

    enable_sharpening = st.checkbox(
        "Enable Adaptive Sharpening",
        value=True
    )

    sharpening_strength = st.slider(
        "Sharpening Strength",
        min_value=0.0,
        max_value=2.0,
        value=0.8,
        step=0.1,
        disabled=not enable_sharpening
    )

    st.divider()

    blur_size = 7
    noise_level = 15

    if operation_mode == "Simulate Blur and Noise":

        st.subheader("Degradation Settings")

        blur_size = st.slider(
            "Blur Intensity",
            min_value=1,
            max_value=15,
            value=7,
            step=2
        )

        noise_level = st.slider(
            "Noise Intensity",
            min_value=0,
            max_value=50,
            value=15
        )

    st.divider()

    st.success("AI Model Ready")

    st.caption(
        "TensorFlow • OpenCV • Streamlit"
    )


# ==========================================
# MAIN DASHBOARD TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "🖼️ Image Enhancement",
    "📊 Model Performance",
    "ℹ️ About Project"
])


# ==========================================
# TAB 1: IMAGE ENHANCEMENT
# ==========================================

with tab1:

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:

        try:

            pil_image = ImageOps.exif_transpose(
                Image.open(uploaded_file)
            ).convert("RGB")

            original = (
                np.array(pil_image)
                .astype(np.float32) / 255.0
            )

        except Exception as error:

            st.error(f"Unable to open image: {error}")
            st.stop()

        height, width = original.shape[:2]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Original Width",
            f"{width} px"
        )

        c2.metric(
            "Original Height",
            f"{height} px"
        )

        c3.metric(
            "Image Resolution",
            f"{width * height / 1e6:.2f} MP"
        )

        if processing_mode == "Full Resolution":

            working_image = original.copy()

            if width * height > 12000000:

                st.warning(
                    "Large image detected. Full-resolution "
                    "processing may require substantial "
                    "memory and processing time."
                )

        else:

            working_image = cv2.resize(
                original,
                (256, 256),
                interpolation=cv2.INTER_AREA
            )

        if operation_mode == "Simulate Blur and Noise":

            input_image = simulate_degradation(
                working_image,
                blur_size,
                noise_level
            )

        else:

            input_image = working_image.copy()

        st.image(
            to_uint8(input_image),
            caption="Input Image Preview",
            width=450
        )

        # Track settings to prevent stale results

        settings_key = (
            uploaded_file.getvalue(),
            model_name,
            processing_mode,
            operation_mode,
            ai_strength,
            enable_sharpening,
            sharpening_strength,
            blur_size,
            noise_level
        )

        if st.button(
            "🚀 Enhance Image",
            width="stretch"
        ):

            progress_bar = st.progress(
                0,
                text="Preparing AI model..."
            )

            try:

                strength = ai_strength / 100.0

                if strength == 0:

                    ai_output = input_image.copy()

                else:

                    model = load_ai_model(model_name)

                    if processing_mode == "Full Resolution":

                        def update_progress(value):

                            progress_bar.progress(
                                min(90, int(value * 90)),
                                text=(
                                    "Processing image patches: "
                                    f"{value * 100:.0f}%"
                                )
                            )

                        ai_output = enhance_full_resolution(
                            input_image,
                            model,
                            tile_size=256,
                            overlap=64,
                            progress_callback=update_progress
                        )

                    else:

                        ai_output = quick_enhance(
                            input_image,
                            model
                        )

                progress_bar.progress(
                    95,
                    text="Applying final enhancement..."
                )

                # Adjustable AI blending

                enhanced = (
                    strength * ai_output +
                    (1 - strength) * input_image
                )

                enhanced = np.clip(
                    enhanced,
                    0,
                    1
                )

                # Optional adaptive sharpening

                if enable_sharpening:

                    enhanced = adaptive_sharpen(
                        enhanced,
                        sharpening_strength
                    )

                enhanced = np.clip(
                    enhanced,
                    0,
                    1
                )

                st.session_state["enhanced_image"] = enhanced

                st.session_state["result_settings"] = (
                    settings_key
                )

                progress_bar.progress(
                    100,
                    text="Enhancement completed!"
                )

                st.success(
                    "Image enhanced successfully!"
                )

            except Exception as error:

                progress_bar.empty()

                st.error(
                    f"Enhancement failed: {error}"
                )

        # ======================================
        # DISPLAY ENHANCED RESULTS
        # ======================================

        if (
            "enhanced_image" in st.session_state
            and st.session_state.get(
                "result_settings"
            ) == settings_key
        ):

            enhanced = st.session_state[
                "enhanced_image"
            ]

            st.divider()

            st.subheader("🔍 Image Comparison")

            if operation_mode == "Simulate Blur and Noise":

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.image(
                        to_uint8(working_image),
                        caption="Original Image",
                        width="stretch"
                    )

                with col2:

                    st.image(
                        to_uint8(input_image),
                        caption="Degraded Image",
                        width="stretch"
                    )

                with col3:

                    st.image(
                        to_uint8(enhanced),
                        caption="AI Enhanced Image",
                        width="stretch"
                    )

            else:

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        to_uint8(input_image),
                        caption="Before Enhancement",
                        width="stretch"
                    )

                with col2:

                    st.image(
                        to_uint8(enhanced),
                        caption="After Enhancement",
                        width="stretch"
                    )

            # ==================================
            # IMAGE QUALITY METRICS
            # ==================================

            st.divider()

            st.subheader("📈 Image Quality Analysis")

            sharp_before = calculate_sharpness(
                input_image
            )

            sharp_after = calculate_sharpness(
                enhanced
            )

            if operation_mode == "Simulate Blur and Noise":

                psnr_before = calculate_psnr(
                    working_image,
                    input_image
                )

                psnr_after = calculate_psnr(
                    working_image,
                    enhanced
                )

                ssim_before = calculate_ssim(
                    working_image,
                    input_image
                )

                ssim_after = calculate_ssim(
                    working_image,
                    enhanced
                )

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Enhanced PSNR",
                    f"{psnr_after:.2f} dB",
                    (
                        f"{psnr_after - psnr_before:+.2f} dB"
                        if np.isfinite(psnr_after - psnr_before)
                        else None
                    )
                )

                if ssim_after is not None:

                    m2.metric(
                        "Enhanced SSIM",
                        f"{ssim_after:.4f}",
                        f"{ssim_after - ssim_before:+.4f}"
                    )

                else:

                    m2.metric(
                        "Enhanced SSIM",
                        "Unavailable"
                    )

                m3.metric(
                    "Sharpness Score",
                    f"{sharp_after:.2f}",
                    f"{sharp_after - sharp_before:+.2f}",
                    delta_color="off"
                )

            else:

                m1, m2 = st.columns(2)

                m1.metric(
                    "Input Sharpness",
                    f"{sharp_before:.2f}"
                )

                m2.metric(
                    "Enhanced Sharpness",
                    f"{sharp_after:.2f}"
                )

                st.info(
                    "PSNR and SSIM require a clean reference "
                    "image and are available in simulation mode."
                )

            st.caption(
                "Sharpness is measured using Laplacian "
                "variance. Noise can also increase this score."
            )

            # ==================================
            # OUTPUT INFORMATION
            # ==================================

            out_h, out_w = enhanced.shape[:2]

            st.divider()

            st.subheader("💾 Download Enhanced Image")

            d1, d2, d3 = st.columns(3)

            d1.metric(
                "Output Width",
                f"{out_w} px"
            )

            d2.metric(
                "Output Height",
                f"{out_h} px"
            )

            d3.metric(
                "Output Format",
                "PNG"
            )

            st.download_button(
                label="⬇️ Download Enhanced Image",
                data=image_to_bytes(enhanced),
                file_name=(
                    f"{Path(uploaded_file.name).stem}"
                    "_enhanced.png"
                ),
                mime="image/png",
                width="stretch"
            )

    else:

        st.info(
            "Upload a photograph to begin AI enhancement."
        )


# ==========================================
# TAB 2: MODEL PERFORMANCE
# ==========================================

with tab2:

    st.header("AI Model Performance Analysis")

    p1, p2, p3, p4 = st.columns(4)

    p1.metric(
        "Training Samples",
        "400",
        "8× augmentation"
    )

    p2.metric(
        "V2 Parameters",
        "75,747"
    )

    p3.metric(
        "Average V2 PSNR",
        "23.18 dB",
        "+1.42 dB vs V1"
    )

    p4.metric(
        "Average V2 SSIM",
        "0.6671",
        "+0.0677 vs V1"
    )

    st.caption(
        "V1 and V2 benchmark results from the "
        "same 10 held-out test images."
    )

    st.divider()

    performance_images = [
        (
            "Advanced Residual CNN Training",
            "residual_training_graph.png"
        ),
        (
            "Version 1 vs Version 2 Performance",
            "model_performance_comparison.png"
        ),
        (
            "AI Model Image Comparison",
            "v1_vs_v2_comparison.png"
        ),
        (
            "Hybrid AI Enhancement",
            "hybrid_comparison.png"
        ),
        (
            "Full-Resolution Enhancement Demo",
            "full_resolution_comparison.png"
        )
    ]

    for title, filename in performance_images:

        st.subheader(title)

        path = OUTPUTS_DIR / filename

        if path.exists():

            st.image(
                str(path),
                width="stretch"
            )

        else:

            st.warning(
                f"Graph not found: {filename}"
            )

        st.divider()


# ==========================================
# TAB 3: ABOUT PROJECT
# ==========================================

with tab3:

    st.header("About AI Image Enhancement Studio")

    st.markdown("""
    ### Project Overview

    An AI-powered image restoration system developed
    using deep learning and digital image processing
    techniques to reduce noise, improve image clarity
    and preserve image resolution.

    ### Core Technologies

    - Python
    - TensorFlow and Keras
    - OpenCV
    - NumPy
    - Streamlit
    - Matplotlib
    - Pillow

    ### AI Architecture

    - Basic Convolutional Neural Network
    - Deep Residual Convolutional Neural Network
    - Four residual blocks
    - Global skip connection
    - Combined MAE and SSIM loss function

    ### Advanced Features

    - AI-based noise removal
    - Image restoration
    - Adaptive edge sharpening
    - Adjustable enhancement intensity
    - Overlapping tiled image processing
    - Original resolution preservation
    - Image quality evaluation
    - Interactive image comparison

    ### Limitations

    The model was trained using a small augmented
    dataset with simulated blur and noise.
    Results may vary for real-world photographs.
    Severely blurred images cannot always be fully
    restored. Excessive sharpening may amplify
    noise or create visible artifacts.

    ### Application Areas

    - Digital photography
    - Image restoration
    - Multimedia applications
    - Computer vision preprocessing
    - Educational AI research
    """)

st.divider()

st.caption(
    "AI Image Enhancement Studio | "
    "Deep Learning & Digital Image Processing"
)
