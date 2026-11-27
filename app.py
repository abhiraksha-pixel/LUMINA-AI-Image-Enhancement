
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import io
import textwrap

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
    page_title="LUMINA | AI Image Enhancement Studio",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded"
)
# HTML RENDERING FIX
# HTML RENDERING FIX

def render_html(content, **kwargs):
    content = textwrap.dedent(content).strip()

    if content.startswith("<"):
        return st.html(content)

    return st.markdown(content)


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ==========================================
# PREMIUM BLACK AND GOLD THEME
# ==========================================

render_html("""
<style>

/* MAIN APPLICATION */

.stApp {
    background: #101010;
    color: #f5f0e6;
}

[data-testid="stAppViewContainer"] {
    background: #101010;
}

[data-testid="stHeader"] {
    background: rgba(16, 16, 16, 0.95);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1600px;
}

/* TYPOGRAPHY */

h1, h2, h3, h4 {
    color: #e8d5a3 !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px;
}

p, label {
    color: #e5e0d8;
}

[data-testid="stCaptionContainer"] {
    color: #a3a3a3 !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #181818;
    border-right: 1px solid #403729;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #d4af37 !important;
}

[data-testid="stSidebar"] p {
    color: #e5e0d8;
}

/* PREMIUM HEADER */

.lumina-header {
    background: linear-gradient(
        120deg,
        #181818 0%,
        #242016 60%,
        #151515 100%
    );
    border: 1px solid #594a2c;
    border-radius: 18px;
    padding: 38px;
    margin-bottom: 28px;
}

.brand-label {
    color: #d4af37;
    font-size: 13px;
    letter-spacing: 5px;
    font-weight: 600;
}

.lumina-title {
    font-family: Georgia, serif;
    font-size: clamp(36px, 6vw, 64px);
    color: #e8d5a3;
    letter-spacing: 12px;
    margin: 10px 0;
}

.lumina-subtitle {
    color: #b8b0a2;
    font-size: 15px;
    letter-spacing: 2px;
}

.lumina-description {
    color: #a3a3a3;
    font-size: 15px;
    margin-top: 18px;
}

.edition {
    display: inline-block;
    color: #d4af37;
    border: 1px solid #66532e;
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 11px;
    letter-spacing: 3px;
    margin-top: 15px;
}

/* SECTION HEADINGS */

.section-number {
    color: #d4af37;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 600;
    margin-bottom: 8px;
}

.section-title {
    color: #f5f0e6;
    font-family: Georgia, serif;
    font-size: 30px;
    margin-bottom: 10px;
}

.section-description {
    color: #a3a3a3;
    font-size: 14px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #202020, #181818
    );
    border: 1px solid #453a27;
    border-radius: 12px;
    padding: 20px;
    min-height: 110px;
}

[data-testid="stMetricLabel"] {
    color: #b8b0a2 !important;
}

[data-testid="stMetricValue"] {
    color: #d4af37 !important;
    font-weight: 500;
}

[data-testid="stMetricDelta"] {
    font-size: 13px;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        110deg, #c6a13a, #e8d5a3
    );
    color: #101010 !important;
    border: 1px solid #d4af37;
    border-radius: 8px;
    min-height: 48px;
    font-weight: 600;
    letter-spacing: 1px;
    transition: all 0.2s ease;
}

.stButton > button p {
    color: #101010 !important;
}

.stButton > button:hover {
    background: #f0dda9;
    border-color: #f0dda9;
    box-shadow: 0 0 18px rgba(212,175,55,0.18);
}

.stDownloadButton > button {
    background: #1c1c1c;
    color: #d4af37 !important;
    border: 1px solid #d4af37;
    border-radius: 8px;
    min-height: 48px;
    font-weight: 600;
    letter-spacing: 1px;
}

.stDownloadButton > button p {
    color: #d4af37 !important;
}

.stDownloadButton > button:hover {
    background: #302719;
    border-color: #e8d5a3;
}

/* FILE UPLOADER */

[data-testid="stFileUploaderDropzone"] {
    background: #1b1b1b;
    border: 1px dashed #806b3b;
    border-radius: 12px;
    padding: 25px;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #29251c;
    color: #e8d5a3;
    border: 1px solid #806b3b;
}

/* INPUTS */

[data-baseweb="select"] > div {
    background: #242424 !important;
    border-color: #55472c !important;
    border-radius: 8px;
    color: #f5f0e6 !important;
}

[data-baseweb="popover"] {
    color: #f5f0e6;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
    border-bottom: 1px solid #403729;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #a3a3a3;
    padding: 12px 15px;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    color: #d4af37 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #d4af37;
}

/* PROGRESS BAR */

.stProgress > div > div > div > div {
    background: linear-gradient(
        90deg, #8f7025, #e8d5a3
    );
}

/* IMAGE PRESENTATION */

[data-testid="stImage"] img {
    border-radius: 8px;
    border: 1px solid #403729;
}

/* DIVIDERS */

hr {
    border-color: #403729 !important;
}

/* INFORMATION PANELS */

.info-panel {
    background: #191919;
    border: 1px solid #453a27;
    border-radius: 12px;
    padding: 22px;
    margin: 15px 0;
}

.info-panel h3 {
    color: #d4af37 !important;
    font-size: 18px;
}

.info-panel p {
    color: #b8b0a2;
    font-size: 14px;
    line-height: 1.8;
}

/* STATUS INDICATOR */

.engine-status {
    background: #1b241b;
    border: 1px solid #354a35;
    color: #a8c49b;
    border-radius: 8px;
    padding: 12px;
    font-size: 12px;
    letter-spacing: 1px;
}

/* FOOTER */

.lumina-footer {
    text-align: center;
    color: #777777;
    font-size: 11px;
    letter-spacing: 2px;
    padding: 25px 0;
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
# SIMULATE BLUR AND NOISE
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
# PREMIUM DASHBOARD HEADER
# ==========================================

render_html("""
<div class="lumina-header">
<div class="brand-label">INTELLIGENT IMAGE RESTORATION</div>
<div class="lumina-title">LUMINA</div>
<div class="lumina-subtitle">AI IMAGE ENHANCEMENT STUDIO</div>
<div class="lumina-description">
Every detail matters. Restore clarity, refine textures
and rediscover your photographs with intelligent
image enhancement.
</div>
<div class="edition">PROFESSIONAL EDITION</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR CONTROL PANEL
# ==========================================

with st.sidebar:

    render_html("""
    <div style="
        color:#d4af37;
        font-family:Georgia,serif;
        font-size:30px;
        letter-spacing:6px;
        padding-top:15px;
    ">
        LUMINA
    </div>

    <div style="
        color:#999999;
        font-size:11px;
        letter-spacing:3px;
        margin-bottom:25px;
    ">
        RESTORATION CONTROL PANEL
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 01 — AI Architecture")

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

    st.markdown("### 02 — Fine Adjustment")

    ai_strength = st.slider(
        "AI Enhancement Strength",
        min_value=0,
        max_value=100,
        value=80,
        step=5,
        format="%d%%"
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

    st.caption(
        "Use lower AI strength for photographs "
        "that are already clear."
    )

    st.divider()

    blur_size = 7
    noise_level = 15

    if operation_mode == "Simulate Blur and Noise":

        st.markdown("### 03 — Degradation Lab")

        blur_size = st.slider(
            "Gaussian Blur",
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

    st.markdown("### Model Information")

    if model_name == "Basic CNN - V1":

        st.caption("Architecture: Basic CNN")
        st.caption("Training epochs: 20")
        st.caption("Parameters: 38,723")

        selected_model_path = (
            MODELS_DIR /
            "image_enhancement_model.keras"
        )

    else:

        st.caption("Architecture: Deep Residual CNN")
        st.caption("Training epochs: 50")
        st.caption("Augmented training samples: 400")

        selected_model_path = (
            MODELS_DIR /
            "residual_enhancement_model.keras"
        )

    st.caption("Framework: TensorFlow / Keras")
    st.caption("Patch size: 256 × 256")
    st.caption("Patch overlap: 64 pixels")

    st.divider()

    if selected_model_path.exists():

        render_html("""
        <div class="engine-status">
            ● AI MODEL AVAILABLE
        </div>
        """, unsafe_allow_html=True)

    else:

        st.error("Selected model file not found.")

    st.caption(
        "TensorFlow · OpenCV · Streamlit"
    )


# ==========================================
# MAIN NAVIGATION
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "01  Restoration Studio",
    "02  Performance Lab",
    "03  About LUMINA"
])


# ==========================================
# TAB 1: RESTORATION STUDIO
# ==========================================

with tab1:

    render_html("""
    <div class="section-number">
        01 / RESTORATION WORKSPACE
    </div>

    <div class="section-title">
        Bring your photographs to life.
    </div>

    <div class="section-description">
        Import an image and fine-tune your restoration
        using the AI enhancement controls.
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Import Photograph",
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

        # ======================================
        # IMAGE INFORMATION
        # ======================================

        st.markdown("### Photograph Details")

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
            "Resolution",
            f"{width * height / 1e6:.2f} MP"
        )

        # ======================================
        # PROCESSING RESOLUTION
        # ======================================

        if processing_mode == "Full Resolution":

            working_image = original.copy()

            if width * height > 12000000:

                st.warning(
                    "Large photograph detected. "
                    "Full-resolution processing may "
                    "require substantial memory and time."
                )

        else:

            working_image = cv2.resize(
                original,
                (256, 256),
                interpolation=cv2.INTER_AREA
            )

        # ======================================
        # DEGRADATION SIMULATION
        # ======================================

        if operation_mode == "Simulate Blur and Noise":

            input_image = simulate_degradation(
                working_image,
                blur_size,
                noise_level
            )

        else:

            input_image = working_image.copy()

        st.divider()

        st.markdown("### Input Preview")

        st.image(
            to_uint8(input_image),
            caption="Photograph ready for restoration",
            width=500
        )

        # Prevent stale results after settings change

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

        # ======================================
        # RUN AI ENHANCEMENT
        # ======================================

        if st.button(
            "✦  RESTORE PHOTOGRAPH",
            width="stretch"
        ):

            progress_bar = st.progress(
                0,
                text="Initializing AI restoration engine..."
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
                                    "Restoring image patches — "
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
                    text="Refining edges and image details..."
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

                # Adaptive sharpening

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

                st.session_state["enhanced_image"] = (
                    enhanced
                )

                st.session_state["result_settings"] = (
                    settings_key
                )

                progress_bar.progress(
                    100,
                    text="Restoration completed successfully."
                )

                st.success(
                    "Your photograph has been restored."
                )

            except Exception as error:

                progress_bar.empty()

                st.error(
                    f"Restoration failed: {error}"
                )

        # ======================================
        # IMAGE COMPARISON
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

            render_html("""
            <div class="section-number">
                BEFORE / AFTER
            </div>

            <div class="section-title">
                The Restoration Gallery
            </div>
            """, unsafe_allow_html=True)

            if operation_mode == "Simulate Blur and Noise":

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.markdown("#### 01 — Original")

                    st.image(
                        to_uint8(working_image),
                        caption="Clean reference photograph",
                        width="stretch"
                    )

                with col2:

                    st.markdown("#### 02 — Degraded")

                    st.image(
                        to_uint8(input_image),
                        caption="Simulated blur and noise",
                        width="stretch"
                    )

                with col3:

                    st.markdown("#### 03 — Restored")

                    st.image(
                        to_uint8(enhanced),
                        caption="LUMINA AI enhancement",
                        width="stretch"
                    )

            else:

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("#### 01 — Original")

                    st.image(
                        to_uint8(input_image),
                        caption="Before restoration",
                        width="stretch"
                    )

                with col2:

                    st.markdown("#### 02 — Restored")

                    st.image(
                        to_uint8(enhanced),
                        caption="After AI restoration",
                        width="stretch"
                    )

            # ==================================
            # IMAGE QUALITY ANALYSIS
            # ==================================

            st.divider()

            render_html("""
            <div class="section-number">
                RESTORATION ANALYTICS
            </div>

            <div class="section-title">
                Quality Assessment
            </div>
            """, unsafe_allow_html=True)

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

                psnr_delta = None

                if (
                    np.isfinite(psnr_before)
                    and np.isfinite(psnr_after)
                ):

                    psnr_delta = (
                        f"{psnr_after - psnr_before:+.2f} dB"
                    )

                m1.metric(
                    "Peak Signal-to-Noise Ratio",
                    f"{psnr_after:.2f} dB",
                    psnr_delta
                )

                if ssim_after is not None:

                    m2.metric(
                        "Structural Similarity",
                        f"{ssim_after:.4f}",
                        f"{ssim_after - ssim_before:+.4f}"
                    )

                else:

                    m2.metric(
                        "Structural Similarity",
                        "Unavailable"
                    )

                m3.metric(
                    "Sharpness Index",
                    f"{sharp_after:.2f}",
                    f"{sharp_after - sharp_before:+.2f}",
                    delta_color="off"
                )

                st.caption(
                    f"Before restoration — "
                    f"PSNR: {psnr_before:.2f} dB | "
                    f"SSIM: "
                    f"{ssim_before if ssim_before is not None else 'Unavailable'}"
                )

            else:

                m1, m2 = st.columns(2)

                m1.metric(
                    "Original Sharpness",
                    f"{sharp_before:.2f}"
                )

                m2.metric(
                    "Restored Sharpness",
                    f"{sharp_after:.2f}"
                )

                st.info(
                    "PSNR and SSIM require a clean reference "
                    "photograph and are available in "
                    "simulation mode."
                )

            st.caption(
                "Sharpness is measured using Laplacian "
                "variance. Noise can also increase this score."
            )

            # ==================================
            # EXPORT ENHANCED IMAGE
            # ==================================

            st.divider()

            render_html("""
            <div class="section-number">
                FINAL OUTPUT
            </div>

            <div class="section-title">
                Export Your Masterpiece
            </div>
            """, unsafe_allow_html=True)

            out_h, out_w = enhanced.shape[:2]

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
                "Export Format",
                "PNG"
            )

            st.download_button(
                label="↓  EXPORT RESTORED PHOTOGRAPH",
                data=image_to_bytes(enhanced),
                file_name=(
                    f"{Path(uploaded_file.name).stem}"
                    "_LUMINA_enhanced.png"
                ),
                mime="image/png",
                width="stretch"
            )

    else:

        render_html("""
        <div class="info-panel">

            <h3>Welcome to your restoration workspace.</h3>

            <p>
                Upload a photograph to begin.
                Choose your preferred AI architecture,
                adjust the enhancement strength and
                refine image details using adaptive sharpening.
            </p>

            <p>
                Supported formats: JPG, JPEG, PNG and WEBP.
            </p>

        </div>
        """, unsafe_allow_html=True)

        f1, f2, f3 = st.columns(3)

        with f1:

            render_html("""
            <div class="info-panel">
                <h3>01 — Restore</h3>
                <p>
                    Deep residual learning for intelligent
                    noise removal and image restoration.
                </p>
            </div>
            """, unsafe_allow_html=True)

        with f2:

            render_html("""
            <div class="info-panel">
                <h3>02 — Refine</h3>
                <p>
                    Adaptive sharpening and adjustable
                    enhancement for greater control.
                </p>
            </div>
            """, unsafe_allow_html=True)

        with f3:

            render_html("""
            <div class="info-panel">
                <h3>03 — Preserve</h3>
                <p>
                    Overlapping tiled processing to retain
                    original image dimensions.
                </p>
            </div>
            """, unsafe_allow_html=True)


# ==========================================
# TAB 2: PERFORMANCE LAB
# ==========================================

with tab2:

    render_html("""
    <div class="section-number">
        02 / RESEARCH & ANALYTICS
    </div>

    <div class="section-title">
        Inside the Intelligence
    </div>

    <div class="section-description">
        Explore the performance of our trained
        convolutional neural networks.
    </div>
    """, unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4)

    p1.metric(
        "Training Samples",
        "400",
        "8× augmentation"
    )

    p2.metric(
        "V2 Training Epochs",
        "50"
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

    st.markdown("### Model Benchmark")

    st.table({
        "Metric": [
            "Average PSNR",
            "Average SSIM",
            "Sharpness Score",
            "Training Epochs"
        ],
        "Basic CNN V1": [
            "21.76 dB",
            "0.5994",
            "138.1",
            "20"
        ],
        "Residual CNN V2": [
            "23.18 dB",
            "0.6671",
            "202.9",
            "50"
        ]
    })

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

    for index, (title, filename) in enumerate(
        performance_images,
        start=1
    ):

        st.markdown(
            f"### {index:02d} — {title}"
        )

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

    st.caption(
        "The full-resolution demonstration uses a single "
        "photograph and is not an independent test benchmark."
    )


# ==========================================
# TAB 3: ABOUT LUMINA
# ==========================================

with tab3:

    render_html("""
    <div class="section-number">
        03 / PROJECT OVERVIEW
    </div>

    <div class="section-title">
        The Technology Behind LUMINA
    </div>

    <div class="section-description">
        Deep learning meets digital photography.
    </div>
    """, unsafe_allow_html=True)

    render_html("""
    <div class="info-panel">

        <h3>Our Purpose</h3>

        <p>
            LUMINA is an AI-powered image enhancement
            and restoration system developed using
            deep learning and digital image processing.
            It is designed to reduce noise, improve
            image clarity and preserve image resolution.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Artificial Intelligence Architecture")

    a1, a2 = st.columns(2)

    with a1:

        render_html("""
        <div class="info-panel">

            <h3>Version 1 — Basic CNN</h3>

            <p>
                Convolutional neural network<br>
                38,723 trainable parameters<br>
                20 training epochs<br>
                Mean squared error loss<br>
                Adam optimizer
            </p>

        </div>
        """, unsafe_allow_html=True)

    with a2:

        render_html("""
        <div class="info-panel">

            <h3>Version 2 — Residual CNN</h3>

            <p>
                Deep residual learning<br>
                Global skip connection<br>
                400 augmented training samples<br>
                50 training epochs<br>
                Combined MAE and SSIM loss
            </p>

        </div>
        """, unsafe_allow_html=True)

    render_html("""
    ### Core Technologies

    - Python
    - TensorFlow and Keras
    - OpenCV
    - NumPy
    - Streamlit
    - Matplotlib
    - Pillow

    ### Advanced Features

    - AI-based image restoration
    - Noise reduction
    - Adaptive edge sharpening
    - Adjustable AI enhancement strength
    - Overlapping tiled image processing
    - Original resolution preservation
    - PSNR and SSIM evaluation
    - Interactive image comparison
    - Lossless PNG export

    ### Application Areas

    - Digital photography
    - Image restoration
    - Multimedia applications
    - Computer vision preprocessing
    - Educational AI research

    ### Limitations

    The AI model was trained using a small augmented
    dataset containing simulated blur and noise.
    Performance may vary across real-world photographs.

    Severe blur and missing image information cannot
    always be recovered. Excessive sharpening may
    amplify noise or introduce visible artifacts.
    """)


# ==========================================
# PREMIUM FOOTER
# ==========================================

st.divider()

render_html("""
<div class="lumina-footer">
L U M I N A
<br><br>
AI IMAGE ENHANCEMENT STUDIO
<br><br>
DEEP LEARNING · COMPUTER VISION · DIGITAL RESTORATION
</div>
""", unsafe_allow_html=True)