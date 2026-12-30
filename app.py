import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Automated Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"

IMG_SIZE = (224, 224)


# ============================================================
# 2. CUSTOM RESNET50 PREPROCESSING LAYER
# Same preprocessing as the training notebook
# ============================================================

@keras.utils.register_keras_serializable(
    package="PlantDisease"
)
class ResNetPreprocess(layers.Layer):

    def call(self, inputs):

        x = inputs * 255.0

        x = tf.reverse(x, axis=[-1])

        mean = tf.constant(
            [103.939, 116.779, 123.680],
            dtype=tf.float32
        )

        return x - mean

    def compute_output_shape(self, input_shape):
        return input_shape


# ============================================================
# 3. LOAD TRAINED MODEL AND CLASS LABELS
# ============================================================

@st.cache_resource
def load_artifacts():

    model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "ResNetPreprocess": ResNetPreprocess,
            "PlantDisease>ResNetPreprocess": ResNetPreprocess
        },
        safe_mode=False
    )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output count does not match class labels."
        )

    return model, class_names


# ============================================================
# 4. IMAGE PREPROCESSING
# Same 224x224 RGB and normalization as notebook
# ============================================================

def preprocess_image(image):

    resized_image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    ) / 255.0

    image_batch = np.expand_dims(
        image_array,
        axis=0
    )

    return image_batch


# ============================================================
# 5. GRAD-CAM IMPLEMENTATION
# Based on the notebook's Grad-CAM approach
# Supports CNN and ResNet50
# ============================================================

def make_gradcam_heatmap(
    image_batch,
    model,
    class_index=None
):

    image_batch = tf.cast(
        image_batch,
        tf.float32
    )

    with tf.GradientTape() as tape:

        x = image_batch
        conv_outputs = None

        for layer in model.layers:

            if isinstance(layer, keras.layers.InputLayer):
                continue

            try:
                x = layer(x, training=False)

            except TypeError:
                x = layer(x)

            # Capture final feature map
            if isinstance(layer, keras.layers.Conv2D):
                conv_outputs = x

            elif isinstance(layer, keras.Model):
                conv_outputs = x

        predictions = x

        if conv_outputs is None:
            raise ValueError(
                "Grad-CAM feature maps were not found."
            )

        if class_index is None:
            class_index = tf.argmax(
                predictions[0]
            )

        class_index = tf.cast(
            class_index,
            tf.int32
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        keras.backend.epsilon()
    )

    return heatmap.numpy()


# ============================================================
# 6. CREATE GRAD-CAM OVERLAY
# ============================================================

def create_gradcam_overlay(
    original_image,
    image_batch,
    model,
    predicted_index
):

    heatmap = make_gradcam_heatmap(
        image_batch,
        model,
        predicted_index
    )

    heatmap_image = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.asarray(
        heatmap_image
    )

    original_array = np.asarray(
        original_image.convert("RGB")
    )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Original Leaf Image")
    axes[0].axis("off")

    axes[1].imshow(original_array)

    axes[1].imshow(
        heatmap_array,
        cmap="jet",
        alpha=0.40
    )

    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    plt.tight_layout()

    return fig


# ============================================================
# 7. DISEASE INTERPRETATION
# General guidance, not chemical prescriptions
# ============================================================

def get_recommendation(predicted_class):

    class_lower = predicted_class.lower()

    if "healthy" in class_lower:

        return (
            "Healthy Category",
            "No disease symptoms were identified by the model. "
            "Continue regular crop monitoring and maintain "
            "appropriate agricultural practices."
        )

    elif "bacterial" in class_lower:

        return (
            "Possible Bacterial Disease",
            "Inspect affected leaves and monitor disease spread. "
            "Maintain field hygiene and avoid unnecessary "
            "leaf wetness. Seek agricultural expert guidance."
        )

    elif "late_blight" in class_lower:

        return (
            "Possible Late Blight",
            "Inspect the plant and nearby crops for symptoms. "
            "Monitor disease progression and consult an "
            "agricultural expert for suitable management."
        )

    elif "early_blight" in class_lower:

        return (
            "Possible Early Blight",
            "Remove severely affected plant material where "
            "appropriate, monitor surrounding plants, and "
            "seek expert guidance for disease management."
        )

    elif "mold" in class_lower:

        return (
            "Possible Leaf Mold",
            "Monitor leaf symptoms and improve airflow "
            "where practical. Consult an agricultural "
            "expert for appropriate management."
        )

    elif "virus" in class_lower or "curl" in class_lower:

        return (
            "Possible Viral Disease",
            "Inspect the plant and monitor possible insect "
            "vectors. Seek expert advice regarding crop "
            "management and disease prevention."
        )

    elif "spider_mite" in class_lower:

        return (
            "Possible Spider Mite Infestation",
            "Inspect the undersides of leaves for mites "
            "and webbing. Seek agricultural guidance "
            "for appropriate pest management."
        )

    elif "spot" in class_lower:

        return (
            "Possible Leaf Spot Disease",
            "Monitor the affected leaves, maintain field "
            "sanitation, and consult an agricultural "
            "expert for confirmation."
        )

    else:

        return (
            "Possible Plant Disease",
            "Monitor the affected plant and surrounding "
            "crops. Consult an agricultural expert to "
            "confirm the condition and suitable management."
        )


# ============================================================
# 8. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f9f6;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        120deg,
        #123c2c,
        #238451
    );

    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 35px;
}

.hero p {
    color: #e5f5e9;
    font-size: 17px;
}

.result-card {
    background: #edf8f0;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #238451;
    margin: 10px 0;
}

.info-card {
    background: #f0f4f1;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 12px;
}

.small-text {
    color: #64746a;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🌿 Plant AI")

    st.markdown("---")

    menu = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🔬 Disease Detection",
            "📊 About Project",
            "ℹ️ Model Information"
        ]
    )

    st.markdown("---")

    st.markdown("### Technology Stack")

    st.write("🐍 Python")
    st.write("🧠 TensorFlow / Keras")
    st.write("📷 Computer Vision")
    st.write("🌱 ResNet50 / CNN")
    st.write("📊 Streamlit")

    st.markdown("---")

    st.caption(
        "Automated Plant Disease Detection "
        "Using Deep Learning"
    )


# ============================================================
# 10. HOME PAGE
# ============================================================

if menu == "🏠 Home":

    st.markdown("""
    <div class="hero">

        <h1>🌿 Automated Plant Disease Detection</h1>

        <p>
        AI-powered plant leaf classification using
        Deep Learning and Computer Vision.
        </p>

        <p>
        Upload a plant leaf image and explore
        the model's predicted category.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Images", "20,638")

    with col2:
        st.metric("Plant Categories", "15")

    with col3:
        st.metric("Input Image Size", "224 × 224")

    st.markdown("---")

    st.subheader("Application Features")

    feature1, feature2 = st.columns(2)

    with feature1:

        st.markdown("""
        <div class="info-card">

        ### 📸 Image Upload

        Upload JPG, JPEG or PNG plant leaf images.

        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">

        ### 🧠 AI Prediction

        Identify the predicted plant disease category
        using the trained deep learning model.

        </div>
        """, unsafe_allow_html=True)

    with feature2:

        st.markdown("""
        <div class="info-card">

        ### 📊 Confidence Analysis

        View prediction confidence and top-three
        classification results.

        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">

        ### 🔥 Grad-CAM Visualization

        Explore image regions contributing to
        the model prediction.

        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Select Disease Detection from the sidebar "
        "to upload and analyze a plant leaf image."
    )


# ============================================================
# 11. DISEASE DETECTION PAGE
# ============================================================

elif menu == "🔬 Disease Detection":

    st.title("🔬 Plant Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf "
        "to perform AI-based classification."
    )

    if not MODEL_PATH.exists():

        st.error(
            "Trained model not found. "
            "Place plant_disease_model.keras "
            "in the application folder."
        )
        st.stop()

    if not CLASS_NAMES_PATH.exists():

        st.error(
            "Class names file not found. "
            "Place class_names.json "
            "in the application folder."
        )
        st.stop()

    try:

        with st.spinner("Loading trained AI model..."):

            model, class_names = load_artifacts()

        st.success("Trained model loaded successfully!")

    except Exception as e:

        st.error(f"Model loading error: {e}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.markdown("---")

            left, right = st.columns(2)

            with left:

                st.subheader("Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with right:

                st.subheader("Image Details")

                st.write(
                    f"**Filename:** {uploaded_file.name}"
                )

                st.write(
                    f"**Width:** {image.width} pixels"
                )

                st.write(
                    f"**Height:** {image.height} pixels"
                )

                st.write("**Format:** RGB")

                st.write(
                    "**Model Input:** 224 × 224"
                )

            st.markdown("---")

            if st.button(
                "🌱 Detect Plant Disease",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing plant leaf image..."
                ):

                    start_time = time.perf_counter()

                    image_batch = preprocess_image(image)

                    probabilities = model.predict(
                        image_batch,
                        verbose=0
                    )[0]

                    prediction_time = (
                        time.perf_counter() - start_time
                    )

                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = class_names[
                        predicted_index
                    ]

                    confidence = float(
                        probabilities[predicted_index]
                    )

                # Save prediction in session state
                st.session_state["prediction"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "image_batch": image_batch,
                    "image": image,
                    "time": prediction_time,
                    "index": predicted_index
                }

            # Display saved prediction
            if "prediction" in st.session_state:

                result = st.session_state["prediction"]

                st.markdown("---")

                st.subheader("📊 Prediction Results")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Predicted Category",
                        result["class"]
                    )

                with col2:

                    st.metric(
                        "Confidence Score",
                        f'{result["confidence"]:.2%}'
                    )

                with col3:

                    st.metric(
                        "Prediction Time",
                        f'{result["time"]:.3f} sec'
                    )

                st.markdown(
                    f"""
                    <div class="result-card">

                    <h3>🌿 Detection Result</h3>

                    <h2>{result["class"]}</h2>

                    <p>
                    Confidence:
                    {result["confidence"]:.2%}
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    result["confidence"]
                )

                # ----------------------------------------
                # TOP 3 PREDICTIONS
                # ----------------------------------------

                st.subheader("🏆 Top 3 Predictions")

                probabilities = result["probabilities"]

                top_indices = np.argsort(
                    probabilities
                )[::-1][:min(3, len(class_names))]

                for index in top_indices:

                    score = float(
                        probabilities[index]
                    )

                    st.write(
                        f"**{class_names[index]}**"
                    )

                    st.progress(score)

                    st.caption(
                        f"Confidence: {score:.2%}"
                    )

                # ----------------------------------------
                # GRAD-CAM
                # ----------------------------------------

                st.markdown("---")

                st.subheader(
                    "🔥 Grad-CAM Explainability"
                )

                show_gradcam = st.checkbox(
                    "Generate Grad-CAM heatmap"
                )

                if show_gradcam:

                    with st.spinner(
                        "Generating Grad-CAM visualization..."
                    ):

                        try:

                            fig = create_gradcam_overlay(
                                result["image"],
                                result["image_batch"],
                                model,
                                result["index"]
                            )

                            st.pyplot(
                                fig,
                                use_container_width=True
                            )

                            import matplotlib.pyplot as plt
                            plt.close(fig)

                            st.caption(
                                "The heatmap highlights image "
                                "regions that contribute to the "
                                "model's selected class score. "
                                "It is an explanation aid, not "
                                "proof of disease."
                            )

                        except Exception as e:

                            st.warning(
                                f"Grad-CAM could not be generated: {e}"
                            )

                # ----------------------------------------
                # RECOMMENDATION
                # ----------------------------------------

                st.markdown("---")

                st.subheader(
                    "💡 Preliminary Management Guidance"
                )

                title, recommendation = get_recommendation(
                    result["class"]
                )

                st.info(
                    f"**{title}**\n\n{recommendation}"
                )

                # ----------------------------------------
                # FINAL DISCLAIMER
                # ----------------------------------------

                st.warning("""
                **Important Note:**

                This application provides an AI-based
                preliminary prediction.

                Model confidence is not a confirmed
                probability of diagnosis.

                The prediction should be verified by an
                agricultural expert before taking
                crop-treatment decisions.
                """)

        except Exception as e:

            st.error(
                f"Image processing error: {e}"
            )


# ============================================================
# 12. ABOUT PROJECT PAGE
# ============================================================

elif menu == "📊 About Project":

    st.title("📊 About the Project")

    st.markdown("""
    ### Project Title

    Automated Plant Disease Detection Using Deep
    Learning and Cloud Deployment

    ### Problem Statement

    Plant diseases threaten crop productivity and
    agricultural sustainability. Manual inspection
    can be time-consuming and error-prone.

    This project develops a deep-learning-based
    image classification system to identify plant
    leaf disease categories from uploaded images.

    ### Business Use Cases

    - **Farmers:** Preliminary screening of plant leaves.
    - **Agri-Tech Startups:** Crop-health monitoring solutions.
    - **Educational Use:** Demonstrating AI in agriculture.
    - **Local Communities:** Accessible disease-classification
      demonstrations.

    ### Project Methodology

    1. Dataset collection and validation.
    2. Exploratory Data Analysis.
    3. Image preprocessing and augmentation.
    4. Custom CNN model development.
    5. ResNet50 transfer learning.
    6. Model evaluation and comparison.
    7. Confusion matrix and Grad-CAM analysis.
    8. Model saving and Streamlit application.
    """)

    st.markdown("---")

    st.subheader("Technology Stack")

    st.write(
        "Python | TensorFlow | Keras | CNN | "
        "ResNet50 | NumPy | Pandas | "
        "Matplotlib | Scikit-learn | Streamlit"
    )


# ============================================================
# 13. MODEL INFORMATION PAGE
# ============================================================

elif menu == "ℹ️ Model Information":

    st.title("ℹ️ Model Information")

    st.subheader("Dataset Information")

    st.write("Dataset: PlantVillage")

    st.write("Total images: 20,638")

    st.write("Number of categories: 15")

    st.write("Image dimensions: 224 × 224")

    st.write("Image channels: RGB (3)")

    st.markdown("---")

    st.subheader("Deep Learning Models")

    st.markdown("""
    **1. Custom CNN**

    A baseline Convolutional Neural Network
    developed for plant leaf image classification.

    **2. ResNet50 Transfer Learning**

    A pretrained ResNet50 architecture used
    for feature extraction and disease classification.
    """)

    st.markdown("---")

    st.subheader("Saved Model Artifacts")

    st.code(
        "plant_disease_model.keras\n"
        "class_names.json"
    )

    if MODEL_PATH.exists():

        st.success("Trained model file available.")

    else:

        st.warning("Trained model file is missing.")

    if CLASS_NAMES_PATH.exists():

        st.success("Class mapping file available.")

    else:

        st.warning("Class mapping file is missing.")

    st.markdown("---")

    st.caption(
        "Model predictions are limited to the "
        "15 categories used during training."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">

    <h4>🌿 Automated Plant Disease Detection</h4>

    <p>
    Developed using Deep Learning, Computer Vision
    and Streamlit.
    </p>

    <p class="small-text">
    Academic Project | Agriculture Technology
    </p>

    </div>
    """,
    unsafe_allow_html=True
)
