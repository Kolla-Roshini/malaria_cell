
import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from pathlib import Path
from sklearn.preprocessing import Normalizer

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Malaria AI | Cell Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1220, #111c2e);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #101b2d;
    border-right: 1px solid #26364c;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #9fb2c8;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-card {
    background: #17263a;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #2b4058;
    margin-bottom: 18px;
}

.result-positive {
    background: #3b1d2b;
    border: 1px solid #e05b70;
    padding: 24px;
    border-radius: 16px;
    text-align: center;
}

.result-negative {
    background: #12352f;
    border: 1px solid #28b89a;
    padding: 24px;
    border-radius: 16px;
    text-align: center;
}

.result-label {
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.small-muted {
    color: #9fb2c8;
    font-size: 14px;
}

div.stButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #0f766e;
    color: white;
    border: none;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

[data-testid="stFileUploader"] {
    background: #17263a;
    border: 1px dashed #14b8a6;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #2b4058;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

MODEL_PATH = Path("models/malaria_svm.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(image):

    image = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [8, 8],
        [0, 180, 0, 256]
    )

    hist = cv2.normalize(hist, hist).flatten()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog = cv2.HOGDescriptor(
        (32, 32),
        (16, 16),
        (8, 8),
        (8, 8),
        9
    )

    hog_features = hog.compute(gray).flatten()

    features = np.concatenate((
        hist.astype(np.float32),
        hog_features.astype(np.float32)
    ))

    return features.reshape(1, -1)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🔬 Malaria AI")

    st.caption("Cell Image Classification System")

    st.markdown("---")

    st.markdown("### Navigation")
    st.markdown("🏠 Image Classification")
    st.markdown("📊 Model Information")
    st.markdown("ℹ️ About Project")

    st.markdown("---")

    st.markdown("### Model Details")

    st.write("**Algorithm:** Support Vector Machine")
    st.write("**Technology:** Machine Learning")
    st.write("**Image Input:** Microscopic Cell Image")
    st.write("**Classes:** 2")

    st.markdown("---")

    st.caption("Academic Machine Learning Project")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">'
    '🔬 Malaria Cell Classification'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An intelligent image classification system '
    'powered by machine learning and computer vision.'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- INFORMATION CARDS ----------------

c1, c2, c3 = st.columns(3)

with c1:

    st.markdown("""
    <div class="section-card">
        <div class="small-muted">Technology</div>
        <h2>Machine Learning</h2>
        <div class="small-muted">Intelligent image classification</div>
    </div>
    """, unsafe_allow_html=True)

with c2:

    st.markdown("""
    <div class="section-card">
        <div class="small-muted">Model</div>
        <h2>SVM</h2>
        <div class="small-muted">Classification algorithm</div>
    </div>
    """, unsafe_allow_html=True)

with c3:

    st.markdown("""
    <div class="section-card">
        <div class="small-muted">Output Classes</div>
        <h2>02</h2>
        <div class="small-muted">Parasitized / Uninfected</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- IMAGE UPLOAD ----------------

st.markdown("## 📤 Upload Cell Image")

st.write(
    "Upload a microscopic blood-cell image "
    "to classify it."
)

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)


# ---------------- IMAGE PREVIEW ----------------

if uploaded_file is not None:

    pil_image = Image.open(uploaded_file).convert("RGB")

    st.markdown("---")

    st.markdown("## 🖼️ Image Preview")

    left, right = st.columns([1, 1])

    with left:

        st.image(
            pil_image,
            caption="Uploaded Blood Cell Image",
            use_container_width=True
        )

    with right:

        st.markdown("""
        <div class="section-card">
            <h3>Image Information</h3>
            <p class="small-muted">
                Your image has been uploaded successfully.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("**File name:**", uploaded_file.name)

        st.write(
            "**Image dimensions:**",
            f"{pil_image.width} × {pil_image.height}"
        )

        st.write(
            "**Image format:**",
            pil_image.format or "Image"
        )

    st.markdown("---")


    # ---------------- CLASSIFICATION ----------------

    if st.button("🔍 Analyze Cell Image", type="primary"):

        try:

            if not MODEL_PATH.exists():

                st.error(
                    "Trained SVM model not found. "
                    "Please check the models folder."
                )

                st.stop()

            model = load_model()

            # Convert image to OpenCV format

            rgb_image = np.array(pil_image)

            image = cv2.cvtColor(
                rgb_image,
                cv2.COLOR_RGB2BGR
            )

            # Extract features

            features = extract_features(image)

            # Normalize features

            normalizer = Normalizer(norm="l2")

            features = normalizer.transform(features)

            # Predict class

            prediction = model.predict(features)[0]

            st.markdown("---")

            st.markdown("## 📊 Classification Results")

            if prediction == "Parasitized":

                st.markdown("""
                <div class="result-positive">

                    <div style="font-size:45px;">⚠️</div>

                    <div class="small-muted">
                        MODEL PREDICTION
                    </div>

                    <div class="result-label">
                        Parasitized
                    </div>

                    <p>
                        The model classified this image
                        as Parasitized.
                    </p>

                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-negative">

                    <div style="font-size:45px;">✓</div>

                    <div class="small-muted">
                        MODEL PREDICTION
                    </div>

                    <div class="result-label">
                        Uninfected
                    </div>

                    <p>
                        The model classified this image
                        as Uninfected.
                    </p>

                </div>
                """, unsafe_allow_html=True)


            # ---------------- PROBABILITIES ----------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(features)[0]

                st.markdown("### 📈 Class Probability")

                for class_name, probability in zip(
                    model.classes_,
                    probabilities
                ):

                    percentage = float(probability) * 100

                    st.write(
                        f"**{class_name}** — {percentage:.2f}%"
                    )

                    st.progress(float(probability))

            st.success("Image classification completed!")


        except FileNotFoundError:

            st.error(
                "Model file not found. "
                "Check models/malaria_svm.joblib."
            )

        except Exception as e:

            st.error(f"Something went wrong: {e}")


# ---------------- MODEL INFORMATION ----------------

st.markdown("---")

st.markdown("## 📊 Model Information")

st.markdown("""
<div class="section-card">

    <h3>Support Vector Machine (SVM)</h3>

    <p>
        The application uses a trained machine learning model
        to classify microscopic blood-cell images into
        two categories.
    </p>

    <p>
        <b>Classification Algorithm:</b>
        Support Vector Machine
    </p>

    <p>
        <b>Image Processing:</b>
        OpenCV
    </p>

    <p>
        <b>Application Framework:</b>
        Streamlit
    </p>

    <p>
        <b>Prediction Categories:</b>
        Parasitized and Uninfected
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------- ABOUT PROJECT ----------------

st.markdown("## ℹ️ About This Project")

st.markdown("""
<div class="section-card">

    <h3>Malaria Cell Image Classification Using Machine Learning</h3>

    <p>
        This project aims to classify microscopic blood-cell
        images into Parasitized and Uninfected categories
        using traditional machine learning techniques.
    </p>

    <p>
        The system provides an easy-to-use interface
        where users can upload an image and view
        the model's predicted classification.
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------- DISCLAIMER ----------------

st.warning(
    "Disclaimer: This application is developed for academic "
    "and educational purposes only. It is not a medical "
    "diagnostic tool and must not be used to make healthcare decisions."
)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <center>
        <p class="small-muted">
            🔬 Malaria AI | Machine Learning Project
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
