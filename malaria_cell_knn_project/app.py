
import streamlit as st
import cv2
import numpy as np
import joblib

from pathlib import Path
from PIL import Image
from sklearn.preprocessing import Normalizer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Malaria Cell Detection",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# PATHS AND CLASS LABELS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "malaria_svm.joblib"

# IMPORTANT:
# Confirm these labels match the encoding used during training.
CLASS_NAMES = {
    0: "Parasitized",
    1: "Uninfected",
    "0": "Parasitized",
    "1": "Uninfected",
    "Parasitized": "Parasitized",
    "Uninfected": "Uninfected"
}


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071526, #102b3d);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #0b1d2b;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #42e8d5;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #b7cbd8;
    font-size: 16px;
    margin-bottom: 35px;
}

.result-card {
    background-color: #142f40;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #24566a;
    text-align: center;
    margin-top: 15px;
}

.result-label {
    font-size: 27px;
    font-weight: bold;
    color: #42e8d5;
}

.result-text {
    color: #d7e8ef;
    font-size: 16px;
}

.info-card {
    background-color: #142f40;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #24566a;
    text-align: center;
}

.info-title {
    color: #a9c5d2;
    font-size: 14px;
}

.info-value {
    color: #42e8d5;
    font-size: 20px;
    font-weight: bold;
}

.stButton button {
    background-color: #13b8a6;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #0e9689;
    color: white;
}

.footer {
    text-align: center;
    color: #91aab8;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FIND THE MODEL INSIDE A SAVED OBJECT
# --------------------------------------------------

def find_svm_model(obj):

    if hasattr(obj, "predict"):
        return obj

    if isinstance(obj, dict):

        preferred_keys = [
            "model",
            "best_model",
            "svm_model",
            "best_estimator",
            "estimator",
            "classifier",
            "grid_search"
        ]

        for key in preferred_keys:
            if key in obj:
                result = find_svm_model(obj[key])

                if result is not None:
                    return result

        for value in obj.values():
            result = find_svm_model(value)

            if result is not None:
                return result

    if hasattr(obj, "best_estimator_"):
        return obj.best_estimator_

    return None


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    saved_object = joblib.load(MODEL_PATH)

    model = find_svm_model(saved_object)

    if model is None:
        raise ValueError(
            "Could not find a trained model in the saved file."
        )

    return model


# --------------------------------------------------
# IMAGE FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(image):

    # Resize image
    image = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    # Convert image to HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Calculate colour histogram
    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [8, 8],
        [0, 180, 0, 256]
    )

    hist = cv2.normalize(
        hist,
        hist
    ).flatten()

    # Convert image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Extract HOG features
    hog = cv2.HOGDescriptor(
        (32, 32),
        (16, 16),
        (8, 8),
        (8, 8),
        9
    )

    hog_features = hog.compute(gray).flatten()

    # Combine features
    features = np.concatenate((
        hist.astype(np.float32),
        hog_features.astype(np.float32)
    ))

    return features.reshape(1, -1)


# --------------------------------------------------
# CLASS NAME CONVERSION
# --------------------------------------------------

def get_class_name(label):

    label = label.item() if isinstance(label, np.generic) else label

    return CLASS_NAMES.get(label, str(label))


# --------------------------------------------------
# LOAD MODEL SAFELY
# --------------------------------------------------

try:
    model = load_model()

except Exception as error:

    st.error(f"Unable to load the model: {error}")

    st.info(
        "Check that malaria_svm.joblib is inside the models folder."
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🔬 Malaria Detection")

    st.write("Blood Cell Image Classification")

    st.divider()

    st.markdown("### Model Details")

    st.write("**Algorithm:** Support Vector Machine")

    st.write("**Input:** Cell Image")

    st.write("**Classes:**")

    st.write("🦠 Parasitized")

    st.write("🩸 Uninfected")


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Malaria Cell Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a blood cell image to classify it as Parasitized or Uninfected.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# TOP INFORMATION CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-title">Classification Model</div>
        <div class="info-value">SVM</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-title">Number of Classes</div>
        <div class="info-value">2</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-title">Image Processing</div>
        <div class="info-value">OpenCV</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

left_col, right_col = st.columns(2)

with left_col:

    st.markdown("### 📤 Upload Cell Image")

    uploaded_file = st.file_uploader(
        "Choose a blood cell image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Cell Image",
            use_container_width=True
        )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

with right_col:

    st.markdown("### 🧪 Classification Results")

    if uploaded_file is None:

        st.info(
            "Please upload a cell image to get the prediction."
        )

    else:

        if st.button(
            "Classify Image",
            use_container_width=True
        ):

            try:

                # Convert PIL image to OpenCV format
                image_array = np.array(image)

                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                # Extract features
                features = extract_features(image_bgr)

                # Normalize features
                normalizer = Normalizer(norm="l2")

                features = normalizer.transform(features)

                # Predict class
                prediction = model.predict(features)[0]

                predicted_class = get_class_name(prediction)

                # Display prediction
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-text">
                            Predicted Cell Class
                        </div>
                        <div class="result-label">
                            {predicted_class}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Display probabilities
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(features)[0]

                    st.markdown("### Class Probabilities")

                    for class_label, probability in zip(
                        model.classes_,
                        probabilities
                    ):

                        class_name = get_class_name(class_label)

                        percentage = float(probability) * 100

                        st.write(
                            f"**{class_name}: {percentage:.2f}%**"
                        )

                        st.progress(
                            min(max(float(probability), 0.0), 1.0)
                        )

                st.success("Image classification completed!")

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.warning(
    "Disclaimer: This application is an academic machine learning "
    "project. It is not a medical diagnostic tool and should not be "
    "used to make healthcare decisions."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Malaria Cell Image Classification Project
    </div>
    """,
    unsafe_allow_html=True
)
