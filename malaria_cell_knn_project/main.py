
import random
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.svm import SVC
from sklearn.preprocessing import Normalizer


# -----------------------------------------
# 1. PROJECT SETTINGS
# -----------------------------------------

IMAGE_SIZE = (32, 32)

CLASSES = ["Parasitized", "Uninfected"]

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "malaria_svm.joblib"


# -----------------------------------------
# 2. FEATURE EXTRACTION USING OPENCV
# -----------------------------------------

def extract_features(image_path):

    """Extract HSV colour and HOG texture features."""

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # HSV colour histogram
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [8, 8],
        [0, 180, 0, 256]
    )

    hist = cv2.normalize(hist, hist).flatten()

    # HOG texture features
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    hog = cv2.HOGDescriptor(
        (32, 32),
        (16, 16),
        (8, 8),
        (8, 8),
        9
    )

    hog_features = hog.compute(gray).flatten()

    # Combine both feature sets
    features = np.concatenate((
        hist.astype(np.float32),
        hog_features.astype(np.float32)
    ))

    return features


# -----------------------------------------
# 3. LOAD DATASET
# -----------------------------------------

def load_dataset(dataset_dir):

    """Load a balanced sample of malaria cell images."""

    features = []
    labels = []

    dataset_dir = Path(dataset_dir)

    MAX_IMAGES_PER_CLASS = 2500

    rng = random.Random(42)

    for label, class_name in enumerate(CLASSES):

        class_dir = dataset_dir / class_name

        if not class_dir.is_dir():

            raise FileNotFoundError(
                f"Could not find {class_dir}. "
                "Check the dataset folder structure."
            )

        image_paths = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".bmp"}
        ]

        if len(image_paths) > MAX_IMAGES_PER_CLASS:

            image_paths = rng.sample(
                image_paths,
                MAX_IMAGES_PER_CLASS
            )

        print(
            f"\nProcessing {len(image_paths)} "
            f"images from {class_name}..."
        )

        for i, path in enumerate(image_paths, start=1):

            feature = extract_features(path)

            if feature is not None:

                features.append(feature)
                labels.append(label)

            if i % 250 == 0:

                print(
                    f"{class_name}: "
                    f"{i}/{len(image_paths)} processed"
                )

    if not features:

        raise RuntimeError(
            "No readable images found. Check dataset path."
        )

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32)
    )


# -----------------------------------------
# 4. TRAIN SVM CLASSIFIER
# -----------------------------------------

def train(dataset_dir):

    X, y = load_dataset(dataset_dir)

    print(
        f"\nImages successfully loaded: {len(y)}"
    )

    print(
        f"Feature vector length: {X.shape[1]}"
    )

    print(
        f"Class counts: {dict(zip(CLASSES, np.bincount(y)))}"
    )

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Normalize features
    scaler = Normalizer(norm="l2")

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)

    # SVM classifier
    svm = SVC(
        probability=True,
        random_state=42
    )

    # Parameters for tuning
    param_grid = [
        {
            "kernel": ["linear"],
            "C": [0.1, 1, 10]
        },
        {
            "kernel": ["rbf"],
            "C": [1, 10, 100],
            "gamma": ["scale", 0.01, 0.001]
        }
    ]

    # Grid search
    grid_search = GridSearchCV(
        estimator=svm,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1
    )

    print("\nTuning SVM parameters...")

    grid_search.fit(X_train, y_train)

    model = grid_search.best_estimator_

    print(
        "\nBest SVM parameters:",
        grid_search.best_params_
    )

    print(
        "Best cross-validation accuracy:",
        grid_search.best_score_
    )

    # Test predictions
    predictions = model.predict(X_test)

    print("\n---------- SVM TEST RESULTS ----------")

    print(
        f"Accuracy: {accuracy_score(y_test, predictions):.4f}"
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=CLASSES
        )
    )

    print(
        "Confusion matrix "
        "(rows = actual, columns = predicted):"
    )

    print(
        confusion_matrix(y_test, predictions)
    )

    # Save model
    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "classes": CLASSES
        },
        MODEL_PATH
    )

    print(
        f"\nSVM model saved successfully: {MODEL_PATH}"
    )

    print(
        "Note: This is an educational classification "
        "experiment, not a medical diagnostic tool."
    )


# -----------------------------------------
# 5. PREDICT NEW CELL IMAGE
# -----------------------------------------

def predict(image_path):

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Train the SVM model first using --train."
        )

    feature = extract_features(image_path)

    if feature is None:

        raise ValueError(
            f"Could not read image: {image_path}"
        )

    saved = joblib.load(MODEL_PATH)

    X = saved["scaler"].transform([feature])

    prediction = int(
        saved["model"].predict(X)[0]
    )

    probabilities = (
        saved["model"].predict_proba(X)[0]
    )

    print("\n---------- PREDICTION RESULT ----------")

    print(
        f"Predicted class: {saved['classes'][prediction]}"
    )

    print("\nClass probabilities:")

    for name, probability in zip(
        saved["classes"],
        probabilities
    ):

        print(
            f"{name}: {probability:.3f}"
        )

    print(
        "\nEducational result only; "
        "not suitable for medical diagnosis."
    )


# -----------------------------------------
# 6. MAIN PROGRAM
# -----------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Malaria cell classification "
            "using OpenCV features and SVM."
        )
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--train",
        action="store_true",
        help="Train and evaluate SVM."
    )

    group.add_argument(
        "--predict",
        type=str,
        help="Predict one cell image."
    )

    parser.add_argument(
        "--data",
        type=str,
        default="data/cell_images",
        help=(
            "Dataset folder containing "
            "Parasitized and Uninfected folders."
        )
    )

    args = parser.parse_args()

    if args.train:

        train(args.data)

    else:

        predict(args.predict)
