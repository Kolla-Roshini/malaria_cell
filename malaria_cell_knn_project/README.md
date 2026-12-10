# Malaria Cell Image Classification — OpenCV + KNN

A beginner-friendly binary image-classification project for the Kaggle
"Cell Images for Detecting Malaria" dataset.

**Classes**
- `Parasitized`
- `Uninfected`

This project uses OpenCV for preprocessing and feature extraction, and
scikit-learn's K-Nearest Neighbors (KNN) for classification. It does not use
CNNs, TensorFlow, or PyTorch.

## 1. Dataset

Download the dataset from:
https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria

You can download it manually from Kaggle and extract it so the folders look like:

```text
malaria_cell_knn_project/
├── data/
│   └── cell_images/
│       ├── Parasitized/
│       └── Uninfected/
├── main.py
├── requirements.txt
└── README.md
```

If Kaggle CLI is configured, from this project folder you can also run:

```bash
kaggle datasets download -d iarunava/cell-images-for-detecting-malaria -p data --unzip
```

If the extracted folders are nested differently, move the two class folders
under `data/cell_images/`.

## 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 3. Train and evaluate

Run from the project folder:

```bash
python main.py --train --data data/cell_images
```

The script:
1. Reads images from both class folders.
2. Skips unreadable image files.
3. Resizes each image with OpenCV.
4. Converts images to HSV and extracts a normalized 8 x 8 color histogram.
5. Adds a small grayscale thumbnail as spatial information.
6. Splits the data into 80% training and 20% testing with stratification.
7. Scales features and trains a 5-neighbor KNN classifier.
8. Prints accuracy, precision, recall, F1-score, and a confusion matrix.
9. Saves the fitted model and scaler in `models/malaria_knn.joblib`.

## 4. Predict a new image

```bash
python main.py --predict path/to/cell_image.png
```

## 5. Preprocessing choices

- **Resize:** standardizes image dimensions.
- **HSV histogram:** captures color distribution, including stain/color patterns.
- **Grayscale thumbnail:** retains coarse spatial/intensity information.
- **Feature scaling:** prevents feature magnitude from dominating KNN distance.

## Important limitations

This is a learning project, not a medical device. Its test score is not evidence
of clinical performance. The dataset contains cell crops and does not represent
all real-world microscopy conditions. Do not use its predictions for diagnosis
or treatment decisions.
