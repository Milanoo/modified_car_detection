
import cv2
import numpy as np
import joblib

from pathlib import Path
from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ----------------------------------
# 1. Configuration
# ----------------------------------

IMAGE_SIZE = (128, 128)

DATASET_PATH = Path("dataset")

MODEL_PATH = Path("models/car_classifier.pkl")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ----------------------------------
# 2. Preprocessing
# ----------------------------------

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return gray


# ----------------------------------
# 3. HOG extraction
# ----------------------------------

def extract_features(gray):

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False
    )

    return features


# ----------------------------------
# 4. Load images and labels
# ----------------------------------

def load_dataset():

    X = []
    y = []

    categories = {
        "car": 1,
        "not_car": 0
    }

    for category, label in categories.items():

        folder = DATASET_PATH / category

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {folder}"
            )

        image_paths = [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        ]

        print(
            f"\nLoading {category}: "
            f"{len(image_paths)} images"
        )

        for index, image_path in enumerate(image_paths):

            gray = preprocess_image(image_path)

            if gray is None:
                print("Skipped:", image_path)
                continue

            features = extract_features(gray)

            X.append(features)
            y.append(label)

            if (index + 1) % 50 == 0:
                print(
                    f"Processed {index + 1} "
                    f"/ {len(image_paths)}"
                )

    return np.array(X), np.array(y)


# ----------------------------------
# 5. Main training function
# ----------------------------------

def train():

    print("\nSTEP 1: LOADING DATASET")

    X, y = load_dataset()

    print("\nSTEP 2: FEATURE INFORMATION")

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)

    print("Car images:", np.sum(y == 1))
    print("Not-car images:", np.sum(y == 0))

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Both car and not_car images are required."
        )

    print("\nSTEP 3: SPLITTING DATA")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nSTEP 4: CREATING SVM MODEL")

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ))
    ])

    print("\nSTEP 5: TRAINING MODEL")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nSTEP 6: TESTING MODEL")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Not Car", "Car"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(y_test, predictions)
    )

    print("\nSTEP 7: SAVING MODEL")

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print("Model saved:", MODEL_PATH)


if __name__ == "__main__":
    train()
