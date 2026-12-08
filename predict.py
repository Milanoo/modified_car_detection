
import cv2
import joblib

from skimage.feature import hog


MODEL_PATH = "models/car_classifier.pkl"


def predict_image(image_path):

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Cannot read image.")

    # Resize
    image = cv2.resize(image, (128, 128))

    # Grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # HOG features
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # Convert to one-sample feature matrix
    features = features.reshape(1, -1)

    # Predict
    prediction = model.predict(features)[0]

    score = model.decision_function(features)[0]

    print("\nPREDICTION RESULT")
    print("----------------------")

    if prediction == 1:
        print("CAR DETECTED")
    else:
        print("NOT A CAR")

    print("SVM decision score:", round(float(score), 4))


if __name__ == "__main__":

    image_path = input(
        "Enter image path: "
    ).strip()

    predict_image(image_path)
