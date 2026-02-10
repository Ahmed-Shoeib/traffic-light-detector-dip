print("=== Traffic Light Detection Project ===")

import cv2
import os
from src.acquisition import load_images_from_folder
from src.enhancement import enhance_image
from src.restoration import denoise_image
from src.segmentation import segment_traffic_light
from src.features import extract_color_histogram
from src.ml_model import train_model, evaluate_model
import numpy as np
from sklearn.metrics import classification_report

train_images, train_labels = load_images_from_folder("dataset/train", use_subfolders=True)
val_images, val_labels = load_images_from_folder("dataset/val", use_subfolders=True)

print("Training images:", len(train_images))
print("Validation images:", len(val_images))
print("Sample train labels:", train_labels[:10])

def preprocess_and_extract_features(images):
    features_list = []
    for img in images:
        img = enhance_image(img)
        img = denoise_image(img)
        masks = segment_traffic_light(img)
        feature = np.concatenate([extract_color_histogram(img, mask=masks[c]) for c in masks])
        features_list.append(feature)
    return np.array(features_list)

train_features = preprocess_and_extract_features(train_images)
val_features = preprocess_and_extract_features(val_images)

model = train_model(train_features, train_labels)

evaluate_model(model, val_features, val_labels)

test_folder = "dataset/test/ImagesToTest"
test_images = []
test_labels = []


for filename in os.listdir(test_folder):
    img_path = os.path.join(test_folder, filename)
    img = cv2.imread(img_path)

    if img is None:
        continue

    name = filename.lower()
    label = None

    if "red" in name:
        label = "Red"
    elif "green" in name:
        label = "Green"
    elif "yellow" in name:
        label = "Yellow"

    if label is not None:
        test_images.append(img)
        test_labels.append(label)

test_features = preprocess_and_extract_features(test_images)

test_predictions = model.predict(test_features)
print("Test predictions (first 10):", test_predictions[:10])

print("\nClassification report on test set:")
print(classification_report(test_labels, test_predictions))

print("\nShowing test images with predicted colors...")

for i, img in enumerate(test_images):
    predicted_color = test_predictions[i]

    display_img = img.copy()

    # Put predicted label on image
    cv2.putText(
        display_img,
        f"Predicted: {predicted_color}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Traffic Light Detection - Test Image", display_img)

    # Wait for key press
    key = cv2.waitKey(0)

    # Press ESC to exit early
    if key == 27:
        break

cv2.destroyAllWindows()
