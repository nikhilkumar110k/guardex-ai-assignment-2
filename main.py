
import os
import cv2

from modules.feature_extractor import FeatureExtractor
from modules.circle_detector import CircleDetector
from modules.nms import suppress_duplicates
from modules.watershed import FruitWatershed
from modules.classifier import FruitClassifier
from modules.visualizer import FruitVisualizer
from modules.detection_filter import DetectionFilter
from modules.circle_visualizer import CircleVisualizer
from modules.circle_feature_extractor import CircleFeatureExtractor

IMAGE_PATH = "test_images/fruits.jpg"

os.makedirs("outputs", exist_ok=True)

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)


detector = CircleDetector(
    min_radius=15,
    max_radius=65,
    min_distance=25
)

circles = detector.detect(image)

print("Initial circle candidates:", len(circles))


circles = suppress_duplicates(
    circles,
    threshold=0.45
)

print("Candidates after NMS:", len(circles))
circle_extractor = CircleFeatureExtractor()

circle_features = circle_extractor.extract(
    image,
    circles
)

print("\nCircle Feature Extraction")
print("Candidates:", len(circle_features))

for index, item in enumerate(circle_features, start=1):

    print(
        f"Candidate {index}: "
        f"Feature vector size = "
        f"{len(item['feature_vector'])}"
    )
circles = suppress_duplicates(
    circles,
    threshold=0.45
)

print("Final circle candidates:", len(circles))

circle_output = CircleVisualizer.draw(
    image,
    circles
)

cv2.imwrite(
    "outputs/circle_candidates.png",
    circle_output
)

watershed = FruitWatershed(seed_scale=0.35)

markers = watershed.segment(image, circles)

watershed_output = watershed.visualize(
    image,
    markers
)

cv2.imwrite(
    "outputs/watershed_output.png",
    watershed_output
)


features = FeatureExtractor.extract(
    image,
    markers
)

print("Extracted regions:", len(features))


detection_filter = DetectionFilter()

features = detection_filter.filter(features)

print("Accepted fruit candidates:", len(features))


classifier = FruitClassifier()

apple_count = 0
orange_count = 0
unknown_count = 0

for fruit in features:

    prediction = classifier.classify(fruit)

    if prediction == "Apple":
        apple_count += 1

    elif prediction == "Orange":
        orange_count += 1

    else:
        unknown_count += 1

    print(
        f"Candidate {fruit['label']}: {prediction}"
    )


print("\n========== CLASSIFICATION SUMMARY ==========")

print("Apples:", apple_count)
print("Oranges:", orange_count)
print("Unknown:", unknown_count)
print("Total accepted:", len(features))


classified_output = FruitVisualizer.draw(
    image,
    features,
    classifier
)

cv2.imwrite(
    "outputs/classified_fruits.png",
    classified_output
)

print("\nSaved outputs:")
print("- outputs/watershed_output.png")
print("- outputs/classified_fruits.png")
