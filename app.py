
import cv2
import numpy as np
import streamlit as st

from modules.circle_detector import CircleDetector
from modules.nms import suppress_duplicates
from modules.watershed import FruitWatershed
from modules.feature_extractor import FeatureExtractor
from modules.detection_filter import DetectionFilter
from modules.classifier import FruitClassifier
from modules.visualizer import FruitVisualizer
from modules.circle_visualizer import CircleVisualizer


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Guardex AI - Fruit Detection",
    page_icon="🍎",
    layout="wide"
)


# ---------------- PROCESSING FUNCTION ----------------

def process_image(image):

    # 1. Detect fruit candidates
    detector = CircleDetector(
        min_radius=15,
        max_radius=65,
        min_distance=25
    )

    circles = detector.detect(image)

    # 2. Remove duplicate candidates
    circles = suppress_duplicates(
        circles,
        threshold=0.45
    )

    # 3. Generate circle visualization
    circle_output = CircleVisualizer.draw(
        image,
        circles
    )

    # 4. Watershed segmentation
    watershed = FruitWatershed(
        seed_scale=0.35
    )

    markers = watershed.segment(
        image,
        circles
    )

    watershed_output = watershed.visualize(
        image,
        markers
    )

    # 5. Extract region features
    features = FeatureExtractor.extract(
        image,
        markers
    )

    # 6. Filter poor candidates
    detection_filter = DetectionFilter()

    accepted_features = detection_filter.filter(
        features
    )

    # 7. Classify accepted candidates
    classifier = FruitClassifier()

    counts = {
        "Apple": 0,
        "Orange": 0,
        "Unknown": 0
    }

    for fruit in accepted_features:

        prediction = classifier.classify(fruit)

        fruit["prediction"] = prediction

        counts[prediction] += 1

    # 8. Generate final annotated image
    classified_output = FruitVisualizer.draw(
        image,
        accepted_features,
        classifier
    )

    return {
        "circles": circles,
        "features": accepted_features,
        "counts": counts,
        "circle_output": circle_output,
        "watershed_output": watershed_output,
        "classified_output": classified_output
    }


# ---------------- USER INTERFACE ----------------

st.title("🍎 Guardex AI")
st.subheader("Classical Computer Vision - Fruit Detection")

st.write(
    "Detect, segment and classify fruit candidates "
    "using OpenCV and handcrafted image-processing techniques."
)

st.info(
    "This application uses classical computer vision. "
    "It does not use YOLO, pretrained models or trained ML classifiers."
)

uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Unable to read the uploaded image.")

    else:

        original_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.subheader("Input Image")

        st.image(
            original_rgb,
            caption="Uploaded image",
            use_container_width=True
        )

        if st.button(
            "Detect Fruits",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Processing image..."):

                try:
                    results = process_image(image)

                    st.session_state["fruit_results"] = results
                    st.session_state["original_rgb"] = original_rgb

                except Exception as error:
                    st.error(f"Processing failed: {error}")


# ---------------- DISPLAY RESULTS ----------------

if "fruit_results" in st.session_state:

    results = st.session_state["fruit_results"]

    st.divider()
    st.header("Detection Results")

    counts = results["counts"]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Circle candidates",
        len(results["circles"])
    )

    col2.metric(
        "Accepted candidates",
        len(results["features"])
    )

    col3.metric(
        "Apples",
        counts["Apple"]
    )

    col4.metric(
        "Oranges",
        counts["Orange"]
    )

    st.metric(
        "Unknown candidates",
        counts["Unknown"]
    )

    # Final output
    st.subheader("Final Classification")

    classified_rgb = cv2.cvtColor(
        results["classified_output"],
        cv2.COLOR_BGR2RGB
    )

    st.image(
        classified_rgb,
        caption="Fruit detection and classification",
        use_container_width=True
    )

    # Intermediate results
    st.subheader("Processing Pipeline")

    tab1, tab2 = st.tabs([
        "Circle Detection",
        "Watershed Segmentation"
    ])

    with tab1:
        circle_rgb = cv2.cvtColor(
            results["circle_output"],
            cv2.COLOR_BGR2RGB
        )

        st.image(
            circle_rgb,
            caption="Detected circular candidates",
            use_container_width=True
        )

    with tab2:
        watershed_rgb = cv2.cvtColor(
            results["watershed_output"],
            cv2.COLOR_BGR2RGB
        )

        st.image(
            watershed_rgb,
            caption="Watershed segmentation",
            use_container_width=True
        )

    # Candidate details
    st.subheader("Candidate Details")

    if results["features"]:

        for index, fruit in enumerate(
            results["features"],
            start=1
        ):

            with st.expander(
                f"Candidate {index} - {fruit['prediction']}"
            ):

                st.write(
                    f"Area: {fruit['area']:.2f}"
                )

                st.write(
                    f"Circularity: {fruit['circularity']:.3f}"
                )

                st.write(
                    f"Solidity: {fruit['solidity']:.3f}"
                )

                st.write(
                    f"Aspect Ratio: {fruit['aspect_ratio']:.3f}"
                )

                st.write(
                    f"Texture Standard Deviation: "
                    f"{fruit['texture_std']:.2f}"
                )

    else:
        st.warning("No candidates passed the detection filter.")

    image_bytes = cv2.imencode(
        ".png",
        results["classified_output"]
    )[1].tobytes()

    st.download_button(
        "Download Classified Image",
        data=image_bytes,
        file_name="guardex_fruit_detection.png",
        mime="image/png",
        use_container_width=True
    )

    st.success("Image processing completed.")

st.divider()

st.caption(
    "Guardex AI | Assignment 2 | Classical Computer Vision"
)
