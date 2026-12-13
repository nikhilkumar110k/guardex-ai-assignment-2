
import cv2
import numpy as np


class FeatureExtractor:

    @staticmethod
    def extract(image, markers):

        features = []

        labels = np.unique(markers)

        for label in labels:

            if label < 2:
                continue

            region = np.uint8(markers == label) * 255

            contours, _ = cv2.findContours(
                region,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                continue

            contour = max(
                contours,
                key=cv2.contourArea
            )

            area = cv2.contourArea(contour)

            if area < 100:
                continue

            perimeter = cv2.arcLength(
                contour, True
            )

            x, y, w, h = cv2.boundingRect(contour)

            circularity = (
                4 * np.pi * area / (perimeter ** 2)
                if perimeter > 0 else 0
            )

            aspect_ratio = (
                w / h if h > 0 else 0
            )

            hull = cv2.convexHull(contour)

            hull_area = cv2.contourArea(hull)

            solidity = (
                area / hull_area
                if hull_area > 0 else 0
            )

            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

            pixels = gray[markers == label]

            texture_std = (
                float(np.std(pixels))
                if len(pixels) > 0 else 0
            )

            features.append({
                "label": int(label),
                "area": float(area),
                "perimeter": float(perimeter),
                "circularity": float(circularity),
                "aspect_ratio": float(aspect_ratio),
                "solidity": float(solidity),
                "texture_std": texture_std,
                "bbox": (x, y, w, h)
            })

        return features
