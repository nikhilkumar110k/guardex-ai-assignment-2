
import cv2
import numpy as np


class CircleFeatureExtractor:

    def __init__(self, patch_size=64, cell_size=8, bins=9):
        self.patch_size = patch_size
        self.cell_size = cell_size
        self.bins = bins

    def extract_hog(self, gray):
        gx = cv2.Sobel(
            gray, cv2.CV_32F, 1, 0, ksize=3
        )

        gy = cv2.Sobel(
            gray, cv2.CV_32F, 0, 1, ksize=3
        )

        magnitude, angle = cv2.cartToPolar(
            gx, gy, angleInDegrees=True
        )

        angle = angle % 180

        features = []
        cells = self.patch_size // self.cell_size

        for row in range(cells):
            for col in range(cells):

                y1 = row * self.cell_size
                y2 = y1 + self.cell_size

                x1 = col * self.cell_size
                x2 = x1 + self.cell_size

                cell_angles = angle[y1:y2, x1:x2].flatten()
                cell_magnitude = magnitude[y1:y2, x1:x2].flatten()

                histogram, _ = np.histogram(
                    cell_angles,
                    bins=self.bins,
                    range=(0, 180),
                    weights=cell_magnitude
                )

                features.extend(histogram)

        features = np.asarray(features, dtype=np.float32)

        features /= (np.linalg.norm(features) + 1e-6)

        return features

    def extract_one(self, image, circle):

        height, width = image.shape[:2]

        x, y = circle["center"]
        radius = circle["radius"]

        x1 = max(0, x - radius)
        y1 = max(0, y - radius)
        x2 = min(width, x + radius)
        y2 = min(height, y + radius)

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        gray = cv2.cvtColor(
            crop, cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            (self.patch_size, self.patch_size)
        )

        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(4, 4)
        ).apply(gray)

        mask = np.zeros(
            (self.patch_size, self.patch_size),
            dtype=np.uint8
        )

        cv2.circle(
            mask,
            (self.patch_size // 2, self.patch_size // 2),
            self.patch_size // 2 - 2,
            255,
            -1
        )

        pixels = gray[mask > 0]

        hog_features = self.extract_hog(gray)

        texture_features = np.array([
            np.mean(pixels),
            np.std(pixels),
            np.percentile(pixels, 25),
            np.percentile(pixels, 50),
            np.percentile(pixels, 75)
        ], dtype=np.float32)

        gx = cv2.Sobel(
            gray, cv2.CV_32F, 1, 0, ksize=3
        )

        gy = cv2.Sobel(
            gray, cv2.CV_32F, 0, 1, ksize=3
        )

        magnitude = cv2.magnitude(gx, gy)
        gradient_pixels = magnitude[mask > 0]

        gradient_features = np.array([
            np.mean(gradient_pixels),
            np.std(gradient_pixels)
        ], dtype=np.float32)

        relative_radius = radius / min(height, width)

        size_feature = np.array([
            relative_radius
        ], dtype=np.float32)

        feature_vector = np.concatenate([
            hog_features,
            texture_features,
            gradient_features,
            size_feature
        ]).astype(np.float32)

        return {
            "center": (x, y),
            "radius": radius,
            "feature_vector": feature_vector
        }

    def extract(self, image, circles):

        results = []

        for circle in circles:
            result = self.extract_one(image, circle)

            if result is not None:
                results.append(result)

        return results
