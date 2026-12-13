
import cv2
import numpy as np


class CircleDetector:

    def __init__(
        self,
        min_radius=15,
        max_radius=65,
        min_distance=25
    ):
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.min_distance = min_distance

    def detect(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(gray)

        blurred = cv2.GaussianBlur(
            gray,
            (9, 9),
            2
        )

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=self.min_distance,
            param1=100,
            param2=30,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        results = []

        if circles is not None:
            circles = np.round(circles[0]).astype(int)

            for x, y, radius in circles:
                results.append({
                    "center": (x, y),
                    "radius": radius,
                    "bbox": (
                        x - radius,
                        y - radius,
                        radius * 2,
                        radius * 2
                    )
                })

        return results
