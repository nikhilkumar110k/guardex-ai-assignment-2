
import cv2
import numpy as np


class FruitWatershed:

    def __init__(self, seed_scale=0.30, border_size=3):
        self.seed_scale = seed_scale
        self.border_size = border_size

    def segment(self, image, circles):

        height, width = image.shape[:2]

        
        markers = np.zeros(
            (height, width),
            dtype=np.int32
        )

        b = self.border_size

        markers[:b, :] = 1
        markers[-b:, :] = 1
        markers[:, :b] = 1
        markers[:, -b:] = 1

        for index, circle in enumerate(circles, start=2):

            x, y = circle["center"]
            radius = circle["radius"]

            seed_radius = max(
                3,
                int(radius * self.seed_scale)
            )

            cv2.circle(
                markers,
                (x, y),
                seed_radius,
                index,
                -1
            )

        result = cv2.watershed(
            image.copy(),
            markers
        )

        return result

    
    @staticmethod
    def visualize(image, markers):

        output = image.copy()

        rng = np.random.default_rng(42)

        labels = [
            label for label in np.unique(markers)
            if label >= 2
        ]

        for label in labels:

            region = markers == label

            color = rng.integers(
                80, 256, size=3, dtype=np.uint8
            )

            output[region] = (
                0.65 * image[region]
                + 0.35 * color
            ).astype(np.uint8)

        output[markers == -1] = (0, 0, 255)

        return output
