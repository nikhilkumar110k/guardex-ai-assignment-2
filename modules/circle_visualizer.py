
import cv2


class CircleVisualizer:

    @staticmethod
    def draw(image, circles):

        output = image.copy()

        for index, circle in enumerate(circles, start=1):

            x, y = circle["center"]
            radius = circle["radius"]

            cv2.circle(
                output,
                (x, y),
                radius,
                (0, 255, 0),
                2
            )

            cv2.circle(
                output,
                (x, y),
                3,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                output,
                str(index),
                (x - 5, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        cv2.putText(
            output,
            f"Candidates: {len(circles)}",
            (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 0),
            1
        )

        return output
