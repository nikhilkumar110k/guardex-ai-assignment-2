
import cv2


class FruitVisualizer:

    @staticmethod
    def draw(image, features, classifier):

        output = image.copy()

        for fruit in features:

            prediction = classifier.classify(fruit)

            x, y, w, h = fruit["bbox"]

            if prediction == "Apple":
                color = (0, 255, 0)

            elif prediction == "Orange":
                color = (0, 165, 255)

            else:
                color = (128, 128, 128)

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                output,
                prediction,
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

        return output
