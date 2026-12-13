
import cv2


class ImagePreprocessor:

    def __init__(self, resize_width=1000):
        self.resize_width = resize_width

    def resize(self, image):
        height, width = image.shape[:2]

        if width <= self.resize_width:
            return image

        scale = self.resize_width / width
        new_height = int(height * scale)

        return cv2.resize(
            image,
            (self.resize_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    def denoise(self, image):
        return cv2.GaussianBlur(
            image,
            (5, 5),
            0
        )

    def convert_to_hsv(self, image):
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

    def process(self, image):
        image = self.resize(image)
        denoised = self.denoise(image)
        hsv = self.convert_to_hsv(denoised)

        return image, hsv
