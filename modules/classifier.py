
class FruitClassifier:

    def classify(self, features):

        circularity = features["circularity"]
        aspect_ratio = features["aspect_ratio"]
        solidity = features["solidity"]

        if solidity < 0.60 or circularity < 0.20:
            return "Unknown"

        if (
            circularity >= 0.60
            and 0.85 <= aspect_ratio <= 1.20
        ):
            return "Apple"

        if (
            circularity >= 0.30
            and solidity >= 0.75
        ):
            return "Orange"

        return "Unknown"
