
class DetectionFilter:

    def __init__(
        self,
        min_area=500,
        max_area=10000,
        min_solidity=0.65,
        min_aspect=0.55,
        max_aspect=1.65
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.min_solidity = min_solidity
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect

    def filter(self, features):

        accepted = []

        for item in features:

            if not self.min_area <= item["area"] <= self.max_area:
                continue

            if item["solidity"] < self.min_solidity:
                continue

            if not (
                self.min_aspect
                <= item["aspect_ratio"]
                <= self.max_aspect
            ):
                continue

            accepted.append(item)

        return accepted
