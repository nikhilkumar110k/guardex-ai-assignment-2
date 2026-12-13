
import math


def circle_iou(circle_a, circle_b):
    x1, y1 = circle_a["center"]
    r1 = circle_a["radius"]

    x2, y2 = circle_b["center"]
    r2 = circle_b["radius"]

    distance = math.hypot(x2 - x1, y2 - y1)

    if distance >= r1 + r2:
        return 0.0

    if distance <= abs(r1 - r2):
        intersection = math.pi * min(r1, r2) ** 2
    else:
        a = math.acos(
            (distance**2 + r1**2 - r2**2)
            / (2 * distance * r1)
        )

        b = math.acos(
            (distance**2 + r2**2 - r1**2)
            / (2 * distance * r2)
        )

        intersection = (
            r1**2 * a
            + r2**2 * b
            - 0.5 * math.sqrt(
                (-distance+r1+r2)
                * (distance+r1-r2)
                * (distance-r1+r2)
                * (distance+r1+r2)
            )
        )

    union = math.pi * (r1**2 + r2**2) - intersection

    return intersection / union if union > 0 else 0


def suppress_duplicates(circles, threshold=0.45):
    circles = sorted(
        circles,
        key=lambda circle: circle["radius"],
        reverse=True
    )

    selected = []

    for candidate in circles:
        duplicate = any(
            circle_iou(candidate, existing) > threshold
            for existing in selected
        )

        if not duplicate:
            selected.append(candidate)

    return selected
