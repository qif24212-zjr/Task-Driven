"""JSON interface for original-image pixel boxes."""
import math
from typing import TypedDict


class Detection(TypedDict):
    label: str
    confidence: float
    bbox_xyxy: list[float]


class DetectionResult(TypedDict):
    image_width: int
    image_height: int
    prompts: list[str]
    detections: list[Detection]


def validate(result: DetectionResult) -> None:
    width, height = result["image_width"], result["image_height"]
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("Invalid original image size")
    prompts = result["prompts"]
    if not isinstance(prompts, list) or not prompts or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
    ):
        raise ValueError("Invalid prompts")
    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        score = det["confidence"]
        if (det["label"] not in prompts or not math.isfinite(score)
                or not 0 <= score <= 1 or not (0 <= x1 < x2 <= width
                                               and 0 <= y1 < y2 <= height)):
            raise ValueError(f"Invalid detection: {det}")
