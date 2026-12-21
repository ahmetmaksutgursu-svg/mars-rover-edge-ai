from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass
class Detection:
    label: str
    ymin: int
    xmin: int
    ymax: int
    xmax: int
    confidence: int = 0
    justification: str = ""


def normalize_box(xmin: int, ymin: int, xmax: int, ymax: int, width: int, height: int):
    def clamp(value: float) -> int:
        return int(max(0, min(1000, value)))

    if width <= 0 or height <= 0:
        return 0, 0, 0, 0

    return (
        clamp((xmin / width) * 1000),
        clamp((ymin / height) * 1000),
        clamp((xmax / width) * 1000),
        clamp((ymax / height) * 1000),
    )


def format_sensor_context(last_ext_temp, last_methane, last_organic) -> str:

    def line(value, unit, label):
        if value is None:
            return f"- {label}: henüz ölçülmedi"
        return f"- {label}: {value}{unit}"

    return "\n".join([
        line(last_ext_temp, "°C", "Dış (yüzey) sıcaklığı"),
        line(last_methane, " ppb", "Atmosferik metan"),
        line(last_organic, "%", "Toprak organik madde oranı"),
    ])


def filter_by_confidence(
    detections: list[Detection], threshold: int = config.MIN_DETECTION_CONFIDENCE,
) -> tuple[list[Detection], int]:
    kept = sorted(
        (d for d in detections if d.confidence >= threshold),
        key=lambda d: d.confidence,
        reverse=True,
    )
    return kept, len(detections) - len(kept)
