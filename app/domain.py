from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorRange:
    minimum: float
    maximum: float
    unit: str
    reference_note: str

    def label(self) -> str:
        return f"Referans: {self.minimum:g}{self.unit} - {self.maximum:g}{self.unit}"


MARS_SURFACE_TEMP_RANGE_C = SensorRange(
    -153.0, 20.0, "°C",
    "Mars yüzeyinde kutup kışından ekvator öğlenine kadar gözlenen genel sıcaklık aralığı.",
)

MARS_METHANE_BACKGROUND_RANGE_PPB = SensorRange(
    0.2, 0.7, "ppb",
    "Gale Krateri'nde Curiosity'nin ölçtüğü mevsimsel arka plan metan seviyesi; "
    "ani sıçramalar (eşik üstü fark) olası biyojenik/jeolojik kaynaklı bir anomali sayılır.",
)

MARS_ORGANIC_CARBON_RANGE_PCT = SensorRange(
    0.0, 5.0, "%",
    "Toprak örneklerinde tespit edilen organik karbon oranları genelde eser miktardadır; "
    "%0'ın üzeri bilimsel açıdan her zaman öncelikli inceleme gerektirir.",
)

ROVER_INTERNAL_SAFE_RANGE_C = SensorRange(
    -10.0, 10.0, "°C",
    "Aracın elektronik aksamı için üretici tarafından belirtilen güvenli çalışma aralığı.",
)


def describe_plausibility(value: float, sensor_range: SensorRange) -> str | None:
    if value < sensor_range.minimum or value > sensor_range.maximum:
        return (
            f"Girilen değer ({value:g}{sensor_range.unit}) bilinen referans aralığının "
            f"({sensor_range.minimum:g}-{sensor_range.maximum:g}{sensor_range.unit}) dışında. "
            f"{sensor_range.reference_note}"
        )
    return None
