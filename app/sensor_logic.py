from __future__ import annotations

import os
import sys
import zlib
from dataclasses import dataclass, field

from . import config, domain

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from provision_ai.sensor_motoru import SensorMotoru

SENSOR_OVERRIDES = {
    "dis_sicaklik": {
        "delta_esigi": config.EXT_TEMP_DELTA_THRESHOLD_C,
        "belirgin_delta": config.EXT_TEMP_DELTA_THRESHOLD_C + 1.0,
    },
    "metan": {
        "delta_esigi": config.METHANE_DELTA_THRESHOLD_PPB,
        "sicrama_esigi": config.METHANE_DELTA_THRESHOLD_PPB,
    },
    "ic_sicaklik": {
        "guvenli_aralik": tuple(config.INT_TEMP_SAFE_RANGE_C),
        "yalnizca_esik_disi": True,
    },
    "organik": {
        "pozitif_esik": config.ORGANIC_SIGNIFICANCE_THRESHOLD,
        "yalnizca_pozitif": True,
    },
}

_engine = SensorMotoru(SENSOR_OVERRIDES)


def reset_state() -> None:
    global _engine
    _engine = SensorMotoru(SENSOR_OVERRIDES)


def get_engine() -> SensorMotoru:
    return _engine


@dataclass
class SensorDecision:
    should_send: bool
    binary: str | None
    compressed: bytes | None
    messages: list[str] = field(default_factory=list)
    priority: str = ""
    action: str = ""
    rationale: str = ""
    optimization: str = ""
    rule: str = ""

    def as_json(self) -> dict:
        return {
            "provison_karari": self.action,
            "oncelik_sirasi": self.priority,
            "bilimsel_gerekce": self.rationale,
            "optimizasyon_adimi": self.optimization,
        }


def float_to_compressed_binary(value: float) -> tuple[str, bytes]:
    val_str = str(value)
    bin_str = "".join(format(ord(c), "08b") for c in val_str)
    compressed = zlib.compress(bin_str.encode("utf-8"))
    return bin_str, compressed


def _evaluate(sensor: str, value: float, last_value: float | None,
              header: str, plausibility_range=None,
              plausibility_tag: str = "BİLGİ") -> SensorDecision:
    msgs = [header]

    if plausibility_range is not None:
        warning = domain.describe_plausibility(value, plausibility_range)
        if warning:
            msgs.append(f"[{plausibility_tag}] {warning}")

    if last_value is None:
        _engine.son_iletilen.pop(sensor, None)
    else:
        _engine.son_iletilen[sensor] = float(last_value)

    decision, diag = _engine.degerlendir(sensor, value, ayrintili=True)

    action = decision["provison_karari"]
    priority = decision["oncelik_sirasi"]
    should_send = action in ("GÖNDER", "UYARI")

    if should_send:
        bin_str, comp = float_to_compressed_binary(value)
    else:
        bin_str, comp = None, None

    tag = {
        "GÖNDER": "GÖNDERİLDİ",
        "UYARI": "UYARI",
        "BEKLET": "ATLANDI",
        "SİL": "ATLANDI",
    }[action]

    msgs.append(f"[{tag}] Öncelik: {priority}")
    msgs.append(f"  > Gerekçe: {decision['bilimsel_gerekce']}")
    msgs.append(f"  > İletim : {decision['optimizasyon_adimi']}")

    if should_send:
        msgs.append(f"  > Binary: {bin_str[:24]}...")
        msgs.append(f"  > Sıkıştırılmış Boyut: {len(comp)} bayt.")

    return SensorDecision(
        should_send=should_send,
        binary=bin_str,
        compressed=comp,
        messages=msgs,
        priority=priority,
        action=action,
        rationale=decision["bilimsel_gerekce"],
        optimization=decision["optimizasyon_adimi"],
        rule=diag.get("tetikleyen_kural", ""),
    )


def evaluate_ext_temp(new_value: float, last_value: float | None) -> SensorDecision:
    return _evaluate(
        "dis_sicaklik", new_value, last_value,
        header=f"Ölçülen Değer: {new_value}°C",
        plausibility_range=domain.MARS_SURFACE_TEMP_RANGE_C,
        plausibility_tag="UYARI",
    )


def evaluate_methane(new_value: float, last_value: float | None) -> SensorDecision:
    return _evaluate(
        "metan", new_value, last_value,
        header=f"Ölçülen Atmosferik Metan: {new_value} ppb",
        plausibility_range=domain.MARS_METHANE_BACKGROUND_RANGE_PPB,
    )


def evaluate_organic(value: float) -> SensorDecision:
    return _evaluate(
        "organik", value, None,
        header=f"Bulunan Karbon/Organik Oranı: %{value}",
        plausibility_range=domain.MARS_ORGANIC_CARBON_RANGE_PCT,
    )


def evaluate_int_temp(value: float) -> SensorDecision:
    return _evaluate(
        "ic_sicaklik", value, None,
        header=f"Ölçülen Değer: {value}°C",
    )
