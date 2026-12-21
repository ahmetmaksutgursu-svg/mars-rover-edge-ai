from __future__ import annotations

import os
import sys

from . import config
from .detection import Detection, normalize_box
from .resilience import CircuitBreaker

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from provision_ai import cekirdek as _cekirdek
    from provision_ai import cokuntu as _cokuntu
    from provision_ai import goruntu as _goruntu
    from provision_ai.gorsel_motor import (
        GorselMotor, SINIF_ACIKLAMA, SINIF_GEREKCE, SINIF_ONCELIK,
    )
    from provision_ai.sinir_agi import SinirAgi
    HAS_PROVISION = True
except ImportError:  # pragma: no cover
    HAS_PROVISION = False
    GorselMotor = None
    SinirAgi = None
    _goruntu = None
    _cekirdek = None
    _cokuntu = None
    SINIF_ACIKLAMA = {}
    SINIF_GEREKCE = {}
    SINIF_ONCELIK = {}

HAS_LOCAL_VISION = HAS_PROVISION

MODEL_PATH = os.path.join(_REPO_ROOT, "provision_ai", "model.json")

CLASS_LABELS = {
    "bos_zemin": "BOŞ ZEMİN",
    "gokyuzu": "GÖKYÜZÜ",
    "genel_jeoloji": "JEOLOJİK YAPI",
    "katmanli_kayac": "KATMANLI KAYAÇ",
    "olagandisi_morfoloji": "OLAĞANDIŞI MORFOLOJİ",
    "hidratli_mineral": "HİDRATLI MİNERAL",
}

GEOMETRIC_LABEL = "ANOMALİ"
GEOMETRIC_MOTION_LABEL = "HAREKET"

IMPLAUSIBLE_ON_CHANGE = ("gokyuzu", "bos_zemin")
NEW_FORMATION_LABEL = "YENİ OLUŞUM"

UNIDENTIFIED_LABEL = "TANIMSIZ ANOMALİ"


class LocalAnomalyDetector:

    def __init__(
        self,
        min_contour_area: int = config.LOCAL_MIN_CONTOUR_AREA,
        max_detections: int = config.MAX_ANOMALIES_PER_PASS,
        confidence: int = config.LOCAL_EDGE_CONFIDENCE,
        model_path: str | None = None,
    ):
        self.min_contour_area = min_contour_area
        self.max_detections = max_detections
        self.fallback_confidence = confidence

        self.model = None
        self.model_error: str | None = None
        self.engine = None
        self.breaker = CircuitBreaker()

        self.last_mode: str | None = None
        self.last_change_ratio: float = 0.0

        if HAS_PROVISION:
            self._load_model(model_path or MODEL_PATH)

    def _load_model(self, path: str) -> None:
        try:
            if os.path.exists(path):
                self.model = SinirAgi.yukle(path)
            else:
                self.model_error = f"Model dosyası bulunamadı: {path}"
        except Exception as exc:  # pragma: no cover
            self.model = None
            self.model_error = f"Model yüklenemedi: {exc}"

        self.engine = GorselMotor(
            self.model,
            guven_esigi=config.MIN_DETECTION_CONFIDENCE / 100.0,
            azami_hedef=self.max_detections,
        )

    @property
    def is_available(self) -> bool:
        return bool(HAS_PROVISION and self.engine is not None)

    @property
    def model_active(self) -> bool:
        return bool(self.model is not None and self.breaker.can_execute())

    @property
    def model_info(self) -> dict:
        return getattr(self.model, "bilgi", {}) or {}

    @property
    def status_text(self) -> str:
        if not self.is_available:
            return "PROVISION AI: PASİF"
        if self.model is None:
            return "PROVISION AI: GEOMETRİK KİP (model yok)"
        if self.breaker.state == "OPEN":
            return "PROVISION AI: GEOMETRİK KİP (devre kesici açık)"
        accuracy = self.model_info.get("test_dogrulugu")
        if accuracy:
            return f"PROVISION AI: AKTİF (yerel model, test %{accuracy * 100:.1f})"
        return "PROVISION AI: AKTİF (yerel model)"

    def detect_single_anomalies(self, pil_image) -> list[Detection]:
        if not self.is_available or pil_image is None:
            return []
        if pil_image.size[0] < 10 or pil_image.size[1] < 10:
            return []

        frame = _goruntu.pil_den(pil_image)

        targets = self._find_targets(frame)

        try:
            renk_bolgeleri, doygunluk, sahne_medyani, _ = self.engine.renk_anomalileri(
                frame, ust_bant=config.SKY_BAND, alt_bant=config.ROVER_HARDWARE_BAND
            )
        except Exception:  # pragma: no cover
            renk_bolgeleri, doygunluk, sahne_medyani = [], None, 0.0

        for bolge in renk_bolgeleri[:self.max_detections]:
            targets = self._replace_broader(bolge["kutu"], targets)
            sinif = self._classify_box(frame, bolge["kutu"])
            if sinif is None:
                continue
            sinif["kutu"] = bolge["kutu"]
            sinif["alan"] = bolge["alan"]
            sinif["oncelik"] = SINIF_ONCELIK.get(sinif.get("sinif"), _cekirdek.NORMAL)
            if doygunluk is not None:
                sinif["doygunluk"] = self._mean_in_box(doygunluk, frame.g, bolge["kutu"])
                sinif["sahne_doygunlugu"] = sahne_medyani
            sapma = max(0.0, sahne_medyani - sinif.get("doygunluk", sahne_medyani))
            sinif["puan"] = (1.0 + 4.0 * min(1.0, sapma / 0.15)) * (bolge["alan"] ** 0.5)
            targets.append(sinif)

        targets.sort(key=lambda t: t.get("puan", 0.0), reverse=True)
        detections = self._to_detections(frame, targets[:self.max_detections], motion=False)

        if not any(d.confidence >= config.MIN_DETECTION_CONFIDENCE for d in detections):
            iz = self._trace_detection(frame)
            if iz is not None:
                detections = [iz] + detections

        return detections

    def _trace_detection(self, frame) -> "Detection | None":
        if _cokuntu is None:
            return None
        try:
            bolgeler = _cokuntu.cokuntuler(
                frame, ust_bant=config.SKY_BAND, alt_bant=config.ROVER_HARDWARE_BAND
            )
        except Exception:  # pragma: no cover
            return None
        if not bolgeler:
            return None

        bolge = bolgeler[0]
        guven = int(round(config.MIN_DETECTION_CONFIDENCE
                          + (99 - config.MIN_DETECTION_CONFIDENCE) * bolge["kanit"]))

        kutu, katilan = _cokuntu.cerceveyi_buyut(bolgeler, frame.g, frame.y)
        if kutu is None:
            kutu = bolge["kutu"]
        n_xmin, n_ymin, n_xmax, n_ymax = normalize_box(
            *kutu, frame.g, frame.y
        )
        if n_xmax <= n_xmin or n_ymax <= n_ymin:
            return None

        parcalar = ""
        if katilan:
            parcalar = (f" İzin ayrı ayrı bulunan {katilan + 1} parçası aynı "
                        "çerçevede birleştirildi.")

        tahmin = ""
        sinif = self._classify_box(frame, bolge["kutu"])
        if sinif and sinif.get("sinif"):
            ad = SINIF_ACIKLAMA.get(sinif["sinif"], sinif["sinif"])
            tahmin = (f" Sınıflandırıcının en yakın tahmini {ad} "
                      f"(%{int(round((sinif.get('guven') or 0.0) * 100))}) ama bu, "
                      "eşiğin altında kaldığı için bir teşhis sayılmaz.")

        return Detection(
            label=UNIDENTIFIED_LABEL,
            ymin=n_ymin, xmin=n_xmin, ymax=n_ymax, xmax=n_xmax,
            confidence=guven,
            justification=(
                "Zemine basılmış TOPOGRAFİK İZ: bu bölge, genis ölçekli aydınlatmanın "
                f"öngördüğünden ortalama {bolge['derinlik']:.0f} kademe daha koyu ve "
                f"koyuluk kutusunun %{bolge['dolgu'] * 100:.0f}'ini dolduruyor - yani "
                "gölge, tek bir taşın gölgesi gibi dağınık değil, yayılımlı ve "
                "kararlı. Çevresiyle aynı renkte ve aynı dokuda olduğu için renk ve "
                "kenar kanalları bu bulguyu göremez; yalnızca gölge geometrisiyle "
                "yakalanabilir. Sinir ağı bunun NE olduğunu güvenle söyleyemiyor, bu "
                "yüzden tanımsız anomali olarak işaretlendi ve doğrulama için "
                f"önceliklendirildi.{parcalar}{tahmin}"
            ),
        )

    @staticmethod
    def _replace_broader(kutu, targets, esik=0.5):
        x0, y0, x1, y1 = kutu
        alan = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
        kalan = []
        for t in targets:
            a0, b0, a1, b1 = t["kutu"]
            kx0 = max(x0, a0); ky0 = max(y0, b0)
            kx1 = min(x1, a1); ky1 = min(y1, b1)
            if kx1 > kx0 and ky1 > ky0:
                kesisim = (kx1 - kx0) * (ky1 - ky0)
                hedef_alan = max(1, (a1 - a0 + 1) * (b1 - b0 + 1))
                if kesisim / float(alan) > esik and hedef_alan > alan * 1.3:
                    continue
            kalan.append(t)
        return kalan

    def detect_dual_changes(self, pil_image1, pil_image2) -> list[Detection]:
        if not self.is_available or pil_image1 is None or pil_image2 is None:
            return []
        if pil_image2.size[0] < 10 or pil_image2.size[1] < 10:
            return []

        old_frame = _goruntu.pil_den(pil_image1)
        new_frame = _goruntu.pil_den(pil_image2)
        try:
            new_frame = self.engine.kareleri_esitle(old_frame, new_frame)
        except ValueError:
            return []

        diff_map, change_ratio, _light_shift, threshold = self.engine.fark_haritasi(
            old_frame, new_frame
        )
        self.last_change_ratio = change_ratio

        if change_ratio < self.engine.TEKRAR_ESIGI:
            self.last_mode = "tekrar"
            return []

        if change_ratio > config.FRAME_ALIGNMENT_THRESHOLD:
            self.last_mode = "bolge_esleme"
            return self._dual_by_region_matching(old_frame, new_frame)

        self.last_mode = "piksel_farki"
        targets = self._find_targets(
            new_frame, diff_map=diff_map, min_area_ratio=0.001,
        )

        for target in targets:
            target["degisim_guveni"] = self._change_confidence(
                diff_map, threshold, new_frame.g, new_frame.y, target["kutu"]
            )

        return self._to_detections(new_frame, targets, motion=True)

    def _dual_by_region_matching(self, old_frame, new_frame) -> list[Detection]:
        gen, yuk = new_frame.g, new_frame.y

        eski_bolgeler, _, _, _ = self.engine.renk_anomalileri(
            old_frame, ust_bant=config.SKY_BAND, alt_bant=config.ROVER_HARDWARE_BAND
        )
        yeni_bolgeler, doygunluk, sahne_medyani, _ = self.engine.renk_anomalileri(
            new_frame, ust_bant=config.SKY_BAND, alt_bant=config.ROVER_HARDWARE_BAND
        )

        targets = []
        for bolge in yeni_bolgeler[:self.max_detections * 3]:
            if self.engine.bolge_eslestir(bolge, eski_bolgeler, gen, yuk):
                continue

            sinif = self._classify_box(new_frame, bolge["kutu"])
            if sinif is None:
                continue
            sinif["kutu"] = bolge["kutu"]
            sinif["alan"] = bolge["alan"]
            sinif["yeni_bolge"] = True
            bolge_doygunlugu = self._mean_in_box(doygunluk, gen, bolge["kutu"])
            sinif["doygunluk"] = bolge_doygunlugu
            sinif["sahne_doygunlugu"] = sahne_medyani

            sapma = max(0.0, sahne_medyani - bolge_doygunlugu)
            sinif["degisim_guveni"] = int(min(99, 70 + 29 * min(1.0, sapma / 0.15)))
            targets.append(sinif)

        try:
            yapisal = self.engine.yapisal_degisimler(
                old_frame, new_frame,
                ust_bant=config.SKY_BAND, alt_bant=config.ROVER_HARDWARE_BAND,
            )
        except Exception:  # pragma: no cover
            yapisal = []

        for bolge in yapisal[:self.max_detections]:
            if self._overlaps_any(bolge["kutu"], targets):
                continue
            sinif = self._classify_box(new_frame, bolge["kutu"])
            if sinif is None:
                continue
            sinif["kutu"] = bolge["kutu"]
            sinif["alan"] = bolge["alan"]
            sinif["yeni_bolge"] = True
            sinif["yapisal"] = True
            sinif["degisim_guveni"] = int(min(95, 70 + 5 * bolge["hucre_sayisi"]))
            targets.append(sinif)

        targets.sort(
            key=lambda t: (t.get("degisim_guveni", 0) / 100.0 * (t.get("guven") or 0.0),
                           t["alan"]),
            reverse=True,
        )
        return self._to_detections(new_frame, targets[:self.max_detections], motion=True)

    @staticmethod
    def _overlaps_any(kutu, targets, esik=0.35):
        x0, y0, x1, y1 = kutu
        alan = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
        for t in targets:
            a0, b0, a1, b1 = t["kutu"]
            hedef_alan = max(1, (a1 - a0 + 1) * (b1 - b0 + 1))
            kx0 = max(x0, a0); ky0 = max(y0, b0)
            kx1 = min(x1, a1); ky1 = min(y1, b1)
            if kx1 > kx0 and ky1 > ky0:
                kesisim = (kx1 - kx0) * (ky1 - ky0)
                if kesisim / float(min(alan, hedef_alan)) > esik:
                    return True
        return False

    @staticmethod
    def _mean_in_box(harita, gen, kutu):
        x0, y0, x1, y1 = kutu
        toplam = 0.0
        sayac = 0
        for y in range(y0, y1 + 1):
            satir = y * gen
            for x in range(x0, x1 + 1):
                toplam += harita[satir + x]
                sayac += 1
        return toplam / max(1, sayac)

    def _classify_box(self, frame, kutu):
        if self.model is None or not self.breaker.can_execute():
            return {"kutu": kutu, "sinif": None, "guven": self.fallback_confidence / 100.0,
                    "geometrik": True}
        try:
            sonuc = self.engine._siniflandir(frame, kutu)
            self.breaker.record_success()
            return sonuc
        except Exception as exc:  # pragma: no cover
            self.model_error = f"Çıkarım hatası: {exc}"
            self.breaker.record_failure()
            return {"kutu": kutu, "sinif": None, "guven": self.fallback_confidence / 100.0,
                    "geometrik": True}

    @staticmethod
    def _change_confidence(diff_map, threshold, width, height, box) -> int:
        x0, y0, x1, y1 = box
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(width - 1, x1); y1 = min(height - 1, y1)
        if x1 <= x0 or y1 <= y0 or threshold <= 0:
            return 70

        total = 0.0
        count = 0
        for y in range(y0, y1 + 1):
            row = y * width
            for x in range(x0, x1 + 1):
                total += diff_map[row + x]
                count += 1

        if count == 0:
            return 70

        ratio = (total / count) / threshold
        return int(max(70, min(99, 70 + 29 * (ratio - 1.0))))

    def _find_targets(self, frame, diff_map=None, min_area_ratio=0.0015) -> list[dict]:
        weights = self.engine.AGIRLIK_CIFT if diff_map is not None else self.engine.AGIRLIK_TEK

        if self.model is None or not self.breaker.can_execute():
            return self._geometric_targets(frame, diff_map, min_area_ratio)

        try:
            targets, _threshold = self.engine.hedefleri_bul(
                frame, fark_haritasi=diff_map,
                en_az_alan_orani=min_area_ratio, agirliklar=weights,
            )
            self.breaker.record_success()
            return targets
        except Exception as exc:  # pragma: no cover
            self.model_error = f"Çıkarım hatası: {exc}"
            self.breaker.record_failure()
            return self._geometric_targets(frame, diff_map, min_area_ratio)

    def _geometric_targets(self, frame, diff_map, min_area_ratio) -> list[dict]:
        try:
            candidates, _threshold, _mask = self.engine._adaylar(
                frame, maske_kaynagi=diff_map, en_az_alan_orani=min_area_ratio,
            )
        except Exception:  # pragma: no cover
            return []

        return [
            {"kutu": c["kutu"], "alan": c["alan"], "sinif": None,
             "guven": self.fallback_confidence / 100.0, "geometrik": True}
            for c in candidates[:self.max_detections]
        ]

    def _to_detections(self, frame, targets, *, motion: bool) -> list[Detection]:
        detections: list[Detection] = []

        for target in targets:
            xmin, ymin, xmax, ymax = target["kutu"]
            n_xmin, n_ymin, n_xmax, n_ymax = normalize_box(
                xmin, ymin, xmax, ymax, frame.g, frame.y
            )
            if n_xmax <= n_xmin or n_ymax <= n_ymin:
                continue

            label, confidence, justification = self._describe(target, motion=motion)
            detections.append(
                Detection(
                    label=label,
                    ymin=n_ymin, xmin=n_xmin, ymax=n_ymax, xmax=n_xmax,
                    confidence=confidence,
                    justification=justification,
                )
            )

        return detections

    def _describe(self, target, *, motion: bool) -> tuple[str, int, str]:
        if target.get("geometrik") or not target.get("sinif"):
            label = GEOMETRIC_MOTION_LABEL if motion else GEOMETRIC_LABEL
            reason = (
                "Geometrik kip (sinir ağı devre dışı): iki kare arası piksel hareketi"
                if motion else
                "Geometrik kip (sinir ağı devre dışı): zeminle dokusal uyumsuzluk ve belirgin sınır"
            )
            return label, int(self.fallback_confidence), reason

        class_name = target["sinif"]
        confidence = int(round(target["guven"] * 100))
        meaning = SINIF_ACIKLAMA.get(class_name, class_name)
        reason = SINIF_GEREKCE.get(class_name, "Bilimsel bağlam değeri taşıyor")
        priority = SINIF_ONCELIK.get(class_name, "Normal")
        label = CLASS_LABELS.get(class_name, class_name.upper())

        if motion:
            change_confidence = int(target.get("degisim_guveni", 70))
            uncertain = confidence < config.MIN_DETECTION_CONFIDENCE
            implausible = class_name in IMPLAUSIBLE_ON_CHANGE

            if target.get("yapisal"):
                ad = (label if not (uncertain or implausible)
                      else NEW_FORMATION_LABEL)
                return (
                    ad,
                    change_confidence,
                    "Bu bölgenin YAPISI önceki kareye göre değişti: parlaklık, kenar "
                    "yoğunluğu ve doku ölçümleri birlikte kaydı - yani yeni bir yükselti, "
                    "çökme veya yer değiştirmiş bir oluşum söz konusu. Renk değişimi "
                    "gerektirmediği için bu bulgu yalnızca yapısal karşılaştırmayla "
                    f"yakalanabilir. Sınıflandırıcının en yakın tahmini: {meaning} "
                    f"(%{confidence}).",
                )

            if uncertain or implausible:
                if target.get("yeni_bolge"):
                    bolge_doy = target.get("doygunluk", 0.0)
                    sahne_doy = target.get("sahne_doygunlugu", 0.0)
                    return (
                        NEW_FORMATION_LABEL,
                        change_confidence,
                        "Önceki karede bu bölgede karşılığı olmayan YENİ bir oluşum. "
                        f"Renk doygunluğu {bolge_doy:.2f}, çevredeki Mars yüzeyi "
                        f"{sahne_doy:.2f} - yani regolitten belirgin şekilde farklı bir "
                        "malzeme (sıvı/buz birikintisi, tuz veya açık tonlu mineral "
                        "çökelmesi olabilir). Sınıflandırıcı türünden emin değil "
                        f"(en yakın tahmin: {meaning}, %{confidence}); doğrulama için "
                        "önceliklendirildi.",
                    )
                return (
                    NEW_FORMATION_LABEL,
                    change_confidence,
                    "İki kare arasında sonradan beliren bölge; değişim piksel farkıyla "
                    f"doğrulandı (kanıt gücü %{change_confidence}). Sınıflandırıcı bu "
                    f"bölgenin ne olduğundan emin değil (en yakın tahmin: {meaning}, "
                    f"%{confidence}), bu nedenle tanımlanamayan yeni oluşum olarak "
                    "işaretlendi ve doğrulama için önceliklendirildi.",
                )

        if motion and target.get("yeni_bolge"):
            bolge_doy = target.get("doygunluk", 0.0)
            sahne_doy = target.get("sahne_doygunlugu", 0.0)
            justification = (
                "Önceki karede karşılığı yok - SONRADAN BELİRDİ. Sınıflandırıcı: "
                f"{meaning} (%{confidence}). Renk doygunluğu {bolge_doy:.2f}, "
                f"çevredeki Mars yüzeyi {sahne_doy:.2f}. {reason}. "
                f"Öncelik: {priority}."
            )
        elif motion:
            justification = (
                f"Sonradan beliren/değişen bölge - {meaning}. {reason}. "
                f"Öncelik: {priority}."
            )
        else:
            justification = f"{meaning[0].upper()}{meaning[1:]}. {reason}. Öncelik: {priority}."

        return label, confidence, justification
