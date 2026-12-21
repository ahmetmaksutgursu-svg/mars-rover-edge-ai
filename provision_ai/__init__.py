import os
import time

from . import cekirdek as C
from .cekirdek import (GONDER, BEKLET, UYARI, SIL,
                       KRITIK, YUKSEK, NORMAL, DUSUK, GEREKSIZ,
                       json_metni)
from .sensor_motoru import SensorMotoru, SENSOR_TANIMLARI
from .fuzyon import Fuzyon

__version__ = "1.0"
__all__ = [
    "PROVISION", "karar_ver", "gorsel_analiz", "json_metni",
    "GONDER", "BEKLET", "UYARI", "SIL",
    "KRITIK", "YUKSEK", "NORMAL", "DUSUK", "GEREKSIZ",
]

PAKET_KLASORU = os.path.dirname(os.path.abspath(__file__))
VARSAYILAN_MODEL = os.path.join(PAKET_KLASORU, "model.json")


class PROVISION:

    def __init__(self, model_yolu=None, roi_klasoru=None,
                 guven_esigi=0.70, fuzyon_acik=True, sensor_tanimlari=None):
        self.sensor_motoru = SensorMotoru(sensor_tanimlari)
        self.roi_klasoru = roi_klasoru
        self.fuzyon = Fuzyon() if fuzyon_acik else None

        self.model_yolu = model_yolu or VARSAYILAN_MODEL
        self.ag = None
        self.model_bilgisi = {}
        self._model_yukle()

        self._gorsel_motor = None
        self._guven_esigi = guven_esigi

        self.telemetri = []
        self.kuyruk = []

    def _model_yukle(self):
        if not os.path.exists(self.model_yolu):
            return
        try:
            from .sinir_agi import SinirAgi
            self.ag = SinirAgi.yukle(self.model_yolu)
            self.model_bilgisi = getattr(self.ag, "bilgi", {}) or {}
        except Exception as hata:  # pragma: no cover
            self.ag = None
            self.model_bilgisi = {"hata": str(hata)}

    @property
    def gorsel_motor(self):
        if self._gorsel_motor is None:
            from .gorsel_motor import GorselMotor
            self._gorsel_motor = GorselMotor(self.ag, guven_esigi=self._guven_esigi)
        return self._gorsel_motor

    @property
    def model_var(self):
        return self.ag is not None

    def sensor(self, ad, deger, ayrintili=False):
        karar, tani = self.sensor_motoru.degerlendir(ad, deger, ayrintili=True)
        tani["deger"] = float(deger)

        if self.fuzyon:
            self.fuzyon.sensor_kaydet(ad, karar, tani)

        self._kaydet("sensor", ad, karar, tani)
        return (karar, tani) if ayrintili else karar

    def gorsel(self, yol, onceki=None, ayrintili=False):
        motor = self.gorsel_motor
        if onceki:
            karar, tani = motor.cift_kare(onceki, yol,
                                          roi_klasoru=self.roi_klasoru, ayrintili=True)
        else:
            karar, tani = motor.tek_kare(yol,
                                         roi_klasoru=self.roi_klasoru, ayrintili=True)

        if self.fuzyon:
            karar, notu = self.fuzyon.gorseli_degerlendir(karar, tani)
            if notu:
                tani["fuzyon_notu"] = notu

        tani["dosya"] = yol
        self._kaydet("gorsel", os.path.basename(yol), karar, tani)
        return (karar, tani) if ayrintili else karar

    def _kaydet(self, tur, kaynak, karar, tani):
        kayit = {
            "zaman": time.time(),
            "tur": tur,
            "kaynak": kaynak,
            "karar": karar["provison_karari"],
            "oncelik": karar["oncelik_sirasi"],
            "gerekce": karar["bilimsel_gerekce"],
            "optimizasyon": karar["optimizasyon_adimi"],
            "tani": tani,
        }
        self.telemetri.append(kayit)

        if karar["provison_karari"] in (C.GONDER, C.UYARI):
            self.kuyruk.append({
                "sira": C.ONCELIK_SIRASI[karar["oncelik_sirasi"]],
                "zaman": kayit["zaman"],
                "tur": tur,
                "kaynak": kaynak,
                "oncelik": karar["oncelik_sirasi"],
                "karar": karar,
            })

    def iletim_sirasi(self):
        return sorted(self.kuyruk, key=lambda p: (p["sira"], p["zaman"]))

    def pencere_bosalt(self, bant_genisligi_bayt=None):
        gonderilen = []
        for paket in self.iletim_sirasi():
            gonderilen.append(paket)
        self.kuyruk = []
        return gonderilen

    def ozet(self):
        sayim = {}
        oncelikler = {}
        for k in self.telemetri:
            sayim[k["karar"]] = sayim.get(k["karar"], 0) + 1
            oncelikler[k["oncelik"]] = oncelikler.get(k["oncelik"], 0) + 1
        return {
            "toplam_karar": len(self.telemetri),
            "kararlar": sayim,
            "oncelikler": oncelikler,
            "kuyrukta_bekleyen": len(self.kuyruk),
            "model_yuklu": self.model_var,
        }

    def csv_yaz(self, yol):
        import csv
        with open(yol, "w", newline="", encoding="utf-8-sig") as f:
            yazici = csv.writer(f, delimiter=";")
            yazici.writerow(["zaman", "tur", "kaynak", "karar", "oncelik",
                             "tetikleyen_kural", "bilimsel_gerekce", "optimizasyon_adimi"])
            for k in self.telemetri:
                yazici.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(k["zaman"])),
                    k["tur"], k["kaynak"], k["karar"], k["oncelik"],
                    (k["tani"] or {}).get("tetikleyen_kural", ""),
                    k["gerekce"], k["optimizasyon"],
                ])
        return yol


_varsayilan = None


def _motor():
    global _varsayilan
    if _varsayilan is None:
        _varsayilan = PROVISION()
    return _varsayilan


def karar_ver(sensor, deger):
    return _motor().sensor(sensor, deger)


def gorsel_analiz(yol, onceki=None):
    return _motor().gorsel(yol, onceki=onceki)
