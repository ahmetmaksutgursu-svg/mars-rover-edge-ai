import math

from . import cekirdek as C


SENSOR_TANIMLARI = {
    "ic_sicaklik": {
        "ad": "Aracın iç sıcaklığı",
        "birim": "°C",
        "guvenli_aralik": (-10.0, 10.0),
        "delta_esigi": 1.0,
        "hassasiyet": 0.1,
        "tur": "arac_sagligi",
    },
    "dis_sicaklik": {
        "ad": "Gezegen yüzey sıcaklığı",
        "birim": "°C",
        "delta_esigi": 3.0,
        "belirgin_delta": 4.0,
        "referans_aralik": (-153.0, 20.0),
        "hassasiyet": 0.1,
        "tur": "cevresel",
    },
    "metan": {
        "ad": "Atmosferik metan gazı",
        "birim": "ppb",
        "delta_esigi": 1.0,
        "sicrama_esigi": 5.0,
        "referans_aralik": (0.2, 0.7),
        "hassasiyet": 0.01,
        "tur": "astrobiyolojik_aday",
    },
    "organik": {
        "ad": "Toprak organik madde",
        "birim": "%",
        "pozitif_esik": 0.0,
        "delta_esigi": 0.005,
        "referans_aralik": (0.0, 5.0),
        "hassasiyet": 0.001,
        "tur": "astrobiyolojik",
    },
}

VARSAYILAN_TANIM = {
    "ad": "Genel sensör",
    "birim": "",
    "delta_esigi": 1.0,
    "hassasiyet": 0.01,
    "tur": "cevresel",
}

GECMIS_UZUNLUGU = 40
ANOMALI_Z_ESIGI = 3.5
ANOMALI_EN_AZ_ORNEK = 8


def _zigzag(n):
    return (n << 1) ^ (n >> 63) if n < 0 else (n << 1)


def _varint_bayt(n):
    if n == 0:
        return 1
    bayt = 0
    while n > 0:
        n >>= 7
        bayt += 1
    return bayt


def delta_paket_boyutu(delta, hassasiyet):
    if hassasiyet <= 0:
        hassasiyet = 0.01
    tamsayi = int(round(delta / hassasiyet))
    return 5 + _varint_bayt(_zigzag(tamsayi))


HAM_PAKET_BOYUTU = 13


class SensorMotoru:
    def __init__(self, tanimlar=None):
        self.tanimlar = dict(SENSOR_TANIMLARI)
        if tanimlar:
            for k, v in tanimlar.items():
                birlesik = dict(self.tanimlar.get(k, VARSAYILAN_TANIM))
                birlesik.update(v)
                self.tanimlar[k] = birlesik

        self.son_iletilen = {}
        self.gecmis = {}
        self.bastirilan = {}

    def tanim(self, sensor):
        return self.tanimlar.get(sensor, VARSAYILAN_TANIM)

    def _gecmise_ekle(self, sensor, deger):
        d = self.gecmis.setdefault(sensor, [])
        d.append(float(deger))
        if len(d) > GECMIS_UZUNLUGU:
            del d[0]

    def _robust_z(self, sensor, deger):
        veri = self.gecmis.get(sensor, [])
        if len(veri) < ANOMALI_EN_AZ_ORNEK:
            return 0.0

        sirali = sorted(veri)
        n = len(sirali)
        medyan = sirali[n // 2] if n % 2 else (sirali[n // 2 - 1] + sirali[n // 2]) / 2.0

        sapmalar = sorted(abs(v - medyan) for v in veri)
        mad = sapmalar[n // 2] if n % 2 else (sapmalar[n // 2 - 1] + sapmalar[n // 2]) / 2.0
        if mad < 1e-9:
            return 0.0
        return 0.6745 * (deger - medyan) / mad

    def degerlendir(self, sensor, deger, ayrintili=False):
        deger = float(deger)
        t = self.tanim(sensor)
        birim = t.get("birim", "")
        onceki = self.son_iletilen.get(sensor)
        delta = None if onceki is None else deger - onceki
        mutlak_delta = abs(delta) if delta is not None else None
        z = self._robust_z(sensor, deger)
        self._gecmise_ekle(sensor, deger)

        tur = t.get("tur", "cevresel")

        if "guvenli_aralik" in t:
            alt, ust = t["guvenli_aralik"]
            if deger < alt or deger > ust:
                yon = "altına" if deger < alt else "üstüne"
                karar = C.karar_uret(
                    C.UYARI, C.KRITIK,
                    "%s %.2f%s ölçüldü; güvenli çalışma aralığının (%.0f...%.0f%s) %s çıktı. "
                    "Bilimsel veriden önce aracın elektroniğinin korunması gerekir."
                    % (t["ad"], deger, birim, alt, ust, birim, yon),
                    "Araç sağlığı telemetrisi kayıpsız kodlanıp ilk iletişim penceresinde "
                    "kuyruğun başına alındı; bilim paketleri geciktirildi. Paket: %d bayt (kayıpsız)."
                    % HAM_PAKET_BOYUTU,
                )
                return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "guvenli_aralik_disi")

            if t.get("yalnizca_esik_disi"):
                karar = C.karar_uret(
                    C.BEKLET, C.DUSUK,
                    "%s %.2f%s ölçüldü ve güvenli çalışma aralığının (%.0f...%.0f%s) içinde. "
                    "Araç sağlığı olay güdümlü bir telemetridir; sorun yokken ölçüm "
                    "bilimsel bilgi taşımaz."
                    % (t["ad"], deger, birim, alt, ust, birim),
                    "Paket üretilmedi (0 bayt iletildi, %d bayt tasarruf). Değer rover "
                    "belleğinde tutuluyor; yalnızca güvenli aralık dışına çıkıldığında "
                    "kuyruğun başına alınacak." % HAM_PAKET_BOYUTU,
                )
                return self._tamamla(sensor, deger, karar, ayrintili, delta, z,
                                     "guvenli_aralik_ici", iletildi=False)

        if "pozitif_esik" in t and deger > t["pozitif_esik"]:
            ilk_mi = onceki is None or onceki <= t["pozitif_esik"]
            karar = C.karar_uret(
                C.GONDER, C.KRITIK,
                "%s %%%.3f ölçüldü (eşik: >%%%.0f)%s. Bu kesin bir yaşam kanıtı değildir; "
                "Dünya'da doğrulama gerektiren astrobiyolojik aday sinyaldir."
                % (t["ad"], deger, t["pozitif_esik"],
                   "; görev boyunca ilk pozitif değer" if ilk_mi else ""),
                "Kayıpsız kodlama, sıkıştırma uygulanmadı. Ölçüm bağlamı (zaman, konum, "
                "sıcaklık) ile birlikte ilk iletişim penceresinde gönderilecek. Paket: %d bayt."
                % HAM_PAKET_BOYUTU,
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "organik_pozitif")

        if t.get("yalnizca_pozitif"):
            karar = C.karar_uret(
                C.BEKLET, C.DUSUK,
                "%s %%%.3f ölçüldü; pozitif eşiğin (>%%%.0f) üzerinde bir organik sinyal "
                "yok. Negatif tarama sonucu bilimsel olarak anlamlıdır ancak her sol "
                "tekrarlandığı için tek başına iletim önceliği taşımaz."
                % (t["ad"], deger, t["pozitif_esik"]),
                "Paket üretilmedi (0 bayt iletildi, %d bayt tasarruf). Negatif tarama "
                "sayacı rover belleğinde artırıldı; görev sonunda tek bir özet paketle "
                "raporlanacak." % HAM_PAKET_BOYUTU,
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z,
                                 "organik_negatif", iletildi=False)

        if delta is None:
            karar = C.karar_uret(
                C.GONDER, C.NORMAL,
                "%s için görevdeki ilk ölçüm (%.2f%s). Karşılaştırılacak önceki değer "
                "bulunmadığından delta kuralı uygulanamaz; referans noktası oluşturuluyor."
                % (t["ad"], deger, birim),
                "Tam değer referans paketi olarak gönderildi (%d bayt). Sonraki ölçümler "
                "bu değere göre delta kodlanacak." % HAM_PAKET_BOYUTU,
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "ilk_olcum")

        hassasiyet = t.get("hassasiyet", 0.01)
        paket = delta_paket_boyutu(delta, hassasiyet)
        tasarruf = 100.0 * (1.0 - paket / float(HAM_PAKET_BOYUTU))

        if "sicrama_esigi" in t and mutlak_delta >= t["sicrama_esigi"]:
            karar = C.karar_uret(
                C.GONDER, C.YUKSEK,
                "%s değerinde %.2f %s ani sıçrama (%.2f -> %.2f). Sıçrama eşiği %.1f %s. "
                "Metan, jeolojik veya biyolojik kökenli olabileceği için arka plan "
                "dalgalanmasından ayrılarak öne alınır."
                % (t["ad"], mutlak_delta, birim, onceki, deger, t["sicrama_esigi"], birim),
                "Delta kodlama + minimum sıkıştırma: %d bayt (ham pakete göre %%%.0f tasarruf). "
                "Sıçrama öncesi ölçüm de bağlam olarak eklendi (+%d bayt) ve paket yüksek "
                "öncelikli kuyruğa alındı."
                % (paket, tasarruf, HAM_PAKET_BOYUTU),
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "metan_sicramasi")

        if abs(z) >= ANOMALI_Z_ESIGI:
            oncelik = C.YUKSEK if tur in ("astrobiyolojik_aday", "astrobiyolojik") else C.NORMAL
            karar = C.karar_uret(
                C.GONDER, oncelik,
                "%s = %.2f%s sabit eşiği aşmıyor ancak sensörün kendi geçmişine göre "
                "olağandışı (dayanıklı z-skoru %.1f, eşik %.1f). Medyan+MAD analizi bunu "
                "anomali adayı olarak işaretledi."
                % (t["ad"], deger, birim, z, ANOMALI_Z_ESIGI),
                "Delta kodlandı (%d bayt) ve son %d ölçümlük pencere bağlam olarak eklendi; "
                "bilim ekibi sapmayı kendi zaman serisinde görebilir."
                % (paket, min(len(self.gecmis.get(sensor, [])), GECMIS_UZUNLUGU)),
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "istatistiksel_anomali")

        esik = t.get("delta_esigi", 1.0)
        belirgin = t.get("belirgin_delta", esik)

        if mutlak_delta >= esik:
            net = mutlak_delta >= belirgin
            karar = C.karar_uret(
                C.GONDER, C.NORMAL,
                "%s %.2f%s -> %.2f%s (%.2f%s fark). Değişim %.1f%s eşiğini aştığı için "
                "rutin dalgalanma değil, anlamlı çevresel değişim olarak sınıflandırıldı%s."
                % (t["ad"], onceki, birim, deger, birim, mutlak_delta, birim, esik, birim,
                   "" if net else " (eşik sınırı)"),
                "Tam değer yerine delta kodlandı: %d bayt (ham %d bayt, %%%.0f tasarruf). "
                "Standart kuyruğa alındı."
                % (paket, HAM_PAKET_BOYUTU, tasarruf),
            )
            return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "esik_asildi")

        sayac = self.bastirilan.get(sensor, 0) + 1
        self.bastirilan[sensor] = sayac
        karar = C.karar_uret(
            C.BEKLET, C.DUSUK,
            "%s %.2f%s -> %.2f%s; yalnızca %.2f%s fark. %.1f%s değişim eşiğinin altında "
            "kaldığı için rutin termal/atmosferik dalgalanma sayılır, yeni bilimsel bilgi taşımaz."
            % (t["ad"], onceki, birim, deger, birim, mutlak_delta, birim, esik, birim),
            "Değişim eşiği aşılmadığı için paket atlandı (0 bayt iletildi, %d bayt tasarruf). "
            "Ölçüm rover belleğinde saklanıyor; bu sensörde üst üste %d ölçüm bastırıldı. "
            "Eşik aşıldığında birikmiş özet tek pakette gönderilecek."
            % (HAM_PAKET_BOYUTU, sayac),
        )
        return self._tamamla(sensor, deger, karar, ayrintili, delta, z, "esik_altinda", iletildi=False)

    def _tamamla(self, sensor, deger, karar, ayrintili, delta, z, neden, iletildi=True):
        if iletildi:
            self.son_iletilen[sensor] = deger
            self.bastirilan[sensor] = 0

        if not ayrintili:
            return karar

        tani = {
            "sensor": sensor,
            "deger": deger,
            "delta": delta,
            "robust_z": round(z, 2),
            "tetikleyen_kural": neden,
            "iletildi": iletildi,
            "delta_referansi": self.son_iletilen.get(sensor),
            "gecmis_ornek_sayisi": len(self.gecmis.get(sensor, [])),
        }
        return karar, tani

    def durum(self):
        return {
            "son_iletilen": dict(self.son_iletilen),
            "bastirilan_olcum": dict(self.bastirilan),
            "gecmis_uzunluklari": {k: len(v) for k, v in self.gecmis.items()},
        }
