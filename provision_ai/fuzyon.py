from . import cekirdek as C


PENCERE = 12


class Fuzyon:
    def __init__(self, pencere=PENCERE):
        self.pencere = pencere
        self.olaylar = []

    def sensor_kaydet(self, sensor, karar, tani=None):
        kayit = {
            "sensor": sensor,
            "oncelik": karar["oncelik_sirasi"],
            "kural": (tani or {}).get("tetikleyen_kural", ""),
            "deger": (tani or {}).get("deger"),
        }
        self.olaylar.append(kayit)
        if len(self.olaylar) > self.pencere:
            del self.olaylar[0]

    def _son_kural_var_mi(self, kural):
        return any(o["kural"] == kural for o in self.olaylar)

    def gorseli_degerlendir(self, karar, tani=None):
        organik = self._son_kural_var_mi("organik_pozitif")
        metan = self._son_kural_var_mi("metan_sicramasi")
        arac = self._son_kural_var_mi("guvenli_aralik_disi")

        oncelik = karar["oncelik_sirasi"]
        yeni = oncelik
        not_metni = None

        if organik and oncelik in (C.YUKSEK, C.NORMAL):
            yeni = C.KRITIK
            not_metni = (
                "FÜZYON: Aynı görev penceresinde toprak organik madde sinyali (>%0) "
                "ölçüldü. Görsel bulgu tek başına Yüksek önceliktedir; organik sinyalle "
                "aynı konumda görülmesi bu bölgeyi doğrulama gerektiren birincil hedef "
                "yapar, bu nedenle öncelik Kritik'e yükseltildi."
            )
        elif organik and oncelik in (C.DUSUK, C.GEREKSIZ):
            yeni = C.NORMAL
            not_metni = (
                "FÜZYON: Bölgede organik sinyal ölçüldüğü için görsel olarak sade olan "
                "kare bile bağlam değeri taşır; silinmek yerine standart iletime alındı."
            )
        elif metan and oncelik == C.NORMAL:
            yeni = C.YUKSEK
            not_metni = (
                "FÜZYON: Yakın zamanda metan sıçraması kaydedildi. Aynı bölgenin görseli, "
                "sıçramanın jeolojik kaynağını gösterebileceği için bir kademe öne alındı."
            )
        elif arac and oncelik in (C.NORMAL, C.YUKSEK):
            yeni = C.DUSUK
            not_metni = (
                "FÜZYON: Araç sağlığı uyarısı aktif. Enerji ve bant genişliği önce araç "
                "telemetrisine ayrıldı; bilimsel görüntü iletimi geciktirildi."
            )

        if yeni == oncelik:
            return karar, None

        politika = C.ILETIM_POLITIKASI[yeni]
        guncel = C.karar_uret(
            C.BEKLET if yeni == C.DUSUK and arac else karar["provison_karari"],
            yeni,
            karar["bilimsel_gerekce"] + " " + not_metni,
            karar["optimizasyon_adimi"] +
            " Füzyon sonrası iletim politikası güncellendi: %s sıkıştırma, %s."
            % (politika["sikistirma"], politika["gecikme"]),
        )
        return guncel, not_metni

    def durum(self):
        return {
            "pencere": self.pencere,
            "olay_sayisi": len(self.olaylar),
            "organik_aktif": self._son_kural_var_mi("organik_pozitif"),
            "metan_aktif": self._son_kural_var_mi("metan_sicramasi"),
            "arac_uyarisi": self._son_kural_var_mi("guvenli_aralik_disi"),
        }
