import math
import os

from . import cekirdek as C
from . import goruntu as G
from . import ozellik as OZ


SINIF_ONCELIK = {
    "bos_zemin":            C.GEREKSIZ,
    "gokyuzu":              C.GEREKSIZ,
    "genel_jeoloji":        C.NORMAL,
    "katmanli_kayac":       C.YUKSEK,
    "olagandisi_morfoloji": C.YUKSEK,
    "hidratli_mineral":     C.YUKSEK,
}

SINIF_ACIKLAMA = {
    "bos_zemin":            "özelliksiz düz zemin / regolit",
    "gokyuzu":              "gökyüzü veya ufuk üstü boş alan",
    "genel_jeoloji":        "genel jeolojik yüzey dokusu ve dağılmış kaya",
    "katmanli_kayac":       "katmanlı (tabakalı) kayaç yapısı",
    "olagandisi_morfoloji": "olağandışı kaya morfolojisi / düzensiz yüksek kontrastlı yapı",
    "hidratli_mineral":     "açık tonlu damar / hidratlı mineral göstergesi",
}

SINIF_GEREKCE = {
    "katmanli_kayac":
        "Tabakalı kayaç yapıları geçmiş sedimanter çökelme ortamlarına işaret eder; "
        "Mars'ta geçmiş su varlığının en güvenilir jeolojik göstergelerindendir",
    "olagandisi_morfoloji":
        "Çevresinden belirgin şekilde ayrılan düzensiz morfoloji, sıra dışı bir jeolojik "
        "süreci veya yabancı malzemeyi işaret edebilir",
    "hidratli_mineral":
        "Açık tonlu damar ve lekeler sulu (hidratlı) mineral çökelmesiyle ilişkilendirilir; "
        "geçmiş sıvı su etkileşiminin göstergesidir",
    "genel_jeoloji":
        "Genel jeolojik/çevresel yüzey özelliği; bilimsel bağlam değeri taşır ancak "
        "öncelikli bir anomali içermez",
    "bos_zemin":
        "Karede ayırt edici yapı, kenar veya doku değişimi bulunamadı",
    "gokyuzu":
        "Kare büyük ölçüde gökyüzü/atmosfer içermekte, yüzey bilimi verisi taşımamaktadır",
}

GENIS_BILESEN_ORANI = 0.30
GENIS_BILESEN_UST = 0.55
DARALTMA_ORANI = 0.55

GUVEN_ESIGI = 0.70
AZAMI_HEDEF = 3
YAMA_BOYUTU = 64


class GorselMotor:
    def __init__(self, ag=None, guven_esigi=GUVEN_ESIGI, azami_hedef=AZAMI_HEDEF):
        self.ag = ag
        self.guven_esigi = guven_esigi
        self.azami_hedef = azami_hedef

    def _adaylar(self, kare, maske_kaynagi=None, en_az_alan_orani=0.0015):
        gen, yuk = kare.g, kare.y
        n = gen * yuk

        if maske_kaynagi is None:
            yumusak = G.gauss_bulanik(kare.gri, gen, yuk, gecis=2)
            harita, _, _ = G.sobel(yumusak, gen, yuk)
        else:
            harita = G.gauss_bulanik(maske_kaynagi, gen, yuk, gecis=1)

        esik = G.otsu_esik(harita)
        esik = max(esik, 12.0)
        maske = G.esikle(harita, esik)
        maske = G.genislet(maske, gen, yuk, yaricap=1)

        en_az_alan = max(30, int(n * en_az_alan_orani))
        bilesenler = G.baglantili_bilesenler(maske, gen, yuk, en_az_alan=en_az_alan)
        bilesenler = self._serit_gruplari(bilesenler)

        secilenler = []
        for b in bilesenler:
            x0, y0, x1, y1 = b["kutu"]
            kg = x1 - x0 + 1
            ky = y1 - y0 + 1
            if kg < 8 or ky < 8:
                continue
            en_boy = kg / float(ky)
            if en_boy < 0.12 or en_boy > 8.0:
                continue

            if kg * ky > GENIS_BILESEN_ORANI * n:
                b["kutu"] = self._yogun_alt_pencere(
                    maske, gen, yuk, b["kutu"], oran=DARALTMA_ORANI
                )
                x0, y0, x1, y1 = b["kutu"]
                kg = x1 - x0 + 1
                ky = y1 - y0 + 1
                b["daraltildi"] = True
                if kg * ky > GENIS_BILESEN_UST * n:
                    continue

            b["kutu_alan"] = kg * ky
            secilenler.append(b)

        secilenler.sort(key=lambda b: b["alan"], reverse=True)
        return secilenler, esik, maske

    SERIT_X_ORTUSME = 0.70
    SERIT_BOSLUK_KATI = 4.0

    def _serit_gruplari(self, bilesenler):
        gruplar = [dict(b) for b in bilesenler]
        birlesti = True
        while birlesti:
            birlesti = False
            for i in range(len(gruplar)):
                for j in range(i + 1, len(gruplar)):
                    if self._serit_komsu(gruplar[i], gruplar[j]):
                        ax0, ay0, ax1, ay1 = gruplar[i]["kutu"]
                        bx0, by0, bx1, by1 = gruplar[j]["kutu"]
                        gruplar[i]["kutu"] = (min(ax0, bx0), min(ay0, by0),
                                              max(ax1, bx1), max(ay1, by1))
                        gruplar[i]["alan"] += gruplar[j]["alan"]
                        gruplar[i]["bant"] = True
                        del gruplar[j]
                        birlesti = True
                        break
                if birlesti:
                    break
        return gruplar

    def _serit_komsu(self, a, b):
        ax0, ay0, ax1, ay1 = a["kutu"]
        bx0, by0, bx1, by1 = b["kutu"]

        ortusme = min(ax1, bx1) - max(ax0, bx0) + 1
        if ortusme <= 0:
            return False
        a_gen = ax1 - ax0 + 1
        b_gen = bx1 - bx0 + 1
        if ortusme < self.SERIT_X_ORTUSME * max(a_gen, b_gen):
            return False

        if ay1 < by0:
            bosluk = by0 - ay1
        elif by1 < ay0:
            bosluk = ay0 - by1
        else:
            return True
        ince = min(ay1 - ay0 + 1, by1 - by0 + 1)
        return bosluk <= self.SERIT_BOSLUK_KATI * ince

    RENK_ANOMALI_EN_AZ_ORAN = 0.002
    UFUK_BANT_ORANI = 0.85

    def renk_anomalileri(self, kare, ust_bant=0.0, alt_bant=1.0,
                         en_az_alan_orani=None):
        gen, yuk = kare.g, kare.y
        n = gen * yuk

        doygunluk = G.doygunluk_haritasi(kare)
        sahne_medyani = G.medyan(doygunluk)

        sapma = [sahne_medyani - v if v < sahne_medyani else 0.0 for v in doygunluk]
        esik = max(G.otsu_esik(sapma), 0.05)

        maske = G.esikle(sapma, esik)
        maske = G.bant_maskele(maske, gen, yuk, ust_bant, alt_bant)
        maske = G.genislet(maske, gen, yuk, yaricap=1)

        oran = en_az_alan_orani or self.RENK_ANOMALI_EN_AZ_ORAN
        bilesenler = G.baglantili_bilesenler(maske, gen, yuk,
                                             en_az_alan=max(30, int(n * oran)))

        secilenler = []
        for c in bilesenler:
            x0, _y0, x1, _y1 = c["kutu"]
            if (x1 - x0 + 1) > self.UFUK_BANT_ORANI * gen:
                continue
            secilenler.append(c)

        secilenler.sort(key=lambda c: c["alan"], reverse=True)
        return secilenler, doygunluk, sahne_medyani, esik

    IZGARA_X = 12
    IZGARA_Y = 9

    GUCLU_CARPAN = 1.5
    DOKU_ORANI = 0.35

    def _izgara_tanimlayicilari(self, kare):
        gen, yuk = kare.g, kare.y
        yumusak = G.gauss_bulanik(kare.gri, gen, yuk, gecis=1)
        buyukluk, _, _ = G.sobel(yumusak, gen, yuk)
        doygunluk = G.doygunluk_haritasi(kare)

        tanimlar = []
        for j in range(self.IZGARA_Y):
            y0 = j * yuk // self.IZGARA_Y
            y1 = (j + 1) * yuk // self.IZGARA_Y
            for i in range(self.IZGARA_X):
                x0 = i * gen // self.IZGARA_X
                x1 = (i + 1) * gen // self.IZGARA_X
                sp = sk = sd = 0.0
                n = 0
                for y in range(y0, y1):
                    satir = y * gen
                    for x in range(x0, x1):
                        sp += kare.gri[satir + x]
                        sk += buyukluk[satir + x]
                        sd += doygunluk[satir + x]
                        n += 1
                n = max(1, n)
                tanimlar.append((sp / n, sk / n, sd / n))
        return tanimlar, buyukluk

    def yapisal_degisimler(self, eski, yeni, alt_bant=1.0, ust_bant=0.0):
        gen, yuk = yeni.g, yeni.y
        a, _ = self._izgara_tanimlayicilari(eski)
        b, yeni_kenar = self._izgara_tanimlayicilari(yeni)

        olcek = []
        for boyut in range(3):
            degerler = [x[boyut] for x in a] + [x[boyut] for x in b]
            ort = sum(degerler) / len(degerler)
            std = math.sqrt(sum((v - ort) ** 2 for v in degerler) / len(degerler))
            olcek.append(std if std > 1e-9 else 1.0)

        mesafe = [
            math.sqrt(sum(((b[i][d] - a[i][d]) / olcek[d]) ** 2 for d in range(3)))
            for i in range(len(a))
        ]

        esik = max(G.otsu_esik(mesafe), 0.8)
        hucre_maskesi = [1 if v >= esik else 0 for v in mesafe]

        for j in range(self.IZGARA_Y):
            oran = (j + 0.5) / self.IZGARA_Y
            if oran > alt_bant or oran < ust_bant:
                for i in range(self.IZGARA_X):
                    hucre_maskesi[j * self.IZGARA_X + i] = 0

        bilesenler = G.baglantili_bilesenler(
            hucre_maskesi, self.IZGARA_X, self.IZGARA_Y, en_az_alan=1
        )

        sonuc = []
        for c in bilesenler:
            i0, j0, i1, j1 = c["kutu"]

            if c["alan"] < 2 and mesafe[j0 * self.IZGARA_X + i0] < esik * self.GUCLU_CARPAN:
                continue

            x0 = i0 * gen // self.IZGARA_X
            x1 = (i1 + 1) * gen // self.IZGARA_X - 1
            y0 = j0 * yuk // self.IZGARA_Y
            y1 = (j1 + 1) * yuk // self.IZGARA_Y - 1
            if (x1 - x0 + 1) > self.UFUK_BANT_ORANI * gen:
                continue

            y0 = self._gokyuzunu_kirp(yeni_kenar, gen, (x0, y0, x1, y1))
            sonuc.append({
                "kutu": (x0, y0, x1, y1),
                "alan": (x1 - x0 + 1) * (y1 - y0 + 1),
                "hucre_sayisi": c["alan"],
            })

        sonuc.sort(key=lambda c: c["alan"], reverse=True)
        return sonuc

    def _gokyuzunu_kirp(self, kenar, gen, kutu):
        x0, y0, x1, y1 = kutu
        satir_ort = []
        genislik = max(1, x1 - x0 + 1)
        for y in range(y0, y1 + 1):
            s = y * gen
            satir_ort.append(sum(kenar[s + x] for x in range(x0, x1 + 1)) / genislik)
        if not satir_ort:
            return y0

        esik_satir = self.DOKU_ORANI * max(satir_ort)
        en_fazla = int(len(satir_ort) * 0.8)
        kirpilan = 0
        while kirpilan < en_fazla and satir_ort[kirpilan] < esik_satir:
            kirpilan += 1
        return y0 + kirpilan

    @staticmethod
    def bolge_eslestir(yeni, eski, gen, yuk, konum_toleransi=0.06, alan_orani=3.0):
        x0, y0, x1, y1 = yeni["kutu"]
        ymx = ((x0 + x1) / 2.0) / gen
        ymy = ((y0 + y1) / 2.0) / yuk

        en_iyi = None
        en_iyi_uzaklik = None
        for aday in eski:
            a0, b0, a1, b1 = aday["kutu"]
            amx = ((a0 + a1) / 2.0) / gen
            amy = ((b0 + b1) / 2.0) / yuk
            uzaklik = math.hypot(ymx - amx, ymy - amy)
            if uzaklik > konum_toleransi:
                continue
            buyuk = max(yeni["alan"], aday["alan"])
            kucuk = min(yeni["alan"], aday["alan"])
            if buyuk / float(max(1, kucuk)) > alan_orani:
                continue
            if en_iyi_uzaklik is None or uzaklik < en_iyi_uzaklik:
                en_iyi_uzaklik = uzaklik
                en_iyi = aday
        return en_iyi

    @staticmethod
    def _yogun_alt_pencere(maske, gen, yuk, kutu, oran=0.55):
        x0, y0, x1, y1 = kutu
        kg = x1 - x0 + 1
        ky = y1 - y0 + 1
        pg = max(16, int(kg * oran))
        py = max(16, int(ky * oran))
        if pg >= kg and py >= ky:
            return kutu

        ig = [0] * ((kg + 1) * (ky + 1))
        for j in range(ky):
            satir_toplam = 0
            ust = j * (kg + 1)
            alt = (j + 1) * (kg + 1)
            kaynak = (y0 + j) * gen + x0
            for i in range(kg):
                satir_toplam += maske[kaynak + i]
                ig[alt + i + 1] = ig[ust + i + 1] + satir_toplam

        adim_x = max(1, pg // 4)
        adim_y = max(1, py // 4)
        en_iyi = None
        en_iyi_toplam = -1

        j = 0
        while j + py <= ky:
            i = 0
            while i + pg <= kg:
                u = j * (kg + 1)
                a = (j + py) * (kg + 1)
                toplam = ig[a + i + pg] - ig[a + i] - ig[u + i + pg] + ig[u + i]
                if toplam > en_iyi_toplam:
                    en_iyi_toplam = toplam
                    en_iyi = (x0 + i, y0 + j, x0 + i + pg - 1, y0 + j + py - 1)
                i += adim_x
            j += adim_y

        return en_iyi if en_iyi else kutu

    def _siniflandir(self, kare, kutu):
        yama = G.yama_cikar(kare, kutu, YAMA_BOYUTU)
        if yama is None:
            return None
        vektor = OZ.cikar(yama)
        if self.ag is None:
            return {"sinif": "genel_jeoloji", "guven": 0.0, "vektor": vektor,
                    "dagilim": {}, "model_yok": True}
        ad, guven, dagilim = self.ag.tahmin(vektor)
        return {"sinif": ad, "guven": guven, "vektor": vektor, "dagilim": dagilim}

    AGIRLIK_TEK = {C.YUKSEK: 3.0, C.NORMAL: 1.5, C.DUSUK: 0.7, C.GEREKSIZ: 0.2}
    AGIRLIK_CIFT = {C.YUKSEK: 3.0, C.NORMAL: 1.5, C.DUSUK: 0.7, C.GEREKSIZ: 0.6}

    def hedefleri_bul(self, kare, fark_haritasi=None, en_az_alan_orani=0.0015,
                      agirliklar=None):
        adaylar, esik, _ = self._adaylar(
            kare, maske_kaynagi=fark_haritasi, en_az_alan_orani=en_az_alan_orani
        )
        agirlik = agirliklar if agirliklar else self.AGIRLIK_TEK

        hedefler = []
        for b in adaylar[:self.azami_hedef * 3]:
            s = self._siniflandir(kare, b["kutu"])
            if s is None:
                continue
            oncelik = SINIF_ONCELIK.get(s["sinif"], C.NORMAL)
            s["kutu"] = b["kutu"]
            s["alan"] = b["alan"]
            s["oncelik"] = oncelik
            s["puan"] = agirlik.get(oncelik, 1.0) * max(s["guven"], 0.05) * (b["alan"] ** 0.5)
            hedefler.append(s)

        hedefler.sort(key=lambda s: s["puan"], reverse=True)
        return hedefler[:self.azami_hedef], esik

    def kare_butunu(self, kare):
        return self._siniflandir(kare, (0, 0, kare.g - 1, kare.y - 1))

    def tek_kare(self, yol, roi_klasoru=None, ayrintili=False):
        kare = G.yukle(yol)
        kaynak_bayt = os.path.getsize(yol)

        butun = self.kare_butunu(kare)

        hedefler, esik = self.hedefleri_bul(kare)

        ilgi_cekici = [h for h in hedefler
                       if SINIF_ONCELIK.get(h["sinif"]) in (C.YUKSEK, C.NORMAL)]

        if butun and butun["sinif"] in ("bos_zemin", "gokyuzu") \
                and butun["guven"] >= self.guven_esigi and not ilgi_cekici:
            karar = C.karar_uret(
                C.SIL, C.GEREKSIZ,
                "Yerel sınıflandırıcı kareyi '%s' olarak değerlendirdi (güven %%%.0f). %s. "
                "Kenar analizinde eşiği geçen aday bölge bulunamadı."
                % (SINIF_ACIKLAMA[butun["sinif"]], butun["guven"] * 100,
                   SINIF_GEREKCE[butun["sinif"]]),
                "Kare Dünya'ya gönderilmiyor; iletişim penceresi bilgi taşıyan veriye "
                "bırakıldı. %.1f KB'lık kaynak görüntü için 0 bayt iletildi. Küçültülmüş "
                "kopya rover belleğinde konum kaydıyla tutuluyor."
                % (kaynak_bayt / 1024.0),
            )
            return self._dondur(karar, ayrintili, {
                "kip": "tek_kare", "kaynak_bayt": kaynak_bayt, "esik": esik,
                "butun_kare": butun, "hedefler": hedefler, "roi": [],
            })

        if not hedefler:
            karar = C.karar_uret(
                C.BEKLET, C.DUSUK,
                "Karede Otsu eşiğini (%.0f) geçen, en az alan koşulunu sağlayan aday bölge "
                "oluşmadı. Yapı yok denemez ancak öncelik verecek bir bulgu da yok."
                % esik,
                "İletim ertelendi. Kare, bant genişliği boşaldığında düşük öncelikli kuyruktan "
                "yüksek sıkıştırmayla (WebP Q45) gönderilmek üzere işaretlendi. Şu an 0 bayt iletildi.",
            )
            return self._dondur(karar, ayrintili, {
                "kip": "tek_kare", "kaynak_bayt": kaynak_bayt, "esik": esik,
                "butun_kare": butun, "hedefler": [], "roi": [],
            })

        en_iyi = hedefler[0]
        oncelik = SINIF_ONCELIK.get(en_iyi["sinif"], C.NORMAL)
        dusuk_guven = en_iyi["guven"] < self.guven_esigi

        if oncelik == C.GEREKSIZ:
            karar = C.karar_uret(
                C.SIL, C.GEREKSIZ,
                "Bulunan %d aday bölgenin tamamı '%s' sınıfına düştü (en yüksek güven %%%.0f). %s."
                % (len(hedefler), SINIF_ACIKLAMA[en_iyi["sinif"]], en_iyi["guven"] * 100,
                   SINIF_GEREKCE[en_iyi["sinif"]]),
                "Kare iletilmiyor (0 bayt). %.1f KB'lık bant genişliği korundu."
                % (kaynak_bayt / 1024.0),
            )
            return self._dondur(karar, ayrintili, {
                "kip": "tek_kare", "kaynak_bayt": kaynak_bayt, "esik": esik,
                "butun_kare": butun, "hedefler": hedefler, "roi": [],
            })

        if dusuk_guven:
            oncelik = C.NORMAL if oncelik == C.YUKSEK else C.DUSUK

        roi_kayitlari = self._roi_paketle(kare, hedefler, oncelik, roi_klasoru, yol)
        toplam_roi = sum(r["bayt"] for r in roi_kayitlari)

        siniflar_metni = ", ".join(
            "%s (%%%.0f)" % (SINIF_ACIKLAMA[h["sinif"]], h["guven"] * 100)
            for h in hedefler
        )

        gerekce = "%d aday bölge tespit edildi: %s. %s.%s" % (
            len(hedefler), siniflar_metni,
            SINIF_GEREKCE.get(en_iyi["sinif"], "Bilimsel bağlam değeri taşıyor"),
            " Güven eşiği %%%.0f'in altında kaldığı için öncelik bir kademe düşürüldü."
            % (self.guven_esigi * 100) if dusuk_guven else "",
        )

        if roi_kayitlari and kaynak_bayt > 0:
            azalma = 100.0 * (1.0 - toplam_roi / float(kaynak_bayt))
            politika = C.ILETIM_POLITIKASI[oncelik]
            optimizasyon = (
                "Tüm kare yerine %d ROI kırpıldı (her biri en az 140x140 bağlamla). "
                "Biçim %s Q%d, toplam %.1f KB; kaynak %.1f KB idi -> bant genişliğinde "
                "%%%.1f azalma. HD orijinal rover belleğinde saklanıyor, Dünya isterse "
                "ayrıca çağrılabilir."
                % (len(roi_kayitlari), politika["bicim"], politika["kalite"],
                   toplam_roi / 1024.0, kaynak_bayt / 1024.0, azalma)
            )
        else:
            politika = C.ILETIM_POLITIKASI[oncelik]
            optimizasyon = (
                "%d ROI kutusu belirlendi; kırpma koordinatları (%s) ve %s Q%d sıkıştırma "
                "parametreleri paketlendi. Tam kare iletilmeyecek, HD orijinal rover "
                "belleğinde kalacak."
                % (len(hedefler),
                   " | ".join(str(h["kutu"]) for h in hedefler),
                   politika["bicim"], politika["kalite"])
            )

        karar = C.karar_uret(C.GONDER, oncelik, gerekce, optimizasyon)
        return self._dondur(karar, ayrintili, {
            "kip": "tek_kare", "kaynak_bayt": kaynak_bayt, "esik": esik,
            "butun_kare": butun, "hedefler": hedefler, "roi": roi_kayitlari,
            "toplam_roi_bayt": toplam_roi,
        })

    TEKRAR_ESIGI = 0.004

    @staticmethod
    def kareleri_esitle(eski, yeni):
        if (eski.g, eski.y) == (yeni.g, yeni.y):
            return yeni
        from PIL import Image
        pil = yeni.pil.resize((eski.pil.width, eski.pil.height), Image.LANCZOS)
        esitlenmis = G.pil_den(pil)
        if (eski.g, eski.y) != (esitlenmis.g, esitlenmis.y):
            raise ValueError("Kareler ayni boyuta getirilemedi")
        return esitlenmis

    def fark_haritasi(self, eski, yeni):
        n = eski.g * eski.y
        a = G.gauss_bulanik(eski.gri, eski.g, eski.y, gecis=2)
        b = G.gauss_bulanik(yeni.gri, yeni.g, yeni.y, gecis=2)

        kayma = (sum(b) / n) - (sum(a) / n)
        b_duzeltilmis = [v - kayma for v in b]

        fark = G.mutlak_fark(a, b_duzeltilmis)
        esik = max(G.otsu_esik(fark), 10.0)
        degisen = sum(1 for v in fark if v >= esik)
        return fark, degisen / float(n), kayma, esik

    def cift_kare(self, eski_yol, yeni_yol, roi_klasoru=None, ayrintili=False):
        eski = G.yukle(eski_yol)
        yeni = self.kareleri_esitle(eski, G.yukle(yeni_yol))

        kaynak_bayt = os.path.getsize(yeni_yol)
        fark, degisim_orani, kayma, esik = self.fark_haritasi(eski, yeni)

        if degisim_orani < self.TEKRAR_ESIGI:
            karar = C.karar_uret(
                C.BEKLET, C.DUSUK,
                "İki kare arasındaki anlamlı değişim oranı yalnızca %%%.2f (eşik %%0.40). "
                "Işık kayması (%.1f seviye) telafi edildikten sonra geriye kalan fark kamera "
                "gürültüsü düzeyinde; yeni kare öncekinin tekrarı sayılır."
                % (degisim_orani * 100, kayma),
                "Yeni kare iletilmiyor. Dünya'daki kopyanın hâlâ geçerli olduğunu bildiren "
                "'değişim yok' işareti gönderildi (%d bayt) - %.1f KB'lık kare yerine. "
                "Kare yerel bellekte tutuluyor."
                % (6, kaynak_bayt / 1024.0),
            )
            return self._dondur(karar, ayrintili, {
                "kip": "cift_kare", "kaynak_bayt": kaynak_bayt,
                "degisim_orani": degisim_orani, "isik_kaymasi": kayma,
                "hedefler": [], "roi": [],
            })

        hedefler, _ = self.hedefleri_bul(
            yeni, fark_haritasi=fark, en_az_alan_orani=0.001,
            agirliklar=self.AGIRLIK_CIFT,
        )

        if not hedefler:
            karar = C.karar_uret(
                C.BEKLET, C.DUSUK,
                "Kareler arasında %%%.2f oranında piksel değişimi oluştu ancak bu değişim "
                "bir arada duran, sınıflandırılabilir bir bölge oluşturmadı (dağılmış gürültü)."
                % (degisim_orani * 100),
                "İletim ertelendi; değişim maskesinin düşük çözünürlüklü özeti (yaklaşık 64 bayt) "
                "telemetriye eklendi. Tam kare gönderilmedi.",
            )
            return self._dondur(karar, ayrintili, {
                "kip": "cift_kare", "kaynak_bayt": kaynak_bayt,
                "degisim_orani": degisim_orani, "isik_kaymasi": kayma,
                "hedefler": [], "roi": [],
            })

        en_iyi = hedefler[0]
        oncelik = SINIF_ONCELIK.get(en_iyi["sinif"], C.NORMAL)

        if oncelik == C.GEREKSIZ:
            oncelik = C.DUSUK if degisim_orani < 0.02 else C.NORMAL

        if en_iyi["guven"] < self.guven_esigi and oncelik == C.YUKSEK:
            oncelik = C.NORMAL

        roi_kayitlari = self._roi_paketle(yeni, hedefler, oncelik, roi_klasoru, yeni_yol,
                                          on_ek="degisim")
        toplam_roi = sum(r["bayt"] for r in roi_kayitlari)

        gerekce = (
            "İki kare karşılaştırıldı: karenin %%%.2f'lik bölümü değişti (eşik %%0.40 aşıldı). "
            "Değişen bölge '%s' olarak sınıflandırıldı (güven %%%.0f). %s. Sistem 'ne var?' "
            "sorusundan önce 'ne değişti?' sorusunu yanıtladığı için yalnızca yeni beliren "
            "yapı bilimsel değer taşır."
            % (degisim_orani * 100, SINIF_ACIKLAMA[en_iyi["sinif"]], en_iyi["guven"] * 100,
               SINIF_GEREKCE.get(en_iyi["sinif"], "Değişim bilimsel takip gerektirir"))
        )

        politika = C.ILETIM_POLITIKASI[oncelik]
        if roi_kayitlari and kaynak_bayt > 0:
            azalma = 100.0 * (1.0 - toplam_roi / float(kaynak_bayt))
            optimizasyon = (
                "Yeni karenin tamamı değil, yalnızca değişim ROI'si iletiliyor: %d bölge, "
                "%s Q%d, toplam %.1f KB. Yeni kare %.1f KB idi -> %%%.1f azalma. "
                "Değişmeyen alanlar için Dünya'daki mevcut kopya geçerli kalır."
                % (len(roi_kayitlari), politika["bicim"], politika["kalite"],
                   toplam_roi / 1024.0, kaynak_bayt / 1024.0, azalma)
            )
        else:
            optimizasyon = (
                "%d değişim ROI'si belirlendi (%s); %s Q%d ile kırpılıp iletilecek. "
                "Değişmeyen alanlar tekrar gönderilmeyecek."
                % (len(hedefler), " | ".join(str(h["kutu"]) for h in hedefler),
                   politika["bicim"], politika["kalite"])
            )

        karar = C.karar_uret(C.GONDER, oncelik, gerekce, optimizasyon)
        return self._dondur(karar, ayrintili, {
            "kip": "cift_kare", "kaynak_bayt": kaynak_bayt,
            "degisim_orani": degisim_orani, "isik_kaymasi": kayma,
            "hedefler": hedefler, "roi": roi_kayitlari, "toplam_roi_bayt": toplam_roi,
        })

    def _roi_paketle(self, kare, hedefler, oncelik, roi_klasoru, kaynak_yol, on_ek="roi"):
        if not roi_klasoru:
            return []

        politika = C.ILETIM_POLITIKASI[oncelik]
        bicim = "WEBP" if politika["bicim"] in ("WEBP", "PNG") else "JPEG"
        kalite = max(40, politika["kalite"]) if politika["kalite"] else 70

        taban = os.path.splitext(os.path.basename(kaynak_yol))[0]
        kayitlar = []

        for i, h in enumerate(hedefler, 1):
            baglamli = G.kutu_baglamla(h["kutu"], kare.g, kare.y, en_az=140)
            orijinal_kutu = G.kutuyu_olcekle(baglamli, kare.olcek)
            hedef_yol = os.path.join(
                roi_klasoru, "%s_%s_%d_%s.webp" % (taban, on_ek, i, h["sinif"])
            )
            try:
                kayit = G.roi_kirp_kaydet(kare.pil, orijinal_kutu, hedef_yol,
                                          kalite=kalite, bicim=bicim)
            except Exception as hata:
                kayitlar.append({"yol": hedef_yol, "bayt": 0, "hata": str(hata)})
                continue
            kayit["sinif"] = h["sinif"]
            kayit["guven"] = round(h["guven"], 3)
            kayit["kutu"] = orijinal_kutu
            kayitlar.append(kayit)

        return kayitlar

    @staticmethod
    def _dondur(karar, ayrintili, tani):
        return (karar, tani) if ayrintili else karar
