import unittest

from PIL import Image, ImageDraw

from app import config
from app.local_vision import (
    HAS_PROVISION, LocalAnomalyDetector, UNIDENTIFIED_LABEL, _goruntu,
)

try:
    from provision_ai import cokuntu
except ImportError:  # pragma: no cover
    cokuntu = None


def _zemin(gen=420, yuk=300, ton=(150, 92, 66)):
    img = Image.new("RGB", (gen, yuk), ton)
    dr = ImageDraw.Draw(img)
    for i in range(0, gen, 7):
        for j in range(0, yuk, 9):
            k = ((i * 13 + j * 7) % 17) - 8
            dr.point((i, j), fill=(ton[0] + k, ton[1] + k, ton[2] + k))
    return img


class TestCokuntuKanali(unittest.TestCase):
    def setUp(self):
        if not HAS_PROVISION or cokuntu is None:
            self.skipTest("provision_ai paketi bulunamadı.")
        self.detector = LocalAnomalyDetector()

    def test_koyu_cokuntu_bulunur(self):
        img = _zemin()
        dr = ImageDraw.Draw(img)
        dr.ellipse([150, 110, 280, 210], fill=(70, 42, 30))
        kare = _goruntu.pil_den(img)
        bolgeler = cokuntu.cokuntuler(kare)
        self.assertTrue(bolgeler, "Belirgin çöküntü hiç bulunamadı")
        x0, y0, x1, y1 = bolgeler[0]["kutu"]
        mx = (x0 + x1) / 2.0 / kare.g
        my = (y0 + y1) / 2.0 / kare.y
        self.assertAlmostEqual(mx, 0.51, delta=0.18)
        self.assertAlmostEqual(my, 0.53, delta=0.18)

    def test_duz_zeminde_cokuntu_yok(self):
        kare = _goruntu.pil_den(_zemin())
        self.assertEqual(cokuntu.cokuntuler(kare), [])

    def test_parlak_nesne_halesi_cokuntu_sayilmaz(self):
        img = _zemin()
        ImageDraw.Draw(img).rectangle([170, 110, 260, 200], fill=(255, 255, 255))
        kare = _goruntu.pil_den(img)
        for b in cokuntu.cokuntuler(kare):
            x0, y0, x1, y1 = b["kutu"]
            mx = (x0 + x1) / 2.0 / kare.g
            my = (y0 + y1) / 2.0 / kare.y
            self.assertFalse(
                abs(mx - 0.51) < 0.15 and abs(my - 0.52) < 0.15,
                "Parlak nesnenin halesi çöküntü sanıldı",
            )

    def test_birlestirme_zincirlenmez(self):
        parcalar = [
            {"kutu": (10, 10, 30, 30), "alan": 400},
            {"kutu": (200, 10, 220, 30), "alan": 400},
        ]
        sonuc = cokuntu.birlestir(parcalar, esik_px=250, azami_kutu_alani=10 ** 9)
        self.assertEqual(len(sonuc), 2, "Dolgu oranı çöktüğü hâlde birleştirildi")

    def test_yakin_parcalar_birlesir(self):
        parcalar = [
            {"kutu": (10, 10, 40, 40), "alan": 700},
            {"kutu": (44, 10, 74, 40), "alan": 700},
        ]
        sonuc = cokuntu.birlestir(parcalar, esik_px=10, azami_kutu_alani=10 ** 9)
        self.assertEqual(len(sonuc), 1)
        self.assertEqual(sonuc[0]["kutu"], (10, 10, 74, 40))


class TestCerceveBuyutme(unittest.TestCase):

    def setUp(self):
        if cokuntu is None:
            self.skipTest("provision_ai paketi bulunamadı.")

    def _b(self, kutu, alan, kanit=0.5):
        return {"kutu": kutu, "alan": alan, "kanit": kanit,
                "derinlik": 20.0, "dolgu": 0.3}

    def test_komsu_parcalar_cerceveye_katilir(self):
        bolgeler = [
            self._b((200, 100, 260, 180), 1400),
            self._b((130, 120, 195, 165), 900),
        ]
        kutu, katilan = cokuntu.cerceveyi_buyut(bolgeler, 480, 261)
        self.assertEqual(katilan, 1)
        self.assertEqual(kutu, (130, 100, 260, 180))

    def test_bant_cerceveye_katilmaz(self):
        bolgeler = [
            self._b((200, 100, 260, 180), 1400),
            self._b((5, 90, 470, 140), 9000),
        ]
        kutu, katilan = cokuntu.cerceveyi_buyut(bolgeler, 480, 261)
        self.assertEqual(katilan, 0)
        self.assertEqual(kutu, (200, 100, 260, 180))

    def test_uzak_parca_cerceveye_katilmaz(self):
        bolgeler = [
            self._b((200, 100, 260, 180), 1400),
            self._b((20, 100, 80, 180), 1400),
        ]
        kutu, katilan = cokuntu.cerceveyi_buyut(bolgeler, 480, 261)
        self.assertEqual(katilan, 0)

    def test_dolgu_cokerse_katilmaz(self):
        bolgeler = [
            self._b((200, 100, 260, 180), 1400),
            self._b((262, 100, 420, 180), 40),
        ]
        kutu, katilan = cokuntu.cerceveyi_buyut(bolgeler, 480, 261)
        self.assertEqual(katilan, 0)

    def test_bos_liste_guvenli(self):
        self.assertEqual(cokuntu.cerceveyi_buyut([], 480, 261), (None, 0))


class TestTanimsizAnomaliYedegi(unittest.TestCase):

    def setUp(self):
        if not HAS_PROVISION:
            self.skipTest("provision_ai paketi bulunamadı.")
        self.detector = LocalAnomalyDetector()

    def test_guvenli_tespit_varken_yedek_devreye_girmez(self):
        img = _zemin()
        ImageDraw.Draw(img).ellipse([150, 110, 280, 210], fill=(70, 42, 30))
        dets = self.detector.detect_single_anomalies(img)
        if any(d.confidence >= config.MIN_DETECTION_CONFIDENCE
               and d.label != UNIDENTIFIED_LABEL for d in dets):
            self.assertNotEqual(dets[0].label, UNIDENTIFIED_LABEL)

    def test_yedek_tespit_gecerli_kutu_uretir(self):
        img = _zemin()
        ImageDraw.Draw(img).ellipse([150, 110, 280, 210], fill=(70, 42, 30))
        kare = _goruntu.pil_den(img)
        det = self.detector._trace_detection(kare)
        if det is None:
            self.skipTest("Bu sentetik karede çöküntü bulunamadı.")
        self.assertEqual(det.label, UNIDENTIFIED_LABEL)
        self.assertGreaterEqual(det.confidence, config.MIN_DETECTION_CONFIDENCE)
        self.assertLessEqual(det.confidence, 100)
        self.assertLess(det.xmin, det.xmax)
        self.assertLess(det.ymin, det.ymax)
        self.assertGreater(len(det.justification), 40)


if __name__ == "__main__":
    unittest.main()
