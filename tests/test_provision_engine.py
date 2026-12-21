import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from provision_ai import PROVISION
from provision_ai import cekirdek as C
from provision_ai import matris as M
from provision_ai import ozellik, sentetik
from provision_ai.sensor_motoru import HAM_PAKET_BOYUTU, SensorMotoru, delta_paket_boyutu
from provision_ai.sinir_agi import SinirAgi


class TestMatris(unittest.TestCase):

    def test_softmax_sums_to_one(self):
        p = M.softmax([1.0, 2.0, 3.0, -5.0])
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        self.assertTrue(all(v > 0 for v in p))

    def test_softmax_is_overflow_safe(self):
        p = M.softmax([1000.0, 1001.0])
        self.assertAlmostEqual(sum(p), 1.0, places=9)

    def test_relu_and_derivative(self):
        self.assertEqual(M.relu([-2.0, 0.0, 3.0]), [0.0, 0.0, 3.0])
        self.assertEqual(M.relu_turev([-2.0, 0.0, 3.0]), [0.0, 0.0, 1.0])

    def test_matrix_vector_product(self):
        W = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        self.assertEqual(M.mat_vek_carp(W, [1.0, 1.0]), [3.0, 7.0, 11.0])


class TestSinirAgi(unittest.TestCase):

    def test_gradient_matches_numerical_derivative(self):
        ag = SinirAgi([4, 5, 3], tohum=1)
        ag.siniflar = ["a", "b", "c"]
        x = [0.3, -0.7, 1.2, 0.1]
        hedef = 2

        gW, _gb, _kayip, _p = ag._gradyanlar(x, hedef)

        eps = 1e-5
        katman, satir, sutun = 0, 2, 1
        orijinal = ag.W[katman][satir][sutun]

        ag.W[katman][satir][sutun] = orijinal + eps
        p_arti, _ = ag.ileri(x)
        kayip_arti = M.capraz_entropi(p_arti, hedef)

        ag.W[katman][satir][sutun] = orijinal - eps
        p_eksi, _ = ag.ileri(x)
        kayip_eksi = M.capraz_entropi(p_eksi, hedef)

        ag.W[katman][satir][sutun] = orijinal

        sayisal = (kayip_arti - kayip_eksi) / (2 * eps)
        analitik = gW[katman][satir][sutun]
        self.assertAlmostEqual(sayisal, analitik, places=6)

    def test_learns_a_separable_problem(self):
        rnd = random.Random(0)
        X, y = [], []
        for _ in range(200):
            if rnd.random() < 0.5:
                X.append([rnd.gauss(2.0, 0.4), rnd.gauss(2.0, 0.4)])
                y.append(0)
            else:
                X.append([rnd.gauss(-2.0, 0.4), rnd.gauss(-2.0, 0.4)])
                y.append(1)

        ag = SinirAgi([2, 6, 2], tohum=3)
        ag.egit(X, y, ["pozitif", "negatif"], devir=25, yigin=16, lr=0.05)
        self.assertGreater(ag.dogruluk(X, y), 0.95)

    def test_temperature_scaling_softens_confidence(self):
        ag = SinirAgi([3, 4, 2], tohum=5)
        ag.siniflar = ["x", "y"]
        ag.ort = [0.0, 0.0, 0.0]
        ag.std = [1.0, 1.0, 1.0]

        X = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
        y = [0, 1, 0, 1]

        onceki_dogruluk = ag.dogruluk(X, y)
        _T, rapor = ag.sicaklik_ayarla(X, y)

        self.assertEqual(ag.dogruluk(X, y), onceki_dogruluk)
        self.assertIn("ortalama_guven_kalibrasyonlu", rapor)
        self.assertGreater(ag.sicaklik, 0.0)


class TestOzellik(unittest.TestCase):

    def test_feature_vector_shape_and_range(self):
        vektor = sentetik.ornek_uret("genel_jeoloji", random.Random(1))
        self.assertEqual(len(vektor), ozellik.OZELLIK_SAYISI)
        for ad, deger in zip(ozellik.OZELLIK_ADLARI, vektor):
            self.assertTrue(-1.0 <= deger <= 1.0, f"{ad} aralık dışı: {deger}")
            self.assertFalse(math.isnan(deger), f"{ad} NaN")

    def test_layered_rock_scores_high_on_banding(self):
        i_bant = ozellik.OZELLIK_ADLARI.index("yatay_bantlilik")
        rnd = random.Random(7)

        katmanli = [sentetik.ornek_uret("katmanli_kayac", rnd)[i_bant] for _ in range(12)]
        bos = [sentetik.ornek_uret("bos_zemin", rnd)[i_bant] for _ in range(12)]

        self.assertGreater(sum(katmanli) / len(katmanli), sum(bos) / len(bos))

    def test_sky_scores_high_on_vertical_gradient(self):
        i_egim = ozellik.OZELLIK_ADLARI.index("dikey_parlaklik_egimi")
        rnd = random.Random(11)

        gok = [abs(sentetik.ornek_uret("gokyuzu", rnd)[i_egim]) for _ in range(12)]
        kaya = [abs(sentetik.ornek_uret("genel_jeoloji", rnd)[i_egim]) for _ in range(12)]

        self.assertGreater(sum(gok) / len(gok), sum(kaya) / len(kaya))


class TestSensorMotoru(unittest.TestCase):

    def test_delta_encoding_is_smaller_for_small_changes(self):
        kucuk = delta_paket_boyutu(0.4, 0.1)
        buyuk = delta_paket_boyutu(85.0, 0.1)
        self.assertLess(kucuk, buyuk)
        self.assertLess(kucuk, HAM_PAKET_BOYUTU)

    def test_statistical_anomaly_on_stable_sensor(self):
        motor = SensorMotoru()
        for deger in [0.30, 0.31, 0.29, 0.30, 0.32, 0.28, 0.31, 0.30, 0.29, 0.31]:
            motor.degerlendir("basinc", deger)

        karar, tani = motor.degerlendir("basinc", 0.85, ayrintili=True)
        self.assertEqual(tani["tetikleyen_kural"], "istatistiksel_anomali")
        self.assertEqual(karar["provison_karari"], C.GONDER)

    def test_noisy_sensor_does_not_false_alarm(self):
        motor = SensorMotoru()
        for deger in [0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.85]:
            motor.degerlendir("basinc", deger)

        _karar, tani = motor.degerlendir("basinc", 0.85, ayrintili=True)
        self.assertNotEqual(tani["tetikleyen_kural"], "istatistiksel_anomali")

    def test_decision_schema_is_always_valid(self):
        p = PROVISION(fuzyon_acik=False)
        kararlar = [
            p.sensor("ic_sicaklik", 14),
            p.sensor("dis_sicaklik", -63),
            p.sensor("dis_sicaklik", -61),
            p.sensor("metan", 0.9),
            p.sensor("metan", 6.2),
            p.sensor("organik", 0.02),
        ]
        for karar in kararlar:
            self.assertEqual(
                set(karar.keys()),
                {"provison_karari", "oncelik_sirasi", "bilimsel_gerekce", "optimizasyon_adimi"},
            )
            self.assertIn(karar["provison_karari"], C.GECERLI_KARARLAR)
            self.assertIn(karar["oncelik_sirasi"], C.GECERLI_ONCELIKLER)
            self.assertGreater(len(karar["bilimsel_gerekce"]), 20)
            self.assertGreater(len(karar["optimizasyon_adimi"]), 20)

    def test_transmission_queue_is_priority_ordered(self):
        p = PROVISION(fuzyon_acik=False)
        p.sensor("dis_sicaklik", -63)
        p.sensor("metan", 0.9)
        p.sensor("metan", 6.2)
        p.sensor("organik", 0.02)

        sira = [x["oncelik"] for x in p.iletim_sirasi()]
        self.assertEqual(sira[0], C.KRITIK)
        self.assertEqual(sira, sorted(sira, key=lambda o: C.ONCELIK_SIRASI[o]))


class TestFuzyon(unittest.TestCase):

    def setUp(self):
        self.p = PROVISION()
        if not self.p.model_var:
            self.skipTest("model.json bulunamadı - önce 'python egit.py' çalıştırın.")

    def test_organic_signal_escalates_visual_finding(self):
        import tempfile
        klasor = tempfile.mkdtemp(prefix="provision_fuzyon_")
        yol = os.path.join(klasor, "katmanli.png")
        sentetik.sahne_uret("katmanli", tohum=42).save(yol)

        yalniz = PROVISION(fuzyon_acik=False)
        self.assertEqual(yalniz.gorsel(yol)["oncelik_sirasi"], C.YUKSEK)

        birlikte = PROVISION(fuzyon_acik=True)
        birlikte.sensor("organik", 0.02)
        karar = birlikte.gorsel(yol)
        self.assertEqual(karar["oncelik_sirasi"], C.KRITIK)
        self.assertIn("FÜZYON", karar["bilimsel_gerekce"])


class TestYapisalDegisim(unittest.TestCase):

    UFUK = 140
    KUTU = (240, 100, 279, 127)

    def _sahne(self, yukselti):
        from PIL import Image
        from provision_ai import goruntu as G

        gen, yuk = 480, 384
        rastgele = random.Random(7)
        im = Image.new("RGB", (gen, yuk))
        pikseller = im.load()
        for y in range(yuk):
            for x in range(gen):
                if y < self.UFUK:
                    pikseller[x, y] = (232, 190, 160)
                else:
                    t = rastgele.randint(-28, 28)
                    pikseller[x, y] = (150 + t, 92 + t, 66 + t)

        if yukselti:
            x0, y0, x1, y1 = self.KUTU
            tepe = random.Random(99)
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    t = tepe.randint(-30, 30)
                    pikseller[x, y] = (96 + t, 60 + t, 44 + t)

        return G.pil_den(im, azami_genislik=gen)

    def _bolgeler(self):
        from provision_ai.gorsel_motor import GorselMotor
        return GorselMotor().yapisal_degisimler(self._sahne(False), self._sahne(True))

    def test_isolated_but_strong_change_is_reported(self):
        bolgeler = self._bolgeler()
        self.assertTrue(bolgeler, "yükselti hiç raporlanmadı")

        x0, y0, x1, y1 = self.KUTU
        orta_x = (x0 + x1) // 2
        self.assertTrue(
            any(b["kutu"][0] <= orta_x <= b["kutu"][2] for b in bolgeler),
            "raporlanan kutuların hiçbiri yükseltiyi kapsamıyor",
        )

    def test_reported_box_does_not_start_in_the_sky(self):
        x0, y0, x1, y1 = self.KUTU
        orta_x = (x0 + x1) // 2
        kapsayan = [b for b in self._bolgeler() if b["kutu"][0] <= orta_x <= b["kutu"][2]]
        self.assertTrue(kapsayan)

        for b in kapsayan:
            self.assertGreaterEqual(
                b["kutu"][1], y0 - 8,
                "kutu yükseltinin tepesinden belirgin şekilde yukarıda başlıyor "
                "- gökyüzü kırpılmamış",
            )


class TestSeritGruplari(unittest.TestCase):

    def _bilesen(self, x0, y0, x1, y1):
        return {"kutu": (x0, y0, x1, y1),
                "alan": (x1 - x0 + 1) * (y1 - y0 + 1),
                "yogunluk": 1.0}

    def test_parallel_bands_merge_into_one_target(self):
        from provision_ai.gorsel_motor import GorselMotor
        bantlar = [self._bilesen(249, 179, 411, 194),
                   self._bilesen(250, 244, 411, 258)]
        gruplar = GorselMotor()._serit_gruplari(bantlar)
        self.assertEqual(len(gruplar), 1, "bantlar birleşmedi")
        x0, y0, x1, y1 = gruplar[0]["kutu"]
        self.assertEqual((x0, y0, x1, y1), (249, 179, 411, 258))
        self.assertLess((x1 - x0 + 1) / float(y1 - y0 + 1), 8.0)

    def test_horizon_line_is_not_swallowed(self):
        from provision_ai.gorsel_motor import GorselMotor
        bilesenler = [self._bilesen(0, 94, 479, 109),
                      self._bilesen(249, 179, 411, 194),
                      self._bilesen(250, 244, 411, 258)]
        gruplar = GorselMotor()._serit_gruplari(bilesenler)
        self.assertEqual(len(gruplar), 2, "ufuk çizgisi bantlarla birleşti")
        genislikler = sorted(g["kutu"][2] - g["kutu"][0] + 1 for g in gruplar)
        self.assertEqual(genislikler, [163, 480])

    def test_distant_strips_stay_separate(self):
        from provision_ai.gorsel_motor import GorselMotor
        uzak = [self._bilesen(249, 20, 411, 35),
                self._bilesen(249, 300, 411, 315)]
        self.assertEqual(len(GorselMotor()._serit_gruplari(uzak)), 2)

    def test_banded_block_is_found_between_two_frames(self):
        from PIL import Image
        from provision_ai import goruntu as G
        from provision_ai.gorsel_motor import GorselMotor

        gen, yuk = 480, 360
        bos = Image.new("RGB", (gen, yuk), (150, 92, 66))
        katmanli = bos.copy()
        px = katmanli.load()
        BLOK = (250, 130, 410, 270)
        x0, y0, x1, y1 = BLOK
        for i, y in enumerate(range(y0, y1 + 1)):
            ton = (196, 140, 112) if (i // 20) % 2 == 0 else (110, 62, 44)
            for x in range(x0, x1 + 1):
                px[x, y] = ton

        eski = G.pil_den(bos, azami_genislik=gen)
        yeni = G.pil_den(katmanli, azami_genislik=gen)
        motor = GorselMotor()
        fark, _oran, _isik, _esik = motor.fark_haritasi(eski, yeni)
        adaylar, _e, _m = motor._adaylar(yeni, maske_kaynagi=fark, en_az_alan_orani=0.001)

        self.assertTrue(adaylar, "katmanlı blok için hiç aday bölge çıkmadı")
        orta_x = (x0 + x1) // 2
        orta_y = (y0 + y1) // 2
        self.assertTrue(
            any(b["kutu"][0] <= orta_x <= b["kutu"][2] and b["kutu"][1] <= orta_y <= b["kutu"][3]
                for b in adaylar),
            "aday bölgelerin hiçbiri katmanlı bloğu kapsamıyor",
        )


if __name__ == "__main__":
    unittest.main()
