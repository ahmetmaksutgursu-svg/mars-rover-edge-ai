import json
import math
import random

from . import matris as M


class SinirAgi:
    def __init__(self, katmanlar, tohum=42):
        self.katmanlar = list(katmanlar)
        self.rnd = random.Random(tohum)
        self.W = []
        self.b = []
        for i in range(len(katmanlar) - 1):
            self.W.append(M.he_baslat(katmanlar[i], katmanlar[i + 1], self.rnd))
            self.b.append(M.sifir(katmanlar[i + 1]))

        self.ort = [0.0] * katmanlar[0]
        self.std = [1.0] * katmanlar[0]

        self.siniflar = []
        self.bilgi = {}

        self.sicaklik = 1.0

        self.dagilim_esigi = None

        self._m_W = [M.sifir_matris(len(w), len(w[0])) for w in self.W]
        self._v_W = [M.sifir_matris(len(w), len(w[0])) for w in self.W]
        self._m_b = [M.sifir(len(bb)) for bb in self.b]
        self._v_b = [M.sifir(len(bb)) for bb in self.b]
        self._adim = 0

    def ileri(self, x_ham, normalize_et=True):
        x = M.normalize(x_ham, self.ort, self.std) if normalize_et else list(x_ham)

        aktivasyonlar = [x]
        ham_toplamlar = []
        son = len(self.W) - 1

        a = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = M.vek_topla(M.mat_vek_carp(W, a), b)
            ham_toplamlar.append(z)
            a = M.softmax(z) if i == son else M.relu(z)
            aktivasyonlar.append(a)

        return a, (aktivasyonlar, ham_toplamlar)

    def logitler(self, x_ham):
        _, (_, ham) = self.ileri(x_ham)
        return ham[-1]

    def dagilim_uzakligi(self, x_ham):
        toplam = 0.0
        for xi, o, s in zip(x_ham, self.ort, self.std):
            z = (xi - o) / (s if s else 1.0)
            toplam += z * z
        return toplam / max(1, len(x_ham))

    def tahmin(self, x_ham):
        z = self.logitler(x_ham)
        T = self.sicaklik if self.sicaklik and self.sicaklik > 0 else 1.0
        p = M.softmax([v / T for v in z])

        if self.dagilim_esigi:
            uzaklik = self.dagilim_uzakligi(x_ham)
            if uzaklik > self.dagilim_esigi:
                agirlik = self.dagilim_esigi / uzaklik
                duzgun = 1.0 / len(p)
                p = [duzgun + (pi - duzgun) * agirlik for pi in p]

        en_iyi = max(range(len(p)), key=lambda i: p[i])
        ad = self.siniflar[en_iyi] if self.siniflar else str(en_iyi)
        dagilim = {}
        for i, deger in enumerate(p):
            anahtar = self.siniflar[i] if self.siniflar else str(i)
            dagilim[anahtar] = deger
        return ad, p[en_iyi], dagilim

    def _gradyanlar(self, x_ham, hedef):
        p, (akt, ham) = self.ileri(x_ham)
        kayip = M.capraz_entropi(p, hedef)

        delta = list(p)
        delta[hedef] -= 1.0

        gW = [None] * len(self.W)
        gb = [None] * len(self.b)

        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = M.dis_carpim(delta, akt[i])
            gb[i] = list(delta)
            if i > 0:
                onceki = M.devrik_carp(self.W[i], delta)
                delta = [d * t for d, t in zip(onceki, M.relu_turev(ham[i - 1]))]

        return gW, gb, kayip, p

    def _adam_guncelle(self, gW, gb, lr, l2, b1=0.9, b2=0.999, eps=1e-8):
        self._adim += 1
        t = self._adim
        d1 = 1.0 - b1 ** t
        d2 = 1.0 - b2 ** t

        for i in range(len(self.W)):
            W, g = self.W[i], gW[i]
            mW, vW = self._m_W[i], self._v_W[i]
            for r in range(len(W)):
                Wr, gr, mr, vr = W[r], g[r], mW[r], vW[r]
                for c in range(len(Wr)):
                    grad = gr[c] + l2 * Wr[c]
                    mr[c] = b1 * mr[c] + (1 - b1) * grad
                    vr[c] = b2 * vr[c] + (1 - b2) * grad * grad
                    Wr[c] -= lr * (mr[c] / d1) / (math.sqrt(vr[c] / d2) + eps)

            b, gbi = self.b[i], gb[i]
            mb, vb = self._m_b[i], self._v_b[i]
            for c in range(len(b)):
                grad = gbi[c]
                mb[c] = b1 * mb[c] + (1 - b1) * grad
                vb[c] = b2 * vb[c] + (1 - b2) * grad * grad
                b[c] -= lr * (mb[c] / d1) / (math.sqrt(vb[c] / d2) + eps)

    def egit(self, X, y, siniflar, devir=60, yigin=16, lr=0.01, l2=1e-4,
             dogrulama=None, gunluk=None):
        self.siniflar = list(siniflar)
        self.ort, self.std = M.ortalama_std(X)

        n = len(X)
        indeksler = list(range(n))
        gecmis = []

        for devir_no in range(1, devir + 1):
            self.rnd.shuffle(indeksler)
            toplam_kayip = 0.0
            dogru = 0

            for bas in range(0, n, yigin):
                parca = indeksler[bas:bas + yigin]
                if not parca:
                    continue

                toplu_gW = [M.sifir_matris(len(w), len(w[0])) for w in self.W]
                toplu_gb = [M.sifir(len(bb)) for bb in self.b]

                for idx in parca:
                    gW, gb, kayip, p = self._gradyanlar(X[idx], y[idx])
                    toplam_kayip += kayip
                    if max(range(len(p)), key=lambda i: p[i]) == y[idx]:
                        dogru += 1
                    for i in range(len(self.W)):
                        hedef_W, kaynak_W = toplu_gW[i], gW[i]
                        for r in range(len(hedef_W)):
                            hr, kr = hedef_W[r], kaynak_W[r]
                            for c in range(len(hr)):
                                hr[c] += kr[c]
                        hedef_b, kaynak_b = toplu_gb[i], gb[i]
                        for c in range(len(hedef_b)):
                            hedef_b[c] += kaynak_b[c]

                k = 1.0 / len(parca)
                for i in range(len(self.W)):
                    for r in toplu_gW[i]:
                        for c in range(len(r)):
                            r[c] *= k
                    bb = toplu_gb[i]
                    for c in range(len(bb)):
                        bb[c] *= k

                self._adam_guncelle(toplu_gW, toplu_gb, lr, l2)

            kayit = {
                "devir": devir_no,
                "kayip": toplam_kayip / n,
                "egitim_dogrulugu": dogru / n,
            }
            if dogrulama:
                kayit["dogrulama_dogrulugu"] = self.dogruluk(*dogrulama)
            gecmis.append(kayit)
            if gunluk:
                gunluk(kayit)

        return gecmis

    def dogruluk(self, X, y):
        if not X:
            return 0.0
        dogru = 0
        for xi, yi in zip(X, y):
            p, _ = self.ileri(xi)
            if max(range(len(p)), key=lambda i: p[i]) == yi:
                dogru += 1
        return dogru / len(X)

    def sicaklik_ayarla(self, X, y, alt=0.5, ust=6.0, adim=0.05):
        if not X:
            return 1.0, {}

        logit_listesi = [self.logitler(xi) for xi in X]

        en_iyi_T = 1.0
        en_iyi_nll = None
        T = alt
        while T <= ust + 1e-9:
            nll = 0.0
            for z, hedef in zip(logit_listesi, y):
                p = M.softmax([v / T for v in z])
                nll += M.capraz_entropi(p, hedef)
            nll /= len(X)
            if en_iyi_nll is None or nll < en_iyi_nll:
                en_iyi_nll = nll
                en_iyi_T = T
            T += adim

        self.sicaklik = en_iyi_T

        def ortalama_guven(sicaklik):
            toplam = 0.0
            dogru = 0
            for z, hedef in zip(logit_listesi, y):
                p = M.softmax([v / sicaklik for v in z])
                k = max(range(len(p)), key=lambda i: p[i])
                toplam += p[k]
                if k == hedef:
                    dogru += 1
            return toplam / len(X), dogru / len(X)

        onceki_guven, dogruluk = ortalama_guven(1.0)
        sonraki_guven, _ = ortalama_guven(en_iyi_T)

        rapor = {
            "sicaklik": round(en_iyi_T, 3),
            "nll": round(en_iyi_nll, 4),
            "dogruluk": round(dogruluk, 4),
            "ortalama_guven_kalibrasyonsuz": round(onceki_guven, 4),
            "ortalama_guven_kalibrasyonlu": round(sonraki_guven, 4),
        }
        return en_iyi_T, rapor

    def dagilim_kalibrasyonu(self, X, yuzde=95):
        if not X:
            return None
        uzakliklar = sorted(self.dagilim_uzakligi(xi) for xi in X)
        indeks = min(len(uzakliklar) - 1, int(len(uzakliklar) * yuzde / 100.0))
        self.dagilim_esigi = uzakliklar[indeks]
        return {
            "dagilim_esigi": round(self.dagilim_esigi, 4),
            "yuzde_dilim": yuzde,
            "ortalama_uzaklik": round(sum(uzakliklar) / len(uzakliklar), 4),
            "azami_uzaklik": round(uzakliklar[-1], 4),
        }

    def karisiklik_matrisi(self, X, y):
        s = len(self.siniflar)
        k = [[0] * s for _ in range(s)]
        for xi, yi in zip(X, y):
            p, _ = self.ileri(xi)
            t = max(range(len(p)), key=lambda i: p[i])
            k[yi][t] += 1
        return k

    def kaydet(self, yol, ek_bilgi=None):
        veri = {
            "surum": 1,
            "katmanlar": self.katmanlar,
            "siniflar": self.siniflar,
            "ort": self.ort,
            "std": self.std,
            "sicaklik": self.sicaklik,
            "dagilim_esigi": self.dagilim_esigi,
            "W": self.W,
            "b": self.b,
        }
        if ek_bilgi:
            veri["bilgi"] = ek_bilgi
        with open(yol, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False)

    @classmethod
    def yukle(cls, yol):
        with open(yol, "r", encoding="utf-8") as f:
            veri = json.load(f)
        ag = cls(veri["katmanlar"])
        ag.W = veri["W"]
        ag.b = veri["b"]
        ag.ort = veri["ort"]
        ag.std = veri["std"]
        ag.sicaklik = veri.get("sicaklik", 1.0)
        ag.dagilim_esigi = veri.get("dagilim_esigi")
        ag.siniflar = veri["siniflar"]
        ag.bilgi = veri.get("bilgi", {})
        return ag
