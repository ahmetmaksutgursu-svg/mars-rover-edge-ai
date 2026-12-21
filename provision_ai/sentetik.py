import math
import random

from . import goruntu as G

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


SINIFLAR = [
    "bos_zemin",
    "gokyuzu",
    "genel_jeoloji",
    "katmanli_kayac",
    "olagandisi_morfoloji",
    "hidratli_mineral",
]

BOYUT = 64

REGOLIT = (1.00, 0.62, 0.44)
GOKYUZU_RENK = (1.00, 0.86, 0.68)
MINERAL_RENK = (1.00, 0.97, 0.92)


class _Tuval:

    def __init__(self, boyut=BOYUT, yukseklik=None):
        self.gen = boyut
        self.yuk = yukseklik if yukseklik else boyut
        self.n = boyut
        toplam = self.gen * self.yuk
        self.r = [0.0] * toplam
        self.g = [0.0] * toplam
        self.b = [0.0] * toplam

    def doldur(self, parlaklik, renk):
        kr, kg, kb = renk
        for i in range(len(self.r)):
            self.r[i] = parlaklik * kr
            self.g[i] = parlaklik * kg
            self.b[i] = parlaklik * kb

    def ekle(self, i, miktar, renk=None):
        if renk is None:
            self.r[i] += miktar
            self.g[i] += miktar
            self.b[i] += miktar
        else:
            self.r[i] += miktar * renk[0]
            self.g[i] += miktar * renk[1]
            self.b[i] += miktar * renk[2]

    def karistir(self, i, hedef_renk, parlaklik, oran):
        kr, kg, kb = hedef_renk
        self.r[i] = self.r[i] * (1 - oran) + parlaklik * kr * oran
        self.g[i] = self.g[i] * (1 - oran) + parlaklik * kg * oran
        self.b[i] = self.b[i] * (1 - oran) + parlaklik * kb * oran

    def pil(self):
        n = self.gen * self.yuk
        ham = bytearray(n * 3)
        for i in range(n):
            v = self.r[i]
            ham[i * 3] = 0 if v < 0 else (255 if v > 255 else int(v))
            v = self.g[i]
            ham[i * 3 + 1] = 0 if v < 0 else (255 if v > 255 else int(v))
            v = self.b[i]
            ham[i * 3 + 2] = 0 if v < 0 else (255 if v > 255 else int(v))
        return Image.frombytes("RGB", (self.gen, self.yuk), bytes(ham))


def _gurultu(t, rnd, sigma):
    if sigma <= 0:
        return
    gauss = rnd.gauss
    for i in range(len(t.r)):
        d = gauss(0.0, sigma)
        t.r[i] += d
        t.g[i] += d * 0.85
        t.b[i] += d * 0.75


def _elips(t, rnd, cx, cy, rx, ry, fark, renk=None, yumusaklik=1.0):
    gen, yuk = t.gen, t.yuk
    x0 = max(0, int(cx - rx - 1)); x1 = min(gen - 1, int(cx + rx + 1))
    y0 = max(0, int(cy - ry - 1)); y1 = min(yuk - 1, int(cy + ry + 1))
    for y in range(y0, y1 + 1):
        dy = (y - cy) / max(ry, 0.5)
        for x in range(x0, x1 + 1):
            dx = (x - cx) / max(rx, 0.5)
            d = dx * dx + dy * dy
            if d <= 1.0:
                agirlik = 1.0 if yumusaklik <= 0 else min(1.0, (1.0 - d) / yumusaklik + 0.35)
                t.ekle(y * gen + x, fark * agirlik, renk)


def _duzensiz_kutle(t, rnd, cx, cy, yaricap, fark):
    gen, yuk = t.gen, t.yuk
    dilim = 24
    yaricaplar = []
    faz = rnd.uniform(0, 6.283)
    genlik = rnd.uniform(0.25, 0.55)
    for k in range(dilim):
        aci = 6.283185 * k / dilim
        bozulma = (math.sin(aci * 3 + faz) * 0.5 + math.sin(aci * 5 - faz) * 0.3
                   + rnd.uniform(-0.35, 0.35))
        yaricaplar.append(max(2.0, yaricap * (1.0 + genlik * bozulma)))

    x0 = max(0, int(cx - yaricap * 1.8)); x1 = min(gen - 1, int(cx + yaricap * 1.8))
    y0 = max(0, int(cy - yaricap * 1.8)); y1 = min(yuk - 1, int(cy + yaricap * 1.8))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            dx = x - cx
            dy = y - cy
            uzaklik = math.sqrt(dx * dx + dy * dy)
            aci = math.atan2(dy, dx) % 6.283185
            k = aci * dilim / 6.283185
            k0 = int(k) % dilim
            k1 = (k0 + 1) % dilim
            oran = k - int(k)
            sinir = yaricaplar[k0] * (1 - oran) + yaricaplar[k1] * oran
            if uzaklik <= sinir:
                kenar = 1.0 if uzaklik < sinir - 1.5 else 0.6
                t.ekle(y * gen + x, fark * kenar)


def _damar(t, rnd, parlaklik, merkez=None, uzunluk=None):
    gen, yuk = t.gen, t.yuk
    if merkez:
        x, y = merkez
    else:
        x = rnd.uniform(0, gen)
        y = rnd.uniform(0, yuk)
    aci = rnd.uniform(0, 6.283)
    kalinlik = rnd.uniform(0.7, 2.2)
    adim = 0
    azami_adim = uzunluk if uzunluk else max(gen, yuk) * 2
    yogunluk = rnd.uniform(0.55, 0.95)
    while 0 <= x < gen and 0 <= y < yuk and adim < azami_adim:
        aci += rnd.uniform(-0.22, 0.22)
        x += math.cos(aci)
        y += math.sin(aci)
        adim += 1
        cx, cy = int(x), int(y)
        k = int(kalinlik) + 1
        for dy in range(-k, k + 1):
            yy = cy + dy
            if yy < 0 or yy >= yuk:
                continue
            for dx in range(-k, k + 1):
                xx = cx + dx
                if xx < 0 or xx >= gen:
                    continue
                d = math.sqrt(dx * dx + dy * dy)
                if d <= kalinlik:
                    oran = yogunluk * (1.0 - d / (kalinlik + 0.5))
                    t.karistir(yy * gen + xx, MINERAL_RENK, parlaklik, max(0.0, oran))


def uret_bos_zemin(rnd):
    t = _Tuval()
    taban = rnd.uniform(95, 165)
    t.doldur(taban, REGOLIT)
    n = t.n
    egim = rnd.uniform(-12, 12)
    for y in range(n):
        d = egim * (y / float(n) - 0.5)
        for x in range(n):
            t.ekle(y * n + x, d)
    _gurultu(t, rnd, rnd.uniform(2.0, 7.0))
    for _ in range(rnd.randint(0, 9)):
        _elips(t, rnd, rnd.uniform(0, n), rnd.uniform(0, n),
               rnd.uniform(0.8, 2.2), rnd.uniform(0.8, 2.2),
               rnd.uniform(-16, -5))
    return t


def uret_gokyuzu(rnd):
    t = _Tuval()
    n = t.n
    ust = rnd.uniform(120, 205)
    fark = rnd.uniform(30, 85) * (1 if rnd.random() < 0.75 else -1)
    kr, kg, kb = GOKYUZU_RENK
    for y in range(n):
        v = ust + fark * (y / float(n - 1))
        for x in range(n):
            i = y * n + x
            t.r[i] = v * kr
            t.g[i] = v * kg
            t.b[i] = v * kb
    _gurultu(t, rnd, rnd.uniform(0.6, 2.2))
    return t


def uret_genel_jeoloji(rnd):
    t = _Tuval()
    n = t.n
    t.doldur(rnd.uniform(100, 160), REGOLIT)
    _gurultu(t, rnd, rnd.uniform(6.0, 12.0))
    for _ in range(rnd.randint(5, 14)):
        _elips(t, rnd,
               rnd.uniform(0, n), rnd.uniform(0, n),
               rnd.uniform(2.0, 7.0), rnd.uniform(2.0, 6.0),
               rnd.uniform(-38, 38))
    for _ in range(rnd.randint(0, 3)):
        _elips(t, rnd, rnd.uniform(0, n), rnd.uniform(0, n),
               rnd.uniform(3.0, 8.0), rnd.uniform(1.5, 4.0),
               rnd.uniform(-25, -12))

    if rnd.random() < 0.30:
        kat = rnd.randint(2, 4)
        ofset = [rnd.uniform(-11, 11) for _ in range(kat)]
        for y in range(n):
            k = min(kat - 1, int(y * kat / n))
            for x in range(n):
                t.ekle(y * n + x, ofset[k])
    return t


def uret_katmanli_kayac(rnd):
    t = _Tuval()
    n = t.n
    taban = rnd.uniform(95, 155)
    t.doldur(taban, REGOLIT)

    katman_sayisi = rnd.randint(3, 11)
    sinirlar = sorted(rnd.uniform(0, n) for _ in range(katman_sayisi - 1))
    sinirlar = [0.0] + sinirlar + [float(n)]
    egim = rnd.uniform(-0.35, 0.35)

    genlik = rnd.uniform(9.0, 45.0)
    en_az_ayrim = max(4.0, genlik * 0.28)

    ofsetler = []
    onceki = 0.0
    for _ in range(len(sinirlar) - 1):
        yeni = rnd.uniform(-genlik, genlik)
        deneme = 0
        while abs(yeni - onceki) < en_az_ayrim and deneme < 20:
            yeni = rnd.uniform(-genlik, genlik)
            deneme += 1
        ofsetler.append(yeni)
        onceki = yeni

    for y in range(n):
        for x in range(n):
            yy = y + egim * (x - n / 2.0)
            k = 0
            for j in range(len(sinirlar) - 1):
                if sinirlar[j] <= yy < sinirlar[j + 1]:
                    k = j
                    break
            else:
                k = 0 if yy < sinirlar[0] else len(ofsetler) - 1
            t.ekle(y * n + x, ofsetler[k])

    _gurultu(t, rnd, rnd.uniform(3.0, 7.5))
    return t


def uret_olagandisi_morfoloji(rnd):
    t = _Tuval()
    n = t.n
    t.doldur(rnd.uniform(100, 155), REGOLIT)
    _gurultu(t, rnd, rnd.uniform(4.0, 9.0))
    for _ in range(rnd.randint(1, 2)):
        _duzensiz_kutle(
            t, rnd,
            rnd.uniform(n * 0.25, n * 0.75),
            rnd.uniform(n * 0.25, n * 0.75),
            rnd.uniform(6.0, 20.0),
            rnd.choice([-1, 1]) * rnd.uniform(26, 92),
        )
    for _ in range(rnd.randint(0, 4)):
        _elips(t, rnd, rnd.uniform(0, n), rnd.uniform(0, n),
               rnd.uniform(1.5, 3.5), rnd.uniform(1.5, 3.5),
               rnd.choice([-1, 1]) * rnd.uniform(25, 55))
    return t


def uret_hidratli_mineral(rnd):
    t = _Tuval()
    n = t.n
    taban = rnd.uniform(90, 145)
    t.doldur(taban, REGOLIT)
    _gurultu(t, rnd, rnd.uniform(4.0, 9.0))

    parlaklik = taban + rnd.uniform(32, 115)
    for _ in range(rnd.randint(1, 6)):
        _damar(t, rnd, parlaklik)

    for _ in range(rnd.randint(0, 3)):
        cx, cy = rnd.uniform(0, n), rnd.uniform(0, n)
        rx, ry = rnd.uniform(2.5, 6.0), rnd.uniform(2.5, 6.0)
        x0 = max(0, int(cx - rx)); x1 = min(n - 1, int(cx + rx))
        y0 = max(0, int(cy - ry)); y1 = min(n - 1, int(cy + ry))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                dx = (x - cx) / rx
                dy = (y - cy) / ry
                d = dx * dx + dy * dy
                if d <= 1.0:
                    t.karistir(y * n + x, MINERAL_RENK, parlaklik, 0.7 * (1.0 - d))
    return t


def zorlastir(t, rnd):
    gen, yuk = t.gen, t.yuk
    boyut = gen * yuk

    if rnd.random() < 0.5:
        for kanal in (t.r, t.g, t.b):
            for y in range(yuk):
                s = y * gen
                kanal[s:s + gen] = kanal[s:s + gen][::-1]

    gecis = rnd.choice([0, 0, 1, 1, 2])
    if gecis:
        t.r = G.gauss_bulanik(t.r, gen, yuk, gecis=gecis)
        t.g = G.gauss_bulanik(t.g, gen, yuk, gecis=gecis)
        t.b = G.gauss_bulanik(t.b, gen, yuk, gecis=gecis)

    kontrast = rnd.uniform(0.55, 1.45)
    parlaklik = rnd.uniform(-30, 30)
    for kanal in (t.r, t.g, t.b):
        ort = sum(kanal) / boyut
        for i in range(boyut):
            kanal[i] = ort + (kanal[i] - ort) * kontrast + parlaklik

    if rnd.random() < 0.35:
        toz = rnd.uniform(0.1, 0.35)
        for i in range(boyut):
            gri = (t.r[i] + t.g[i] + t.b[i]) / 3.0
            t.r[i] = t.r[i] * (1 - toz) + gri * toz
            t.g[i] = t.g[i] * (1 - toz) + gri * toz
            t.b[i] = t.b[i] * (1 - toz) + gri * toz

    _gurultu(t, rnd, rnd.uniform(1.0, 5.0))
    return t


URETECLER = {
    "bos_zemin": uret_bos_zemin,
    "gokyuzu": uret_gokyuzu,
    "genel_jeoloji": uret_genel_jeoloji,
    "katmanli_kayac": uret_katmanli_kayac,
    "olagandisi_morfoloji": uret_olagandisi_morfoloji,
    "hidratli_mineral": uret_hidratli_mineral,
}


def ornek_uret(sinif, rnd, zorlastirma=True):
    from . import ozellik as OZ
    t = URETECLER[sinif](rnd)
    if zorlastirma:
        zorlastir(t, rnd)
    kare = G.pil_den(t.pil(), azami_genislik=None)
    return OZ.cikar(kare)


def veri_seti(sinif_basina=250, tohum=7, ilerleme=None):
    if Image is None:
        raise RuntimeError("Pillow gerekli: python -m pip install pillow")

    rnd = random.Random(tohum)
    X, y = [], []
    toplam = sinif_basina * len(SINIFLAR)
    sayac = 0

    for indeks, sinif in enumerate(SINIFLAR):
        for _ in range(sinif_basina):
            X.append(ornek_uret(sinif, rnd))
            y.append(indeks)
            sayac += 1
            if ilerleme and sayac % 25 == 0:
                ilerleme(sayac, toplam)

    return X, y, list(SINIFLAR)


def _zemin_sahne(t, rnd):
    gen, yuk = t.gen, t.yuk
    ufuk = int(yuk * rnd.uniform(0.24, 0.34))

    gok_ust = rnd.uniform(165, 205)
    gok_alt = rnd.uniform(195, 230)
    kr, kg, kb = GOKYUZU_RENK
    for y in range(ufuk):
        v = gok_ust + (gok_alt - gok_ust) * (y / float(max(1, ufuk)))
        for x in range(gen):
            i = y * gen + x
            t.r[i] = v * kr; t.g[i] = v * kg; t.b[i] = v * kb

    zr, zg, zb = REGOLIT
    for y in range(ufuk, yuk):
        v = rnd.uniform(-2, 2) + 118 + 34 * ((y - ufuk) / float(max(1, yuk - ufuk)))
        for x in range(gen):
            i = y * gen + x
            t.r[i] = v * zr; t.g[i] = v * zg; t.b[i] = v * zb

    for _ in range(rnd.randint(14, 30)):
        _elips(t, rnd, rnd.uniform(0, gen), rnd.uniform(ufuk + 4, yuk),
               rnd.uniform(1.5, 4.0), rnd.uniform(1.2, 3.0), rnd.uniform(-16, -6))
    return ufuk


def _katmanli_blok(t, rnd, x0, y0, kg, ky):
    gen, yuk = t.gen, t.yuk
    kat = rnd.randint(5, 9)
    ofsetler = []
    onceki = 0.0
    for _ in range(kat):
        yeni = rnd.uniform(-40, 40)
        while abs(yeni - onceki) < 16:
            yeni = rnd.uniform(-40, 40)
        ofsetler.append(yeni)
        onceki = yeni
    for y in range(max(0, y0), min(yuk, y0 + ky)):
        k = min(kat - 1, int((y - y0) * kat / float(ky)))
        for x in range(max(0, x0), min(gen, x0 + kg)):
            t.ekle(y * gen + x, ofsetler[k] + 18)


def sahne_uret(tur, gen=480, yuk=360, tohum=None):
    rnd = random.Random(tohum)
    t = _Tuval(gen, yuk)
    ufuk = _zemin_sahne(t, rnd)

    if tur == "katmanli":
        _katmanli_blok(t, rnd,
                       int(gen * 0.52), ufuk + int(yuk * 0.10),
                       int(gen * 0.34), int(yuk * 0.40))
    elif tur == "damar":
        parlaklik = 215
        for _ in range(4):
            _damar(t, rnd, parlaklik,
                   merkez=(rnd.uniform(gen * 0.25, gen * 0.55),
                           rnd.uniform(ufuk + 30, yuk - 30)),
                   uzunluk=int(gen * 0.45))
    elif tur == "olagandisi":
        _duzensiz_kutle(t, rnd, gen * 0.38, ufuk + (yuk - ufuk) * 0.55,
                        min(gen, yuk) * 0.13, 78)

    _gurultu(t, rnd, 3.0)
    return t.pil()


def cift_sahne_uret(gen=480, yuk=360, tohum=5):
    rnd = random.Random(tohum)
    t1 = _Tuval(gen, yuk)
    ufuk = _zemin_sahne(t1, rnd)
    _gurultu(t1, rnd, 3.0)

    t2 = _Tuval(gen, yuk)
    t2.r = list(t1.r); t2.g = list(t1.g); t2.b = list(t1.b)

    kayma = 9.0
    for kanal in (t2.r, t2.g, t2.b):
        for i in range(len(kanal)):
            kanal[i] += kayma

    cx = gen * 0.62
    cy = ufuk + (yuk - ufuk) * 0.52
    _elips(t2, rnd, cx, cy, gen * 0.075, yuk * 0.055, 0, MINERAL_RENK)
    for y in range(int(cy - yuk * 0.06), int(cy + yuk * 0.06)):
        if y < 0 or y >= yuk:
            continue
        for x in range(int(cx - gen * 0.08), int(cx + gen * 0.08)):
            if x < 0 or x >= gen:
                continue
            dx = (x - cx) / (gen * 0.08)
            dy = (y - cy) / (yuk * 0.06)
            d = dx * dx + dy * dy
            if d <= 1.0:
                t2.karistir(y * gen + x, MINERAL_RENK, 205, 0.85 * (1.0 - d * 0.6))

    _gurultu(t2, rnd, 2.0)
    return t1.pil(), t2.pil()


def ornek_goruntu_kaydet(klasor, adet=2, tohum=99, buyutme=4):
    import os
    os.makedirs(klasor, exist_ok=True)
    rnd = random.Random(tohum)
    yollar = []
    for sinif in SINIFLAR:
        for k in range(adet):
            t = URETECLER[sinif](rnd)
            zorlastir(t, rnd)
            pil = t.pil()
            if buyutme > 1:
                pil = pil.resize((BOYUT * buyutme, BOYUT * buyutme), Image.NEAREST)
            yol = os.path.join(klasor, "%s_%d.png" % (sinif, k + 1))
            pil.save(yol, "PNG")
            yollar.append(yol)
    return yollar
