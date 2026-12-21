import math
import os

try:
    from PIL import Image
    PILLOW_VAR = True
except ImportError:  # pragma: no cover
    PILLOW_VAR = False


class Kare:

    def __init__(self, genislik, yukseklik, gri, r=None, g=None, b=None, pil=None):
        self.g = genislik
        self.y = yukseklik
        self.gri = gri
        self.r = r
        self.yesil = g
        self.b = b
        self.pil = pil
        self.olcek = 1.0

    def __len__(self):
        return len(self.gri)

    def piksel(self, x, y):
        return self.gri[y * self.g + x]


def _pil_gerekli():
    if not PILLOW_VAR:
        raise RuntimeError(
            "Pillow bulunamadi. Kurulum: python -m pip install pillow"
        )


def yukle(yol, azami_genislik=480):
    _pil_gerekli()
    pil = Image.open(yol)
    pil = pil.convert("RGB")
    return pil_den(pil, azami_genislik)


def pil_den(pil, azami_genislik=480):
    _pil_gerekli()
    if pil.mode != "RGB":
        pil = pil.convert("RGB")

    orijinal = pil
    olcek = 1.0
    if azami_genislik and pil.width > azami_genislik:
        olcek = azami_genislik / float(pil.width)
        yeni = (azami_genislik, max(1, int(pil.height * olcek)))
        pil = pil.resize(yeni, Image.LANCZOS)

    gen, yuk = pil.size
    veri = pil.tobytes()

    n = gen * yuk
    gri = [0.0] * n
    kr = [0.0] * n
    kg = [0.0] * n
    kb = [0.0] * n

    for i in range(n):
        j = i * 3
        r = veri[j]
        g = veri[j + 1]
        b = veri[j + 2]
        kr[i] = float(r)
        kg[i] = float(g)
        kb[i] = float(b)
        gri[i] = 0.299 * r + 0.587 * g + 0.114 * b

    kare = Kare(gen, yuk, gri, kr, kg, kb, pil=orijinal)
    kare.olcek = olcek
    return kare


def gauss_bulanik(kanal, gen, yuk, gecis=2):
    veri = list(kanal)
    for _ in range(gecis):
        ara = [0.0] * len(veri)
        for y in range(yuk):
            satir = y * gen
            for x in range(gen):
                sol = veri[satir + (x - 1 if x > 0 else 0)]
                orta = veri[satir + x]
                sag = veri[satir + (x + 1 if x < gen - 1 else gen - 1)]
                ara[satir + x] = (sol + 2.0 * orta + sag) * 0.25
        yeni = [0.0] * len(veri)
        for y in range(yuk):
            ust = (y - 1 if y > 0 else 0) * gen
            alt = (y + 1 if y < yuk - 1 else yuk - 1) * gen
            satir = y * gen
            for x in range(gen):
                yeni[satir + x] = (ara[ust + x] + 2.0 * ara[satir + x] + ara[alt + x]) * 0.25
        veri = yeni
    return veri


def sobel(kanal, gen, yuk):
    n = gen * yuk
    buyukluk = [0.0] * n
    gx_hepsi = [0.0] * n
    gy_hepsi = [0.0] * n

    for y in range(1, yuk - 1):
        ust = (y - 1) * gen
        orta = y * gen
        alt = (y + 1) * gen
        for x in range(1, gen - 1):
            a = kanal[ust + x - 1]; b = kanal[ust + x]; c = kanal[ust + x + 1]
            d = kanal[orta + x - 1];                     f = kanal[orta + x + 1]
            g_ = kanal[alt + x - 1]; h = kanal[alt + x]; i = kanal[alt + x + 1]

            gx = (c + 2.0 * f + i) - (a + 2.0 * d + g_)
            gy = (g_ + 2.0 * h + i) - (a + 2.0 * b + c)

            idx = orta + x
            gx_hepsi[idx] = gx
            gy_hepsi[idx] = gy
            buyukluk[idx] = math.sqrt(gx * gx + gy * gy)

    return buyukluk, gx_hepsi, gy_hepsi


def otsu_esik(veri, kova=64, ust_sinir=None):
    if not veri:
        return 0.0
    enb = ust_sinir if ust_sinir else max(veri)
    if enb <= 0:
        return 0.0

    hist = [0] * kova
    k = kova / enb
    for v in veri:
        i = int(v * k)
        if i >= kova:
            i = kova - 1
        elif i < 0:
            i = 0
        hist[i] += 1

    toplam = len(veri)
    toplam_agirlik = sum(i * hist[i] for i in range(kova))

    agirlik_arka = 0.0
    toplam_arka = 0.0
    en_iyi_varyans = -1.0
    en_iyi_kova = 0

    for i in range(kova):
        agirlik_arka += hist[i]
        if agirlik_arka == 0:
            continue
        agirlik_on = toplam - agirlik_arka
        if agirlik_on == 0:
            break
        toplam_arka += i * hist[i]
        ort_arka = toplam_arka / agirlik_arka
        ort_on = (toplam_agirlik - toplam_arka) / agirlik_on
        fark = ort_arka - ort_on
        varyans = agirlik_arka * agirlik_on * fark * fark
        if varyans > en_iyi_varyans:
            en_iyi_varyans = varyans
            en_iyi_kova = i

    return (en_iyi_kova + 0.5) / k


def esikle(veri, esik):
    return [1 if v >= esik else 0 for v in veri]


def genislet(maske, gen, yuk, yaricap=1):
    sonuc = list(maske)
    for _ in range(yaricap):
        yeni = [0] * len(sonuc)
        for y in range(yuk):
            y0 = y - 1 if y > 0 else 0
            y1 = y + 1 if y < yuk - 1 else yuk - 1
            for x in range(gen):
                if sonuc[y * gen + x]:
                    yeni[y * gen + x] = 1
                    continue
                x0 = x - 1 if x > 0 else 0
                x1 = x + 1 if x < gen - 1 else gen - 1
                bulundu = 0
                for yy in range(y0, y1 + 1):
                    satir = yy * gen
                    for xx in range(x0, x1 + 1):
                        if sonuc[satir + xx]:
                            bulundu = 1
                            break
                    if bulundu:
                        break
                yeni[y * gen + x] = bulundu
        sonuc = yeni
    return sonuc


def baglantili_bilesenler(maske, gen, yuk, en_az_alan=40):
    gorulen = bytearray(len(maske))
    bilesenler = []

    for bas in range(len(maske)):
        if maske[bas] == 0 or gorulen[bas]:
            continue

        yigin = [bas]
        gorulen[bas] = 1
        x0 = x1 = bas % gen
        y0 = y1 = bas // gen
        alan = 0

        while yigin:
            p = yigin.pop()
            alan += 1
            px = p % gen
            py = p // gen
            if px < x0: x0 = px
            if px > x1: x1 = px
            if py < y0: y0 = py
            if py > y1: y1 = py

            for dy in (-1, 0, 1):
                ny = py + dy
                if ny < 0 or ny >= yuk:
                    continue
                satir = ny * gen
                for dx in (-1, 0, 1):
                    nx = px + dx
                    if nx < 0 or nx >= gen:
                        continue
                    k = satir + nx
                    if maske[k] and not gorulen[k]:
                        gorulen[k] = 1
                        yigin.append(k)

        if alan >= en_az_alan:
            kutu_alan = (x1 - x0 + 1) * (y1 - y0 + 1)
            bilesenler.append({
                "kutu": (x0, y0, x1, y1),
                "alan": alan,
                "yogunluk": alan / float(kutu_alan) if kutu_alan else 0.0,
            })

    return bilesenler


def mutlak_fark(a, b):
    if len(a) != len(b):
        raise ValueError("Kare boyutlari uyusmuyor")
    return [abs(ai - bi) for ai, bi in zip(a, b)]


def doygunluk_haritasi(kare):
    n = kare.g * kare.y
    out = [0.0] * n
    r, g, b = kare.r, kare.yesil, kare.b
    for i in range(n):
        R = r[i]; G_ = g[i]; B = b[i]
        enb = R if R > G_ else G_
        if B > enb:
            enb = B
        enk = R if R < G_ else G_
        if B < enk:
            enk = B
        out[i] = (enb - enk) / (enb + 1e-6)
    return out


def medyan(veri, ornek=20000):
    n = len(veri)
    if n == 0:
        return 0.0
    if n <= ornek:
        s = sorted(veri)
    else:
        adim = n // ornek
        s = sorted(veri[::adim])
    return s[len(s) // 2]


def bant_maskele(maske, gen, yuk, ust_oran=0.0, alt_oran=1.0):
    for y in range(yuk):
        oran = y / float(yuk)
        if oran < ust_oran or oran > alt_oran:
            satir = y * gen
            for x in range(gen):
                maske[satir + x] = 0
    return maske


def kutu_baglamla(kutu, gen, yuk, en_az=140, baglam_orani=0.25):
    x0, y0, x1, y1 = kutu
    kg = x1 - x0 + 1
    ky = y1 - y0 + 1

    dolgu_x = max(int(kg * baglam_orani), (en_az - kg + 1) // 2, 4)
    dolgu_y = max(int(ky * baglam_orani), (en_az - ky + 1) // 2, 4)

    nx0 = max(0, x0 - dolgu_x)
    ny0 = max(0, y0 - dolgu_y)
    nx1 = min(gen - 1, x1 + dolgu_x)
    ny1 = min(yuk - 1, y1 + dolgu_y)
    return (nx0, ny0, nx1, ny1)


def kutuyu_olcekle(kutu, olcek):
    if olcek <= 0 or olcek == 1.0:
        return tuple(int(v) for v in kutu)
    k = 1.0 / olcek
    x0, y0, x1, y1 = kutu
    return (int(x0 * k), int(y0 * k), int(x1 * k), int(y1 * k))


def roi_kirp_kaydet(pil, kutu, yol, azami_kenar=420, kalite=70, bicim="WEBP"):
    _pil_gerekli()
    x0, y0, x1, y1 = kutu
    x0 = max(0, min(x0, pil.width - 1))
    y0 = max(0, min(y0, pil.height - 1))
    x1 = max(x0 + 1, min(x1 + 1, pil.width))
    y1 = max(y0 + 1, min(y1 + 1, pil.height))

    parca = pil.crop((x0, y0, x1, y1))

    if max(parca.size) > azami_kenar:
        k = azami_kenar / float(max(parca.size))
        yeni = (max(1, int(parca.width * k)), max(1, int(parca.height * k)))
        parca = parca.resize(yeni, Image.LANCZOS)

    klasor = os.path.dirname(yol)
    if klasor:
        os.makedirs(klasor, exist_ok=True)

    if bicim.upper() == "WEBP":
        parca.save(yol, "WEBP", quality=kalite, method=4)
    else:
        parca.convert("RGB").save(yol, "JPEG", quality=kalite, optimize=True)

    return {
        "yol": yol,
        "bayt": os.path.getsize(yol),
        "bicim": bicim.upper(),
        "boyut": parca.size,
    }


def yama_cikar(kare, kutu, boyut=64):
    _pil_gerekli()
    x0, y0, x1, y1 = kutu
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(kare.g - 1, x1); y1 = min(kare.y - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return None

    gen = x1 - x0 + 1
    yuk = y1 - y0 + 1
    ham = bytearray(gen * yuk * 3)
    k = 0
    for y in range(y0, y1 + 1):
        satir = y * kare.g
        for x in range(x0, x1 + 1):
            i = satir + x
            ham[k] = int(kare.r[i]); ham[k + 1] = int(kare.yesil[i]); ham[k + 2] = int(kare.b[i])
            k += 3

    pil = Image.frombytes("RGB", (gen, yuk), bytes(ham))
    pil = pil.resize((boyut, boyut), Image.LANCZOS)
    return pil_den(pil, azami_genislik=None)
