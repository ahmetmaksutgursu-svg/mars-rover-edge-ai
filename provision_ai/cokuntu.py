from . import goruntu as G

BLOK_ORANI = 0.11

KOYULUK_YUZDELIGI = 0.88

MUTLAK_ESIK_TABANI = 16.0

EN_AZ_ALAN_ORANI = 0.0012

BIRLESTIRME_ORANI = 0.055

EN_AZ_DOLGU = 0.22

AZAMI_ALAN_ORANI = 0.45

EN_AZ_KUTU_ORANI = 0.02


def arka_plan(kanal, gen, yuk, blok):
    if blok < 2:
        blok = 2
    bg = max(1, (gen + blok - 1) // blok)
    by = max(1, (yuk + blok - 1) // blok)

    toplam = [0.0] * (bg * by)
    sayac = [0] * (bg * by)
    for y in range(yuk):
        jy = y // blok
        if jy >= by:
            jy = by - 1
        satir = y * gen
        taban = jy * bg
        for x in range(gen):
            jx = x // blok
            if jx >= bg:
                jx = bg - 1
            k = taban + jx
            toplam[k] += kanal[satir + x]
            sayac[k] += 1
    kaba = [(toplam[i] / sayac[i]) if sayac[i] else 0.0 for i in range(bg * by)]

    cikti = [0.0] * (gen * yuk)
    for y in range(yuk):
        fy = (y + 0.5) / blok - 0.5
        y0 = int(fy) if fy >= 0 else -1
        ty = fy - y0
        y0k = 0 if y0 < 0 else (by - 1 if y0 > by - 1 else y0)
        y1k = 0 if y0 + 1 < 0 else (by - 1 if y0 + 1 > by - 1 else y0 + 1)
        satir = y * gen
        u0 = y0k * bg
        u1 = y1k * bg
        for x in range(gen):
            fx = (x + 0.5) / blok - 0.5
            x0 = int(fx) if fx >= 0 else -1
            tx = fx - x0
            x0k = 0 if x0 < 0 else (bg - 1 if x0 > bg - 1 else x0)
            x1k = 0 if x0 + 1 < 0 else (bg - 1 if x0 + 1 > bg - 1 else x0 + 1)
            ust = kaba[u0 + x0k] * (1.0 - tx) + kaba[u0 + x1k] * tx
            alt = kaba[u1 + x0k] * (1.0 - tx) + kaba[u1 + x1k] * tx
            cikti[satir + x] = ust * (1.0 - ty) + alt * ty
    return cikti


def koyuluk_haritasi(kare, blok_orani=BLOK_ORANI):
    gen, yuk = kare.g, kare.y
    yumusak = G.gauss_bulanik(kare.gri, gen, yuk, gecis=1)
    blok = max(2, int(max(gen, yuk) * blok_orani))
    ap = arka_plan(yumusak, gen, yuk, blok)
    harita = [0.0] * (gen * yuk)
    for i in range(gen * yuk):
        d = ap[i] - yumusak[i]
        if d > 0.0:
            harita[i] = d
    return harita


def _kutulari_birlestir(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _bosluk(a, b):
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return max(dx, dy)


def _dolgu(kutu, alan):
    kg = kutu[2] - kutu[0] + 1
    ky = kutu[3] - kutu[1] + 1
    return alan / float(kg * ky) if kg > 0 and ky > 0 else 0.0


def birlestir(bilesenler, esik_px, azami_kutu_alani, en_az_dolgu=0.22):
    ogeler = [{"kutu": b["kutu"], "alan": b["alan"]} for b in bilesenler]
    degisti = True
    while degisti and len(ogeler) > 1:
        degisti = False
        yeni = []
        while ogeler:
            baz = ogeler.pop()
            kalan = []
            for o in ogeler:
                if _bosluk(baz["kutu"], o["kutu"]) > esik_px:
                    kalan.append(o)
                    continue
                birlesim = _kutulari_birlestir(baz["kutu"], o["kutu"])
                b_alan = baz["alan"] + o["alan"]
                kg = birlesim[2] - birlesim[0] + 1
                ky = birlesim[3] - birlesim[1] + 1
                if kg * ky > azami_kutu_alani or _dolgu(birlesim, b_alan) < en_az_dolgu:
                    kalan.append(o)
                    continue
                baz = {"kutu": birlesim, "alan": b_alan}
                degisti = True
            ogeler = kalan
            yeni.append(baz)
        ogeler = yeni
    return ogeler


CERCEVE_AZAMI_EN_ORANI = 0.45
CERCEVE_BOSLUK_ORANI = 0.055
CERCEVE_EN_AZ_DOLGU = 0.15


def cerceveyi_buyut(bolgeler, gen, yuk):
    if not bolgeler:
        return None, 0
    kutu = bolgeler[0]["kutu"]
    alan = bolgeler[0]["alan"]
    azami_en = CERCEVE_AZAMI_EN_ORANI * gen
    esik_px = max(4, int(max(gen, yuk) * CERCEVE_BOSLUK_ORANI))

    adaylar = [b for b in bolgeler[1:]
               if (b["kutu"][2] - b["kutu"][0] + 1) <= azami_en]
    katilan = 0
    degisti = True
    while degisti:
        degisti = False
        kalan = []
        for b in adaylar:
            if _bosluk(kutu, b["kutu"]) > esik_px:
                kalan.append(b)
                continue
            birlesim = _kutulari_birlestir(kutu, b["kutu"])
            if _dolgu(birlesim, alan + b["alan"]) < CERCEVE_EN_AZ_DOLGU:
                kalan.append(b)
                continue
            kutu, alan = birlesim, alan + b["alan"]
            katilan += 1
            degisti = True
        adaylar = kalan
    return kutu, katilan


def cokuntuler(kare, ust_bant=0.0, alt_bant=1.0,
               yuzdelik=KOYULUK_YUZDELIGI,
               en_az_alan_orani=EN_AZ_ALAN_ORANI,
               birlestirme_orani=BIRLESTIRME_ORANI,
               azami_alan_orani=AZAMI_ALAN_ORANI,
               en_az_kutu_orani=EN_AZ_KUTU_ORANI):
    gen, yuk = kare.g, kare.y
    n = gen * yuk
    harita = koyuluk_haritasi(kare)

    sahne_medyani = G.medyan(kare.gri)

    sirali = sorted(harita)
    esik = max(sirali[min(n - 1, int(n * yuzdelik))], MUTLAK_ESIK_TABANI)

    maske = G.esikle(harita, esik)
    maske = G.bant_maskele(maske, gen, yuk, ust_oran=ust_bant, alt_oran=alt_bant)
    maske = G.genislet(maske, gen, yuk, yaricap=1)

    en_az_alan = max(24, int(n * en_az_alan_orani))
    bilesenler = G.baglantili_bilesenler(maske, gen, yuk, en_az_alan=en_az_alan)
    if not bilesenler:
        return []

    esik_px = max(4, int(max(gen, yuk) * birlestirme_orani))
    bolgeler = birlestir(bilesenler, esik_px, azami_kutu_alani=azami_alan_orani * n,
                        en_az_dolgu=EN_AZ_DOLGU)

    sonuc = []
    for b in bolgeler:
        x0, y0, x1, y1 = b["kutu"]
        kg, ky = x1 - x0 + 1, y1 - y0 + 1
        if kg < 8 or ky < 8:
            continue
        if kg * ky > azami_alan_orani * n:
            continue
        if kg * ky < en_az_kutu_orani * n:
            continue

        toplam = 0.0
        gri_toplam = 0.0
        sayi = 0
        for y in range(y0, y1 + 1):
            satir = y * gen
            for x in range(x0, x1 + 1):
                toplam += harita[satir + x]
                gri_toplam += kare.gri[satir + x]
                sayi += 1
        derinlik = toplam / sayi if sayi else 0.0
        if sayi and (gri_toplam / sayi) >= sahne_medyani:
            continue

        dolgu = b["alan"] / float(kg * ky)
        kanit = min(1.0, derinlik / 28.0) * min(1.0, dolgu / 0.35)
        sonuc.append({
            "kutu": b["kutu"],
            "alan": b["alan"],
            "derinlik": derinlik,
            "dolgu": dolgu,
            "kanit": kanit,
        })

    sonuc.sort(key=lambda b: (b["kanit"], b["alan"]), reverse=True)
    return sonuc
