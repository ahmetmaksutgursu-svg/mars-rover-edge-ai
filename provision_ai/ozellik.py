import math

from . import goruntu as G


OZELLIK_ADLARI = [
    "parlaklik_ort",
    "kontrast",
    "kenar_yogunlugu",
    "kenar_siddeti",
    "yatay_bantlilik",
    "satir_varyans_orani",
    "yon_tutarliligi",
    "yatay_kenar_agirligi",
    "doku_entropisi",
    "yerel_puruzluluk",
    "parlak_leke_orani",
    "koyu_leke_orani",
    "dikey_parlaklik_egimi",
    "doygunluk",
    "mavi_kirmizi_farki",
    "renk_degiskenligi",
]

OZELLIK_SAYISI = len(OZELLIK_ADLARI)


def _ortalama(v):
    return sum(v) / len(v) if v else 0.0


def _std(v, ort=None):
    if not v:
        return 0.0
    if ort is None:
        ort = _ortalama(v)
    t = 0.0
    for x in v:
        f = x - ort
        t += f * f
    return math.sqrt(t / len(v))


def _kirp(x, alt=0.0, ust=1.0):
    return alt if x < alt else (ust if x > ust else x)


def cikar(kare):
    gen, yuk = kare.g, kare.y
    gri = kare.gri
    n = len(gri)
    if n == 0:
        return [0.0] * OZELLIK_SAYISI

    ort = _ortalama(gri)
    std = _std(gri, ort)
    f_parlaklik = ort / 255.0
    f_kontrast = _kirp(std / 80.0)

    yumusak = G.gauss_bulanik(gri, gen, yuk, gecis=1)
    buyukluk, gx, gy = G.sobel(yumusak, gen, yuk)

    ic_buyukluk = [buyukluk[y * gen + x]
                   for y in range(1, yuk - 1)
                   for x in range(1, gen - 1)] or [0.0]

    esik = G.otsu_esik(ic_buyukluk)
    kenar_sayisi = sum(1 for v in ic_buyukluk if v >= max(esik, 20.0))
    f_kenar_yogunlugu = _kirp(kenar_sayisi / float(len(ic_buyukluk)) / 0.35)
    f_kenar_siddeti = _kirp(_ortalama(ic_buyukluk) / 120.0)

    satir_ort = []
    for y in range(yuk):
        s = y * gen
        satir_ort.append(sum(gri[s:s + gen]) / gen)
    sutun_ort = []
    for x in range(gen):
        t = 0.0
        for y in range(yuk):
            t += gri[y * gen + x]
        sutun_ort.append(t / yuk)

    satir_var = _std(satir_ort) ** 2
    sutun_var = _std(sutun_ort) ** 2
    toplam_var = std ** 2 + 1e-6

    f_yatay_bantlilik = _kirp(satir_var / (satir_var + sutun_var + 1e-6))
    f_satir_varyans = _kirp(satir_var / toplam_var)

    cift_x = 0.0
    cift_y = 0.0
    enerji = 0.0
    dikey_enerji = 0.0
    for i in range(n):
        ax, ay = gx[i], gy[i]
        e = ax * ax + ay * ay
        if e <= 0.0:
            continue
        enerji += e
        dikey_enerji += ay * ay
        cift_x += ax * ax - ay * ay
        cift_y += 2.0 * ax * ay

    if enerji > 0:
        f_yon_tutarliligi = _kirp(math.sqrt(cift_x * cift_x + cift_y * cift_y) / enerji)
        f_yatay_kenar = _kirp(dikey_enerji / enerji)
    else:
        f_yon_tutarliligi = 0.0
        f_yatay_kenar = 0.0

    kova = 32
    hist = [0] * kova
    for v in gri:
        i = int(v * kova / 256.0)
        if i >= kova:
            i = kova - 1
        hist[i] += 1
    entropi = 0.0
    for c in hist:
        if c:
            p = c / float(n)
            entropi -= p * math.log(p, 2)
    f_entropi = _kirp(entropi / math.log(kova, 2))

    ig = [0.0] * ((gen + 1) * (yuk + 1))
    ik = [0.0] * ((gen + 1) * (yuk + 1))
    for y in range(yuk):
        satir_t = 0.0
        satir_k = 0.0
        ust = y * (gen + 1)
        alt = (y + 1) * (gen + 1)
        kaynak = y * gen
        for x in range(gen):
            v = gri[kaynak + x]
            satir_t += v
            satir_k += v * v
            ig[alt + x + 1] = ig[ust + x + 1] + satir_t
            ik[alt + x + 1] = ik[ust + x + 1] + satir_k

    toplam_yerel = 0.0
    sayac = 0
    for y in range(1, yuk - 1):
        u = (y - 1) * (gen + 1)
        a = (y + 2) * (gen + 1)
        for x in range(1, gen - 1):
            x0 = x - 1
            x1 = x + 2
            t = ig[a + x1] - ig[a + x0] - ig[u + x1] + ig[u + x0]
            k = ik[a + x1] - ik[a + x0] - ik[u + x1] + ik[u + x0]
            po = t / 9.0
            pv = k / 9.0 - po * po
            if pv > 0.0:
                toplam_yerel += math.sqrt(pv)
            sayac += 1
    f_puruzluluk = _kirp((toplam_yerel / sayac if sayac else 0.0) / 40.0)

    ust_sinir = ort + 2.0 * std
    alt_sinir = ort - 2.0 * std
    parlak = sum(1 for v in gri if v > ust_sinir)
    koyu = sum(1 for v in gri if v < alt_sinir)
    f_parlak_leke = _kirp(parlak / float(n) / 0.10)
    f_koyu_leke = _kirp(koyu / float(n) / 0.10)

    yari = yuk // 2
    if yari > 0:
        ust_ort = sum(gri[:yari * gen]) / (yari * gen)
        alt_ort = sum(gri[yari * gen:]) / max(1, (yuk - yari) * gen)
        f_dikey_egim = _kirp((ust_ort - alt_ort) / 120.0, -1.0, 1.0)
    else:
        f_dikey_egim = 0.0

    if kare.r is not None:
        doygunluk_toplam = 0.0
        br_toplam = 0.0
        for i in range(n):
            r, g, b = kare.r[i], kare.yesil[i], kare.b[i]
            enb = r if r > g else g
            if b > enb:
                enb = b
            enk = r if r < g else g
            if b < enk:
                enk = b
            doygunluk_toplam += (enb - enk) / (enb + 1e-6)
            br_toplam += (b - r)
        f_doygunluk = _kirp(doygunluk_toplam / n)
        f_br = _kirp((br_toplam / n) / 120.0, -1.0, 1.0)

        r_std = _std(kare.r)
        g_std = _std(kare.yesil)
        b_std = _std(kare.b)
        f_renk_degiskenlik = _kirp(((r_std + g_std + b_std) / 3.0) / 80.0)
    else:
        f_doygunluk = 0.0
        f_br = 0.0
        f_renk_degiskenlik = 0.0

    return [
        f_parlaklik,
        f_kontrast,
        f_kenar_yogunlugu,
        f_kenar_siddeti,
        f_yatay_bantlilik,
        f_satir_varyans,
        f_yon_tutarliligi,
        f_yatay_kenar,
        f_entropi,
        f_puruzluluk,
        f_parlak_leke,
        f_koyu_leke,
        f_dikey_egim,
        f_doygunluk,
        f_br,
        f_renk_degiskenlik,
    ]


def sozluk(vektor):
    return {ad: round(deger, 4) for ad, deger in zip(OZELLIK_ADLARI, vektor)}
