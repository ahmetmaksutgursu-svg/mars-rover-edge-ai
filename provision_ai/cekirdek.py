import json

GONDER = "GÖNDER"
BEKLET = "BEKLET"
UYARI = "UYARI"
SIL = "SİL"

GECERLI_KARARLAR = (GONDER, BEKLET, UYARI, SIL)

KRITIK = "Kritik"
YUKSEK = "Yüksek"
NORMAL = "Normal"
DUSUK = "Düşük"
GEREKSIZ = "Gereksiz"

GECERLI_ONCELIKLER = (KRITIK, YUKSEK, NORMAL, DUSUK, GEREKSIZ)

ONCELIK_SIRASI = {
    KRITIK: 1,
    YUKSEK: 2,
    NORMAL: 3,
    DUSUK: 4,
    GEREKSIZ: 5,
}

ILETIM_POLITIKASI = {
    KRITIK:   {"sikistirma": "kayıpsız",        "kalite": 100, "bicim": "PNG",  "gecikme": "ilk iletişim penceresi"},
    YUKSEK:   {"sikistirma": "minimum",         "kalite": 85,  "bicim": "WEBP", "gecikme": "yüksek öncelikli kuyruk"},
    NORMAL:   {"sikistirma": "standart",        "kalite": 70,  "bicim": "WEBP", "gecikme": "standart kuyruk"},
    DUSUK:    {"sikistirma": "yüksek",          "kalite": 45,  "bicim": "WEBP", "gecikme": "bant genişliği boşalınca"},
    GEREKSIZ: {"sikistirma": "iletilmeyecek",   "kalite": 0,   "bicim": "-",    "gecikme": "gönderilmiyor"},
}


def karar_uret(karar, oncelik, gerekce, optimizasyon):
    if karar not in GECERLI_KARARLAR:
        raise ValueError("Gecersiz karar: %r" % (karar,))
    if oncelik not in GECERLI_ONCELIKLER:
        raise ValueError("Gecersiz oncelik: %r" % (oncelik,))

    return {
        "provison_karari": karar,
        "oncelik_sirasi": oncelik,
        "bilimsel_gerekce": str(gerekce).strip(),
        "optimizasyon_adimi": str(optimizasyon).strip(),
    }


def json_metni(karar_sozlugu, girintili=True):
    return json.dumps(
        karar_sozlugu,
        ensure_ascii=False,
        indent=2 if girintili else None,
    )


def onceligi_yukselt(oncelik, basamak=1):
    sirali = [GEREKSIZ, DUSUK, NORMAL, YUKSEK, KRITIK]
    i = sirali.index(oncelik)
    return sirali[min(len(sirali) - 1, i + basamak)]


def daha_onemli(a, b):
    return a if ONCELIK_SIRASI[a] <= ONCELIK_SIRASI[b] else b
