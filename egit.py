import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from provision_ai import sentetik
from provision_ai.sinir_agi import SinirAgi
from provision_ai.ozellik import OZELLIK_ADLARI, OZELLIK_SAYISI

PAKET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "provision_ai")
MODEL_YOLU = os.path.join(PAKET, "model.json")


def cizgi(baslik=""):
    if baslik:
        print("\n" + "=" * 74)
        print(baslik)
        print("=" * 74)
    else:
        print("-" * 74)


def main():
    sinif_basina = int(sys.argv[1]) if len(sys.argv) > 1 else 250

    cizgi("PROVISION - GORSEL SINIFLANDIRICI EGITIMI")
    print("Sinif basina ornek : %d" % sinif_basina)
    print("Sinif sayisi       : %d  (%s)" % (len(sentetik.SINIFLAR),
                                             ", ".join(sentetik.SINIFLAR)))
    print("Ozellik sayisi     : %d" % OZELLIK_SAYISI)
    print("Yama boyutu        : %dx%d" % (sentetik.BOYUT, sentetik.BOYUT))

    cizgi("1/4  Sentetik veri uretiliyor ve ozellikler cikariliyor")
    baslangic = time.time()

    def ilerleme(tamam, toplam):
        yuzde = 100.0 * tamam / toplam
        sys.stdout.write("\r      %d/%d  (%%%.0f)" % (tamam, toplam, yuzde))
        sys.stdout.flush()

    X, y, siniflar = sentetik.veri_seti(sinif_basina=sinif_basina, ilerleme=ilerleme)
    print("\r      %d ornek hazir. Sure: %.1f sn%s" %
          (len(X), time.time() - baslangic, " " * 20))

    cizgi("2/4  Veri ayriliyor (%80 egitim / %20 test)")
    indeksler = list(range(len(X)))
    random.Random(11).shuffle(indeksler)
    kesim = int(len(indeksler) * 0.8)
    egitim_i = indeksler[:kesim]
    test_i = indeksler[kesim:]

    Xe = [X[i] for i in egitim_i]; ye = [y[i] for i in egitim_i]
    Xt = [X[i] for i in test_i];   yt = [y[i] for i in test_i]
    print("      Egitim: %d ornek | Test: %d ornek" % (len(Xe), len(Xt)))

    cizgi("3/4  Sinir agi egitiliyor  (16 -> 24 -> 16 -> 6, ReLU + softmax, Adam)")
    ag = SinirAgi([OZELLIK_SAYISI, 24, 16, len(siniflar)], tohum=42)

    baslangic = time.time()

    def gunluk(k):
        if k["devir"] % 10 == 0 or k["devir"] == 1:
            print("      devir %3d | kayip %.4f | egitim %%%.1f | test %%%.1f" % (
                k["devir"], k["kayip"], k["egitim_dogrulugu"] * 100,
                k.get("dogrulama_dogrulugu", 0) * 100))

    ag.egit(Xe, ye, siniflar, devir=80, yigin=16, lr=0.01, l2=1e-4,
            dogrulama=(Xt, yt), gunluk=gunluk)
    egitim_suresi = time.time() - baslangic

    cizgi("4/4  Degerlendirme")
    egitim_dog = ag.dogruluk(Xe, ye)
    test_dog = ag.dogruluk(Xt, yt)
    print("      Egitim dogrulugu : %%%.2f" % (egitim_dog * 100))
    print("      TEST DOGRULUGU   : %%%.2f" % (test_dog * 100))
    print("      Egitim suresi    : %.1f sn" % egitim_suresi)

    T, kalib = ag.sicaklik_ayarla(Xt, yt)
    print("\n      Guven kalibrasyonu (temperature scaling):")
    print("      Sicaklik T           : %.2f" % T)
    print("      Ortalama guven (once): %%%.1f" % (kalib["ortalama_guven_kalibrasyonsuz"] * 100))
    print("      Ortalama guven (sonra): %%%.1f  <- gercek dogruluk %%%.1f" % (
        kalib["ortalama_guven_kalibrasyonlu"] * 100, kalib["dogruluk"] * 100))

    ood = ag.dagilim_kalibrasyonu(Xe, yuzde=95)
    print("\n      Dagilim disi (OOD) kalibrasyonu:")
    print("      Egitim ortalama uzakligi : %.2f" % ood["ortalama_uzaklik"])
    print("      Esik (%%95 dilim)         : %.2f" % ood["dagilim_esigi"])
    print("      -> Bu esigin uzerindeki girdilerde guven otomatik dusurulur.")

    km = ag.karisiklik_matrisi(Xt, yt)

    print("\n      Karisiklik matrisi (satir = gercek, sutun = tahmin):")
    kisa = [s[:9] for s in siniflar]
    print("      %-22s" % "" + " ".join("%9s" % k for k in kisa))
    for i, s in enumerate(siniflar):
        print("      %-22s" % s[:22] + " ".join("%9d" % v for v in km[i]))

    print("\n      Sinif basina performans:")
    print("      %-22s %10s %10s %10s" % ("sinif", "kesinlik", "duyarlilik", "F1"))
    for i, s in enumerate(siniflar):
        tp = km[i][i]
        fn = sum(km[i]) - tp
        fp = sum(km[j][i] for j in range(len(siniflar))) - tp
        kesinlik = tp / (tp + fp) if (tp + fp) else 0.0
        duyarlilik = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if (kesinlik + duyarlilik) else 0.0
        print("      %-22s %9.1f%% %9.1f%% %9.1f%%" % (s[:22], kesinlik * 100,
                                                       duyarlilik * 100, f1 * 100))

    bilgi = {
        "surum": "1.0",
        "egitim_tarihi": time.strftime("%Y-%m-%d %H:%M"),
        "veri_kaynagi": "sentetik Mars benzeri prosedurel dokular (provision_ai/sentetik.py)",
        "ornek_sayisi": len(X),
        "egitim_ornegi": len(Xe),
        "test_ornegi": len(Xt),
        "egitim_dogrulugu": round(egitim_dog, 4),
        "test_dogrulugu": round(test_dog, 4),
        "egitim_suresi_sn": round(egitim_suresi, 1),
        "kalibrasyon": kalib,
        "ood_kalibrasyonu": ood,
        "ozellikler": OZELLIK_ADLARI,
        "mimari": "16 -> 24 -> 16 -> 6 (ReLU, softmax, capraz entropi, Adam)",
        "uyari": ("Model sentetik verilerle egitilmistir. Ucus oncesi gercek "
                  "MSL/Mars2020 goruntuleriyle yeniden egitilmeli ve yanlis negatif "
                  "analizi yapilmalidir."),
    }
    ag.kaydet(MODEL_YOLU, ek_bilgi=bilgi)
    boyut = os.path.getsize(MODEL_YOLU)
    print("\n      Model kaydedildi: %s  (%.1f KB)" % (MODEL_YOLU, boyut / 1024.0))

    ornek_klasor = os.path.join(os.path.dirname(PAKET), "egitim_ornekleri")
    try:
        yollar = sentetik.ornek_goruntu_kaydet(ornek_klasor, adet=2)
        print("      Ornek egitim gorselleri: %s (%d dosya)" % (ornek_klasor, len(yollar)))
    except Exception as hata:
        print("      Ornek gorseller kaydedilemedi: %s" % hata)

    cizgi("EGITIM TAMAMLANDI")


if __name__ == "__main__":
    main()
