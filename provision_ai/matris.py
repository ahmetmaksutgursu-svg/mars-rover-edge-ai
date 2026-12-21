import math
import random


def sifir(n):
    return [0.0] * n


def sifir_matris(satir, sutun):
    return [[0.0] * sutun for _ in range(satir)]


def he_baslat(giris, cikis, rnd):
    std = math.sqrt(2.0 / max(1, giris))
    return [[rnd.gauss(0.0, std) for _ in range(giris)] for _ in range(cikis)]


def mat_vek_carp(W, x):
    out = []
    for satir in W:
        t = 0.0
        for wi, xi in zip(satir, x):
            t += wi * xi
        out.append(t)
    return out


def vek_topla(a, b):
    return [ai + bi for ai, bi in zip(a, b)]


def vek_cikar(a, b):
    return [ai - bi for ai, bi in zip(a, b)]


def vek_olcekle(a, k):
    return [ai * k for ai in a]


def dis_carpim(a, b):
    return [[ai * bj for bj in b] for ai in a]


def devrik_carp(W, d):
    if not W:
        return []
    giris = len(W[0])
    out = [0.0] * giris
    for satir, di in zip(W, d):
        if di == 0.0:
            continue
        for j in range(giris):
            out[j] += satir[j] * di
    return out


def relu(x):
    return [xi if xi > 0.0 else 0.0 for xi in x]


def relu_turev(x):
    return [1.0 if xi > 0.0 else 0.0 for xi in x]


def softmax(x):
    if not x:
        return []
    m = max(x)
    us = [math.exp(xi - m) for xi in x]
    t = sum(us)
    if t == 0.0:
        return [1.0 / len(x)] * len(x)
    return [u / t for u in us]


def capraz_entropi(tahmin, hedef_indeks):
    p = tahmin[hedef_indeks]
    return -math.log(max(p, 1e-12))


def ortalama_std(kolonlar):
    n = len(kolonlar)
    if n == 0:
        return [], []
    boyut = len(kolonlar[0])
    ort = [0.0] * boyut
    for satir in kolonlar:
        for j in range(boyut):
            ort[j] += satir[j]
    ort = [o / n for o in ort]

    std = [0.0] * boyut
    for satir in kolonlar:
        for j in range(boyut):
            f = satir[j] - ort[j]
            std[j] += f * f
    std = [math.sqrt(s / n) for s in std]
    std = [s if s > 1e-8 else 1.0 for s in std]
    return ort, std


def normalize(x, ort, std):
    return [(xi - o) / s for xi, o, s in zip(x, ort, std)]


def karistir(liste, rnd):
    kopya = list(liste)
    rnd.shuffle(kopya)
    return kopya
