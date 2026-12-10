# Deney analizi: full5k

16 koşu, 16 kombinasyon. Kaynak: `ddt-analyze` (F10.5).

## Süre ve doğruluk

Hız: referans (B1, yoksa B0) ms/adım ÷ bu ms/adım; >1 kazanç. Val farkı: bu − B0 (aynı seed ve batch'te ~0 olmalı, K-012).

| Model | Yöntem | Tekrar | ms/adım | ± | Hız | Toplam sn | Val loss | Val farkı (B0) |
|---|---|---|---|---|---|---|---|---|
| kucuk | B0 | 1 | 2.99 | — | 0.85 | 14.9 | 1.4788 | 0.00000 |
| kucuk | B1 | 1 | 2.55 | — | 1.00 | 12.7 | 1.4788 | 0.00000 |
| kucuk | Y1 n2 | 1 | 19.09 | — | 0.13 | 95.4 | 1.4788 | 0.00000 |
| kucuk | Y2 n2 | 1 | 8.44 | — | 0.30 | 42.2 | 1.4788 | 0.00000 |
| orta | B0 | 1 | 20.87 | — | 1.03 | 104.4 | 1.3677 | 0.00000 |
| orta | B1 | 1 | 21.50 | — | 1.00 | 107.5 | 1.3677 | 0.00000 |
| orta | Y1 n2 | 1 | 48.65 | — | 0.44 | 243.3 | 1.3677 | 0.00000 |
| orta | Y2 n2 | 1 | 59.90 | — | 0.36 | 299.5 | 1.3677 | 0.00000 |
| buyuk | B0 | 1 | 80.84 | — | 1.02 | 404.2 | 1.3798 | 0.00000 |
| buyuk | B1 | 1 | 82.34 | — | 1.00 | 411.7 | 1.3798 | 0.00000 |
| buyuk | Y1 n2 | 1 | 112.93 | — | 0.73 | 564.6 | 1.3798 | 0.00000 |
| buyuk | Y2 n2 | 1 | 168.46 | — | 0.49 | 842.3 | 1.3798 | 0.00000 |
| xl | B0 | 1 | 229.56 | — | 1.01 | 1147.8 | 1.4018 | 0.00000 |
| xl | B1 | 1 | 230.98 | — | 1.00 | 1154.9 | 1.4018 | -0.00000 |
| xl | Y1 n2 | 1 | 307.64 | — | 0.75 | 1538.2 | 1.4018 | -0.00000 |
| xl | Y2 n2 | 1 | 340.75 | — | 0.68 | 1703.7 | 1.4018 | 0.00000 |

Süre dağılımı yok: koşularda JSONL olay logu bulunamadı (F2.3 eğitim koduna bağlanınca dolar).

## Y1 yük raporu (F6.5, stage toplamı, adım başı ms)

| Koşu | Hesap | Boşta | En büyük kuyruk |
|---|---|---|---|
| y1-kucuk-n2-r1 | 0.84 | 18.26 | 2 |
| y1-orta-n2-r1 | 17.01 | 30.68 | 2 |
| y1-buyuk-n2-r1 | 60.52 | 46.56 | 3 |
| y1-xl-n2-r1 | 220.69 | 60.72 | 3 |

## Grafikler

![time_by_model.png](time_by_model.png)
![size_vs_time.png](size_vs_time.png)
![loss_curves.png](loss_curves.png)
