# Deney analizi: matrix

22 koşu, 22 kombinasyon. Kaynak: `ddt-analyze` (F10.5).

## Süre ve doğruluk

Hız: referans (B1, yoksa B0) ms/adım ÷ bu ms/adım; >1 kazanç. Val farkı: bu − B0 (aynı seed ve batch'te ~0 olmalı, K-012).

| Model | Yöntem | Tekrar | ms/adım | ± | Hız | Toplam sn | Val loss | Val farkı (B0) |
|---|---|---|---|---|---|---|---|---|
| kucuk | B0 | 1 | 3.35 | — | 0.82 | 3.4 | 1.9309 | 0.00000 |
| kucuk | B1 | 1 | 2.74 | — | 1.00 | 2.7 | 1.9309 | 0.00000 |
| kucuk | Y1 n2 | 1 | 19.17 | — | 0.14 | 19.2 | 1.9309 | 0.00000 |
| kucuk | Y2 n2 | 1 | 8.04 | — | 0.34 | 8.0 | 1.9309 | 0.00000 |
| kucuk | Y2 n3 | 1 | 28.96 | — | 0.09 | 29.0 | 1.9309 | 0.00000 |
| kucuk | Y2 n4 | 1 | 30.64 | — | 0.09 | 30.6 | 1.9309 | 0.00000 |
| orta | B0 | 1 | 21.08 | — | 0.95 | 21.1 | 1.9827 | 0.00000 |
| orta | B1 | 1 | 20.02 | — | 1.00 | 20.0 | 1.9827 | -0.00000 |
| orta | Y1 n2 | 1 | 47.23 | — | 0.42 | 47.2 | 1.9827 | -0.00000 |
| orta | Y1 n3 | 1 | 299.69 | — | 0.07 | 299.7 | 1.9827 | 0.00000 |
| orta | Y1 n4 | 1 | 305.18 | — | 0.07 | 305.2 | 1.9827 | 0.00000 |
| orta | Y2 n2 | 1 | 61.61 | — | 0.32 | 61.6 | 1.9827 | 0.00000 |
| orta | Y2 n3 | 1 | 407.92 | — | 0.05 | 407.9 | 1.9827 | -0.00000 |
| orta | Y2 n4 | 1 | 410.24 | — | 0.05 | 410.2 | 1.9827 | -0.00000 |
| buyuk | B0 | 1 | 81.85 | — | 0.99 | 81.9 | 2.0158 | 0.00000 |
| buyuk | B1 | 1 | 81.31 | — | 1.00 | 81.3 | 2.0158 | 0.00000 |
| buyuk | Y1 n2 | 1 | 108.53 | — | 0.75 | 108.5 | 2.0158 | -0.00000 |
| buyuk | Y2 n2 | 1 | 164.29 | — | 0.49 | 164.3 | 2.0158 | 0.00000 |
| xl | B0 | 1 | 234.50 | — | 0.98 | 234.5 | 2.0117 | 0.00000 |
| xl | B1 | 1 | 230.57 | — | 1.00 | 230.6 | 2.0117 | 0.00000 |
| xl | Y1 n2 | 1 | 284.83 | — | 0.81 | 284.8 | 2.0117 | 0.00000 |
| xl | Y2 n2 | 1 | 327.85 | — | 0.70 | 327.8 | 2.0117 | 0.00000 |

Süre dağılımı yok: koşularda JSONL olay logu bulunamadı (F2.3 eğitim koduna bağlanınca dolar).

## Y1 yük raporu (F6.5, stage toplamı, adım başı ms)

| Koşu | Hesap | Boşta | En büyük kuyruk |
|---|---|---|---|
| y1-kucuk-n2-r1 | 0.77 | 18.49 | 1 |
| y1-orta-n2-r1 | 13.66 | 32.73 | 1 |
| y1-orta-n3-r1 | 22.61 | 585.17 | 2 |
| y1-orta-n4-r1 | 24.27 | 914.73 | 2 |
| y1-buyuk-n2-r1 | 57.21 | 43.83 | 3 |
| y1-xl-n2-r1 | 206.55 | 53.43 | 3 |

## Grafikler

![time_by_model.png](time_by_model.png)
![size_vs_time.png](size_vs_time.png)
![loss_curves.png](loss_curves.png)
![nodes_effect.png](nodes_effect.png)
