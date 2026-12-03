# 01 — Proje

## Konu

Dağıtık sistemlerde derin öğrenme modeli eğitimi.
Aynı model üç şekilde eğitilir ve eğitim süreleri karşılaştırılır:

| Kod | Yöntem | Açıklama |
|-----|--------|----------|
| B0 | Monolit, torch autograd | Tek bilgisayar. Doğruluk referansı. |
| B1 | Monolit, elle yazılmış kod | Tek bilgisayar, bizim forward/backward kodumuz, ağ yok. Hız referansı. |
| Y1 | Katman bazlı bölme | Katmanlar düğümlere dağıtılır (pipeline / model parallelism). Zincir topoloji. |
| Y2 | Katman içi bölme | Her katmanın ağırlık matrisi düğümlere bölünür (tensor parallelism). Yıldız topoloji. |

Eğitim tamdır: forward + backward + ağırlık güncellemesi.
Backward'da düğüm, gelen gradyanı alır ve bir önceki gradyanı üretip gönderir.

## Hedefler (öncelik sırasıyla)

1. **Doğruluk:** Y1 ve Y2, B0 ile tolerans içinde aynı sonucu üretir.
2. **Süre karşılaştırması:** Y1 ve Y2'nin eğitim süresi B1 ile karşılaştırılır. Sürenin nerede harcandığı (hesap, iletişim, serileştirme, bekleme) ölçülür ve darboğazlar gösterilir.
3. **Resilience:** Worker kesilmesi, katılması ve ana düğüm çökmesi doğru sonucu bozmaz.
4. **Crossover:** Model büyüdükçe ağ maliyetinin hesap maliyetinin altına indiği nokta CPU üzerinde gösterilir. Mikro benchmark ile ölçülür (K-045, F10.6): lokal pass süresi m, dağıtık pass süresi n, n > m eşiği.

## Kapsam

- CPU üzerinde. Her düğümde aynı thread sayısı (K-003).
- MLP ailesi: Küçük, Orta, Büyük, XL **zorunlu** (K-044).
- Ağ: tailnet (farklı ağlardaki bilgisayarlar).

## Opsiyonel (zaman kalırsa, sırasıyla)

1. Transformer ailesi (gittiği yere kadar)
2. Kablosuz LAN üzerinde ölçüm
3. Data parallelism
4. GPU üzerinde test
5. Model şekli: az-geniş vs çok-dar katman, aynı parametre (F12.8)
6. Asenkron pipeline, PipeDream tarzı (F12.9). Sonuç B0'dan ayrılır

## Kapsam dışı

- CPU'lar arası performans farkının giderilmesi. Fark göz ardı edilir, raporda belirtilir.
- Ana düğüm için yedekleme. Ana düğüm çökerse sistem durur ve checkpoint'ten devam eder (K-014).
- fp16/bf16 hesap veya iletişim. Her şey fp32 (K-053).
