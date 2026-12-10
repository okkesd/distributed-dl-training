# 09 — Deney Planı

## Modeller

### MLP ailesi (Bengio tarzı, karakter seviyesi) — hepsi zorunlu (K-044)

Bağlam 64 karakter, embedding 32 → girdi 2048. Gizli katmanlarda tanh, her katmanda bias. Vocab 90.

| Model | Mimari | Linear sayısı | Parametre | Y1 en fazla stage | Durum |
|-------|--------|---------------|-----------|-------------------|-------|
| Küçük | 2048 → 256 → 90 | 2 | 550,554 (2.1 MB) | 2 | Zorunlu |
| Orta | 2048 → 1024 ×3 → 90 | 4 | 4,292,506 (16.4 MB) | 4 | Zorunlu |
| Büyük | 2048 → 2048 ×4 → 90 | 5 | 16,972,698 (64.7 MB) | 5 | Zorunlu |
| XL | 2048 → 3584 ×4 → 90 | 5 | 46,215,066 (176.3 MB) | 5 | Zorunlu (K-044) |

- Önceki XL (4096 genişlik, ~59M) 50M sınırını aştığı için 3584'e düşürüldü.
- Küçük büyütülmez, daha az düğümle denenir (K-015).
- Config: `src/ddt/model/config.py` (`MODELS`). Özet: `uv run python -m ddt.model.config`.
- Eski kod (referans): `~/okkes/school/dagitik/model_train.py`. Bu projede sıfırdan yazılıyor.

### Bölme planı (F3, K-047, K-048)

Hesap payı (FLOP ∝ girdi×çıktı). Y1'de stage 0 ana düğüm. `uv run python -m ddt.model.split`

| Model | N | Y1 stage'ler (M \| W1 \| W2 \| W3) | Y1 darboğaz | Y2 parça (A çıktısı) |
|-------|---|-------------------------------------|-------------|----------------------|
| Küçük | 2 | L1 96% \| L2 4% | 96% | 128/128 |
| Küçük | 3, 4 | — | — | 86/85/85, 64×4 |
| Orta | 2 | L1 49% \| L2-L4 51% | 51% | 512×2 |
| Orta | 3 | L1 49% \| L2 24% \| L3-L4 27% | 49% | 342/341/341 |
| Orta | 4 | L1 49% \| L2 24% \| L3 24% \| L4 2% | 49% | 256×4 |
| Büyük | 2 | L1-L2 49% \| L3-L5 51% | 51% | 1024×2 |
| Büyük | 3 | L1 25% \| L2-L3 49% \| L4-L5 26% | 49% | 683/683/682 |
| Büyük | 4 | L1 25% \| L2 25% \| L3 25% \| L4-L5 26% | 26% | 512×4 |
| XL | 2 | L1-L2 44% \| L3-L5 56% | 56% | 1792×2 |
| XL | 3 | L1-L2 44% \| L3 28% \| L4-L5 29% | 44% | 1195/1195/1194 |
| XL | 4 | L1 16% \| L2 28% \| L3 28% \| L4-L5 29% | 29% | 896×4 |

- Y2 çiftleri: (L1, L2), (L3, L4). Büyük ve XL'de L5 ana düğümde tek başına.
- Orta Y1 N=4, N=3'e göre kazanç getirmez (L1 tek başına %49). Matristen çıkmaz, raporda bulgu.
- Y1 stage sınırında adım başı aktarım (ileri, geri ayrı): Küçük 256 KB, Orta 1 MB, Büyük 2 MB, XL 3.7 MB. Son stage → M logits 92 KB.

### Transformer ailesi — opsiyonel (F12)

8k byte-level BPE, bağlı embedding, 12 head (3 worker'a eşit bölünür).

| Model | Konfigürasyon | Parametre (embedding dahil) |
|-------|---------------|------------------------------|
| Küçük | 4 katman, d=192 | ~3.3M |
| Orta | 6 katman, d=384 | ~14M |
| Büyük | 6 katman, d=768 | ~49M |

Modern blok (RMSNorm, RoPE, SwiGLU) kullanılırsa sayılar biraz oynar, ~50M civarında kalır.

## Veri

| Veri | Kullanım | Boyut | Not |
|------|----------|-------|-----|
| TinyStoriesV2-GPT4-train.txt (ilk ~100MB) | MLP eğitimi | ~100MB | Range ile çekilir, son yarım hikaye atılır |
| TinyStoriesV2-GPT4-valid.txt | Doğrulama (iki aile) | 22.5MB | Aynı vocab/tokenizer ile kodlanır |
| Aynı train dosyası (ilk ~500MB) | Transformer eğitimi | ~500MB | 100MB ≈ 20M token, 49M model için az |
| TinyShakespeare | Hızlı deneme, hata ayıklama | ~1MB | Opsiyonel, sadece küçük modellerde |

- Veri sadece ana düğümde gerekir (K-008).
- Hazırlama: `uv run ddt-data` (F0.4). Sonuç: train 95.4MB → 98.5M karakter, valid 22.2M karakter, vocab 90 (kapsama %99.9999). sha: train `2f82a3e9d3634763`, valid `6874bae9a4c1a4e7`.
- Tam dosyalar `~/okkes/school/dagitik/` altında mevcut (train 2.2GB, valid 22.5MB).

## Yöntemler

| Kod | Yöntem | Topoloji |
|-----|--------|----------|
| B0 | Monolit, torch autograd | — |
| B1 | Monolit, elle yazılmış kod | — |
| Y1 | Katman bazlı bölme + micro-batch pipeline | Zincir |
| Y2 | Katman içi bölme | Yıldız |

## Sabit ayarlar

| Ayar | Değer | Durum |
|------|-------|-------|
| Cihaz | CPU | Kesin |
| dtype | fp32 | Kesin |
| Thread / düğüm | 4 (baseline ile aynı) | K-031 |
| Optimizer | SGD + momentum 0.9 | K-030 |
| Batch size | 256 | K-030 |
| Micro-batch (Y1) | 4 × 64 | K-030 |
| lr | 0.03, son %50'de ×0.1 | K-043 |
| Seed | 42 | K-030 |
| Adım sayısı | Sabit; dağıtık süre bütçesine göre belirlenecek | K-038 |
| Tekrar | 3 (vakit kalırsa) | K-016 |
| Doğruluk toleransı | rtol=1e-4, atol=1e-5 | S-005 |

## B0 ölçümleri (Ökkeş'in bilgisayarı, i5-12500H, 4 thread)

lr taraması — Küçük, 5000 adım, batch 256:

| lr | val loss | ms/adım |
|----|----------|---------|
| 0.01 | 1.654 | 7.4 |
| **0.03** | **1.479** | 7.3 |
| 0.1 | 1.515 | 8.4 |

Adım süresi — ilk ölçümler (B0): Küçük 7.3 ms, Orta 53 ms, Büyük 179 ms, XL 460 ms. **Bunlar şişik**, makine o sırada meşguldü.

## B1 ölçümleri ve B0 karşılaştırması (5000 adım, lr 0.03)

| Model | B0 val | B1 val | B1 ms/adım | B1 5000 adım |
|-------|--------|--------|-----------|--------------|
| Küçük | 1.4788 | 1.4788 | 2.6 | ~13 sn |
| Orta | — | 1.3677 | 21 | ~1.8 dk |
| Büyük | — | 1.3798 | 92 | ~7.7 dk |
| XL | 1.4018 | 1.4018 | 235 | ~20 dk |

- B1 val'i B0 ile aynı (4 hane).
- Boş makinede arka arkaya 300 adım: B0 ve B1 hızı aynı (XL B0 235-273, B1 241-290 ms; Küçük B1 biraz hızlı).
- Ölçüm gürültüsü ±%20. Hız ölçümleri boş makinede, şarja takılı, tekrarlı yapılmalı (F10.6).
- Büyük'ün val'i Orta'dan kötü: 5000 adım büyük model için yetersiz olabilir.

XL, 5000 adım, lr 0.03: val 1.402 (Küçük aynı ayarla 1.479). Örnek metin hâlâ anlamsız; anlamlı çıktı için daha uzun eğitim gerekir.

Komut: `uv run ddt-train --method b0 --model <model> --steps <n> --lr 0.03`

## Gece ölçümü (2026-11-29 01:00-05:08, boş makine, `runs/night/20261129-0100`)

Tam eğitim, 5000 adım, 4 thread:

| Model | B0 val | B1 val | B0 ms/adım | B1 ms/adım |
|-------|--------|--------|-----------|-----------|
| Küçük | 1.4788 | 1.4788 | 2.9 | 2.5 |
| Orta | 1.3677 | 1.3677 | 20.4 | 20.3 |
| Büyük | 1.3798 | 1.3798 | 95.7 | 90.0 |
| XL | 1.4018 | 1.4018 | 251 | 254 |

Pass ölçümü (`ddt-bench model`, 1000 tekrar, 4 thread, ms ortalama): Küçük B0 3.7 / B1 2.7-3.4, Orta 20, Büyük 84, XL 245-252. Sapma ~%1.

Sonuçlar:
- **Sayılar sağlam.** 4 thread'de sapma ~%1; başta (A) ve sonda (B) aynı, ısınma etkisi yok. P-çekirdeğe sabitleme (pinned) fark etmedi. Önceki ±%20 gürültü meşgul makinedendi.
- B0 ve B1 Orta ve üstünde aynı hız. Hız referansı B1.
- **Thread artırmak kazandırmıyor.** 8 thread 4'ten %25-30 yavaş, 16 thread kararsız (Büyük'te 3 kat yavaş, p95 2 katı). Sebep: i5-12500H'de 4 P + 8 E çekirdek; iş eşit bölününce yavaş E-çekirdekler bekletiyor. Yani tek makinede "daha fazla thread" yolu kapalı; dağıtmak gerçek hesap ekliyor (K-045'teki m16 üst sınırı bu CPU'da anlamsız).
- Katman bölme hesabı doğrusal ya da biraz üstü: /4 bölünce 4.2-4.8 kat hızlı (cache etkisi).

Katman çifti (H×H kolon + H×H satır, batch 256, 4 thread), ölçülen m ve tahmini n (4 düğüm, yıldız, ağ süresi teorik, HTTP yükü yok):

| H | m (ms) | düğüm hesabı (ms) | n 2.5G çift yönlü | n 2.5G sıralı | n 1G |
|---|--------|------------------|-------------------|---------------|------|
| 1024 | 10 | 1.9 | 23 | 45 | 56 |
| 2048 | 31 | 7.4 | 50 | 93 | 115 |
| 3584 | 109 | 23 | 98 | 173 | 211 |
| 4096 | 138 | 30 | 115 | 201 | 245 |
| 6144 | 304 | 73 | 201 | 330 | 396 |
| 8192 | 543 | 129 | 300 | 471 | 559 |

- "Sıralı": ana düğüm önce x'i gönderir, worker'lar hesaplar, sonra kısmi toplamlar gelir; gönderme ve alma ayrı zamanlarda. Tek batch'li Y2 budur (gerçekçi olan).
- "Çift yönlü": gönderme ve alma aynı anda (port full-duplex). Y2'de bu ancak micro-batch pipeline ile olur (S-003): micro 2'nin x'i giderken micro 1'in sonucu gelir.
- Y1 karşılaştırması (4 × 8192 katman, 4 düğüm, tahmin): monolit ~1090 ms; Y1 pipeline'sız ~1260 (yavaş, aynı anda tek düğüm çalışır); Y1 4 micro-batch ~520 (balon %43, iletişim küçük: sınır başına 8.4MB/4); Y2 yıldız 600-940. Dengeli stage'lerde Y1 pipeline Y2 yıldızdan iyi olabilir. Riskler: küçük micro-batch'te matmul verimi düşer, gerçek modellerde stage'ler dengesiz (ilk katman 2048→H, son H→90).

→ Tahmini crossover (yıldız): 2.5G'de H≈3500 (en iyi durum) ile H≈8000 (sıralı gönderim) arası. 1G'de H=8192'de bile başa baş. İnternette (tailnet WAN) yok. Ring all-reduce (S-022) eşiği aşağı çeker. Gerçek n, F7 + LAN ile ölçülecek.

## Gece ölçümü b512 (2026-12-04 01:00-03:33, boş makine, `runs/night/20261204-0100-b512`)

Script `scripts/night_b512.sh`, commit 02155b7. Batch 512, 4 thread.

lr taraması (B1, 5000 adım, val): Küçük 0.03 1.397 · 0.06 1.351 · 0.1 1.352. Orta 0.03 1.299 · 0.06 1.165 · 0.1 1.142. Seçilen 0.1 (taramanın üst ucu, daha büyüğü denenmedi).

Tam eğitim (5000 adım, lr 0.1), b256 (lr 0.03) ile:

| Model | B0 val | B1 val | B1 ms/adım b512 | B1 ms/adım b256 | Örnek başı kazanç |
|-------|--------|--------|----------------|----------------|-------------------|
| Küçük | 1.3524 | 1.3524 | 5.0 | 2.5 | yok |
| Orta | 1.1424 | 1.1424 | 39.7 | 20.3 | ~%2 |
| Büyük | 1.1309 | 1.1335 | 174 | 90 | ~%3 |
| XL | 1.1597 | 1.1519 | 451 | 254 | ~%11 |

Pass ölçümü (`ddt-bench model --batch 512`, 500 tekrar, ms): Küçük 6.2-6.4, Orta 39, Büyük 160-168, XL 441-442. XL'de 256'nın iki katından ~%10-12 hızlı.

Y1 tek makine (y1sim, 3 düğüm, micro 4, 300 adım, lr 0.1), ms/adım:

| Model | 4×64 (b256) | 4×128 (b512) | Örnek başı | y1sim/B1 (b512) |
|-------|-------------|--------------|-----------|-----------------|
| Orta | 35.3 | 49.5 | 0.70× | 1.25 |
| Büyük | 155.5 | 205.4 | 0.66× | 1.18 |
| XL | 468.5 | 570.4 | 0.61× | 1.27 |

Sonuçlar:
- Hız kazancı küçük modellerde yok denecek kadar az, XL'de ~%11. Asıl kazanç Y1'de: micro-batch 128, 64'ten örnek başı %30-39 ucuz; y1sim'in B1'e göre fazlası ~%35'ten %18-27'ye iner.
- Val loss b512'de çok daha iyi (Orta 1.37 → 1.14) ama karşılaştırma adil değil: aynı adımda 2× veri ve lr 0.03 → 0.1.
- b512'de Büyük ve XL'de B0 ile B1 val'i küçük farkla ayrıştı (b256'da aynıydı).
- **y1sim XL b256 lr 0.1'de patladı** (val 96.97, train 353). b256'nın lr'si 0.03, bu koşu geçersiz; ama lr 0.1 Y1 XL'de sınırda olabilir.

## XL dağıtık süre tahmini (2026-11-28, ölçülmedi — F1.8 ile doğrulanacak)

Varsayım: XL, batch 256, fp32, 4 düğüm (3 worker + ana düğüm), monolit ~0.5 sn/adım. **Güncel: boş makinede monolit ~0.24 sn/adım, tablo buna göre iyimser.** 2.5G LAN'da Y2 yıldız ~0.25-0.4 (başa baş/kötü), ring all-reduce ile ~0.14 (S-022).

Adım başı aktarım:
- Y2: ana düğüm ~39 MB gönderir + ~39 MB alır (2 katman çifti, ileri + geri).
- Y1: her stage sınırında 3.7 MB ileri + 3.7 MB geri.

| Senaryo | Y2 sn/adım | Y2 5000 adım | Y1 sn/adım | Y1 5000 adım |
|---------|-----------|--------------|-----------|--------------|
| Ev interneti 20 Mbps upload | ~16 | ~22 saat | ~6 | ~8 saat |
| Ev interneti 100 Mbps upload | ~3 | ~4.5 saat | ~2 | ~3 saat |
| Kablolu LAN 1 Gbps | ~0.45 | ~40 dk | ~0.6 | ~50 dk |
| Monolit | ~0.5 | ~40 dk | | |

Çıkarımlar:
- Hesap 4'e bölününce ~0.13 sn/adım; internette ağ süresi bunun 10-100 katı.
- Batch boyutu oranı değiştirmez (hesap ve iletişim ikisi de batch ile doğrusal).
- Y2'de iletişim/hesap oranı ∝ düğüm sayısı / gizli boyut. Geniş model + hızlı ağ Y2 lehine.
- Y2 ancak ~1 Gbps LAN'da monolitle başa baş. Crossover'ı göstermek için LAN testi gerekebilir (S-020).

## LAN tahmini (2026-12-02, ölçülmedi — iperf3 ve F6/F7 ile doğrulanacak)

Analitik model: B1 ölçümü + F3 planı. Faz süresi = en yavaş düğümün gönder/al süresi + faz başı 2 ms (HTTP/serileştirme tahmini). Link: 1G = 117 MB/s, 2.5G = 294 MB/s. CPU'lar ana düğüm kadar hızlı varsayıldı. Sayı = monolite göre hız (>1 kazanç).

| Kurulum | Büyük Y1 | Büyük Y2 star / a2a | XL Y1 | XL Y2 star / a2a |
|---------|----------|---------------------|-------|------------------|
| N=2, M 2.5G + W 2.5G | 1.32 | 0.76 / 0.82 | 1.37 | 1.09 / 1.19 |
| N=2, M 2.5G + W 1G | 1.10 | 0.44 / 0.51 | 1.30 | 0.69 / 0.82 |
| N=3, M 2.5G + 1G + (1G veya 2.5G) | 0.95 | 0.47 / 0.52 | 1.32 | 0.78 / 0.88 |
| N=3, hepsi 2.5G | 1.19 | 0.56 / 0.79 | 1.48 | 0.91 / 1.28 |

- Orta ve Küçük hiçbir kurulumda geçmez.
- Bir düğüm 1G ise her fazı o belirler. 3. bilgisayar 2.5G olsa da 1G düğüm varken N=3 sonucu değişmez.
- Y2'de her worker x'in tamamını alır; parçayı küçültmek 1G darboğazını çözmez.
- Y2'de crossover için düğümlerin hepsi 2.5G olmalı; a2a bu durumda yıldızdan belirgin iyi.

## Sıkıştırma ölçümü (F8.2, 2026-12-03, Ökkeş'in bilgisayarı, ağsız)

`uv run ddt-bench compress --models kucuk,orta,buyuk,xl --reps 20 --out runs/bench/compress.jsonl`. 5000 adım eğitilmiş ağırlıklar, valid verisi, batch 256. Kayıpsız (F8.1, `net/compress.py`).

Sıkıştırma oranı (zstd clevel 1 + byte shuffle; zstd3, bitshuffle, lz4 daha kötü veya daha yavaş):

| Tensör | Nerede gider | Oran |
|--------|--------------|------|
| Aktivasyon (tanh çıktısı) | Y1 ileri, Y2 yayın x | 1.18-1.23 |
| Gradyan | Y1 geri, Y2 kısmi dx_i | 1.16-1.18 |
| Kısmi z | Y2 toplama | 1.18 |
| Logits | Son stage → M | 1.22 |
| **Embedding çıktısı** | Y2 ilk çiftin yayın x'i | **12.9** |

XL, 3.67 MB tensör, p50: sıkıştırma 3.9 ms (1 thread) / 1.4 ms (4 thread), açma 0.8 / 0.25 ms.

Eşik: link bu hızdan yavaşsa sıkıştırma kazandırır (kazanılan bayt / (sıkıştırma + açma süresi)):

| | 1 thread | 4 thread |
|-|----------|----------|
| Aktivasyon, gradyan | ~120 MB/s | ~350 MB/s |
| Embedding çıktısı | ~950 MB/s | ~2700 MB/s |

Tahmini etki (ölçülmedi, iperf3 + F6/F7 ile doğrulanacak):
- **Tailnet / internet (≤ ~20 MB/s):** aktarım süresi ~%15 kısalır. Sıkıştırma süresi önemsiz.
- **1G LAN (117 MB/s):** aktivasyon/gradyanda başa baş, kazanç yok.
- **2.5G LAN (294 MB/s):** 1 thread'de %20 kayıp; 4 thread'de başa baş ama hesap thread'leriyle yarışır.
- **Embedding çıktısı her ağda kazandırır.** Y2 XL'de adım başı ~6 MB yayının ~5.8 MB'ı kalkar: 2.5G'de ~20 ms, 1G'de ~50 ms/adım. Y1'de embedding gönderilmez (stage 0 ana düğümde).
- Öneri (F8.3'e girdi): embedding çıktısı her zaman sıkıştırılır; diğerleri link < ~100 MB/s ise. Karar iperf3'ten sonra.

## Y2 yıldız checkpoint ölçümü (2026-12-09)

Ana düğüm ve bir worker aynı Fedora makinesinde localhost HTTP üzerinden
çalıştı. Düğüm başına 2 Torch thread, batch 32 ve seed 42 kullanıldı.
Sentetik batch'lerle iki ısınma adımından sonra beş örneğin medyanı alındı.
Adım süresi checkpoint hariç. Checkpoint süresi worker ağırlığı ve momentum
çekmeyi, birleştirmeyi ve `fsync` dahil atomik disk kaydını içerir.

| Model | Eğitim adımı (ms) | Checkpoint (ms) | Checkpoint dosyası (MB, ondalık) |
|-------|-------------------|-----------------|----------------------------------|
| Küçük | 11,83 | 18,68 | 8,82 |
| Orta | 32,55 | 161,01 | 68,70 |
| Büyük | 61,43 | 484,79 | 271,58 |

Büyük modelde bir checkpoint yaklaşık sekiz eğitim adımı sürdü. Ölçüm,
tam ağırlıkların her adımda çekilmesini gerektirmeyen başlangıç önerisini
destekliyor (S-002, S-015). Pipeline karşılaştırması ve tailnet ölçümü bu
deneyin kapsamında değildi.

## LAN deneyi (2026-12-10, 4 makine, K-061)

Ağ (`runs/lan/20261210-115706`): Ökkeş ↔ Çağatay 1G (115-118 MB/s). Fedora ve Mac USB adaptör 100M (11.7 MB/s). 2.5G çift yok. Matris `experiments/matrix.toml`. Batch 256, lr 0.03, 4 thread, micro 4.

1000 adım (`runs/matrix`, 22 koşu, analiz `runs/matrix/analysis/`), ms/adım (B1'e göre kaç kat yavaş):

| Model | B0 | B1 | Y1 N=2 | Y2 N=2 | Y1 N=3 / N=4 | Y2 N=3 / N=4 |
|-------|----|----|--------|--------|--------------|--------------|
| Küçük | 3.4 | 2.7 | 19.2 (7.0×) | 8.0 (2.9×) | — | 29.0 / 30.6 (11×) |
| Orta | 21.1 | 20.0 | 47.2 (2.4×) | 61.6 (3.1×) | 300 / 305 (15×) | 408 / 410 (20×) |
| Büyük | 81.9 | 81.3 | 108.5 (1.33×) | 164 (2.0×) | — | — |
| XL | 234.5 | 230.6 | 284.8 (1.23×) | 327.9 (1.42×) | — | — |

- Val loss tüm koşularda B0 ile 5 hane aynı (Küçük 1.9309, Orta 1.9827, Büyük 2.0158, XL 2.0117).
- Micro 2 (`runs/micro`, 1000 adım): Y1 XL 252 ms (1.09×), Büyük 104 ms (1.28×). Worker hesabı XL 205 → 130 ms (micro maliyeti kalkar), boşta 52 → 93 ms (balon büyür).
- Y1 yük (micro 4): N=2 stage boşta 42-53 ms. N=3-4 (100M) hesap 7-24 ms, boşta 300-900 ms.

5000 adım (`runs/full5k`, 16 koşu: B0, B1, Y1/Y2 N=2), ms/adım ve val:

| Model | B0 | B1 | Y1 N=2 | Y2 N=2 | Val (hepsi) |
|-------|----|----|--------|--------|-------------|
| Küçük | 3.0 | 2.5 | 19.1 | 8.4 | 1.4788 |
| Orta | 20.9 | 21.5 | 48.7 | 59.9 | 1.3677 |
| Büyük | 80.8 | 82.3 | 112.9 | 168.5 | 1.3798 |
| XL | 229.6 | 231.0 | 307.6 | 340.7 | 1.4018 |

Val gece ölçümüyle (2026-11-29) birebir aynı.

Sonuçlar:
- Doğruluk: Y1 ve Y2 ayrı makinelerde de B0 ile aynı.
- Model büyüdükçe dağıtık B1'e yaklaşıyor (Küçük 7× → XL 1.09×). 2 makine, 1G'de crossover XL'in hemen üstünde.
- Y1'deki kayıp ağdan değil: micro 64 pahalı (D-13) ve 2 stage'de balon. Y2 her modelde Y1'den yavaş.
- 100M düğüm her şeyi belirliyor, düğüm eklemek kazandırmıyor (D-25).
- Yapılmadı: tekrar (± yok), sıkıştırma, 2.5G, süre dağılımı ve aktarılan bayt (JSONL log eğitime bağlı değil), Fedora/Mac CPU ölçümü.
- Not: Çağatay'ın laptop'u güç tasarrufu modunda Y1 XL'de stage hesabı 2× yavaştı (545 → 170 ms). Ölçümden önce şarj + performans modu şart.

## Deney matrisi

Doğruluk testi her kombinasyon için hız ölçümünden önce geçmeli (K-012).

| Model | B0 | B1 | Y1 düğüm sayıları | Y2 düğüm sayıları |
|-------|----|----|-------------------|-------------------|
| Küçük | ✓ | ✓ | 2 | 2, 3, 4 |
| Orta | ✓ | ✓ | 2, 3, 4 | 2, 3, 4 |
| Büyük | ✓ | ✓ | 2, 3, 4 | 2, 3, 4 |
| XL | ✓ | ✓ | 2, 3, 4 | 2, 3, 4 |

Ek boyutlar: sıkıştırma açık/kapalı (F8 sonucuna göre), ağ (tailnet / kablosuz LAN, opsiyonel).

Zorunlu koşu sayısı (tekrar hariç): 4 model, B1 + Y1 + Y2 kombinasyonları = 4 + 10 + 12 = **26 koşu**.

## Metrikler

| Metrik | Kaynak |
|--------|--------|
| Toplam eğitim süresi | Ana düğüm |
| Adım başı süre (ortalama, p50, p95) | Ana düğüm |
| Süre dağılımı: hesap / serileştirme / sıkıştırma / iletişim / bekleme | Tüm düğüm logları (`08` log şeması) |
| Aktarılan bayt (adım başı, toplam), sıkıştırma oranı | Tüm düğümler |
| Train/val loss eğrisi | Ana düğüm |
| B0'a göre maksimum fark (loss, ağırlık) | Doğruluk testi |
| CPU kullanımı | Tüm düğümler (opsiyonel) |
| Ağ durumu: düğüm çiftleri arası RTT, bant genişliği | Run başında F1.8 |
| Donanım: `/info` çıktısı | Run başında |

## Raporda gösterilecekler

1. Doğruluk: Y1 ve Y2 loss eğrileri B0 ile üst üste.
2. Model × yöntem toplam süre karşılaştırması.
3. Yöntem başına süre dağılımı (stacked bar), darboğazlar.
4. Düğüm sayısı etkisi.
5. Model boyutu ile iletişim/hesap oranı (crossover, hedef 4).
6. Resilience senaryolarının sonucu ve kurtarma süresi.
7. Sınırlamalar: farklı CPU'lar, farklı ağlar, internet gecikmesi.
