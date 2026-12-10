# 10 — Doğrulanacaklar

Şimdiye kadar varsayılan, hesaplanan veya tek makinede simüle edilen şeyler. Bilgisayarlar bir araya gelince test edilir.

- Doğrulanınca: "Sonuç" sütununa ölçülen değer ve tarih yazılır, ilgili `09`/`06`/`07` satırı güncellenir.
- Yeni varsayım çıkınca sıradaki `D-xx` numarasıyla eklenir.
- Kaynak: varsayımın yazıldığı yer.

## Önce: kurulum (bunlar tutmazsa diğer testler anlamsız)

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-01 | Worker'lar birbirine doğrudan erişebilir (firewall, tailnet ACL). Y1 zinciri buna dayanır | K-049 | Her worker'dan diğerine `curl http://<ip>:8000/ping` | 2026-12-07, 2 düğüm (Ökkeş-Çağatay) LAN: iki yön erişim var. Ökkeş'te firewalld `public` zone 8000'i kesiyordu, `enp3s0` → `trusted` ile çözüldü. Worker-worker 3+ düğümle kalan · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): 4 düğüm her yönde erişiyor, HTTP RTT 0.9-2.9 ms. |
| D-02 | Tüm makineler little-endian (x86, Apple Silicon) | `net/serialize.py` | `/info` veya `python -c "import sys; print(sys.byteorder)"` | 2026-12-07: Ökkeş, Çağatay ✓. Rabia, Selin kalan · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): 4 makine ✓ (Mac M1 dahil). |
| D-03 | Herkes aynı Python/torch sürümü (`uv.lock`) | K-018 | `/info` | 2026-12-07: torch 2.15.0+cpu, uv.lock aynı. Python yama farkı: Ökkeş 3.11.2, Çağatay 3.11.9 · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): Python 3.11.2/3.11.9, torch 2.15.0 (Mac arm build, +cpu yok), uv.lock aynı. Commit farklı çıktı (herkes main'e geçmeli). |
| D-04 | Ağ kartları: Ökkeş 2.5G (RTL8125), biri 1G, üçüncüsü bilinmiyor | S-007 | `ethtool <arayüz>` / sistem bilgisi | 2026-12-07: Ökkeş 2500, Çağatay 1000 Mb/s. Rabia, Selin kalan · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): Fedora ve Mac'te ethernet yok, USB adaptör 100 Mb/s. Hiçbir çift 2.5G değil. |

## Ağ

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-05 | Etkin bant genişliği 1G = 117 MB/s, 2.5G = 294 MB/s | `09` LAN tahmini | `iperf3` her düğüm çifti, iki yön (F1.8) | 2026-12-07, `ddt-lan` ham TCP: Ökkeş↔Çağatay (1G) iki yön 117 MB/s ✓. 2.5G çift kalan · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): 1G çift 117-118 MB/s ✓. 100M düğümlerle her çift 12 MB/s. 2.5G çift yok. |
| D-06 | Tailnet RTT: Rabia 126 ms (Wi-Fi, tek ölçüm) | `08` düğüm tablosu | `ping`, `iperf3`; kablolu ve Wi-Fi ayrı | |
| D-07 | 2.5G port full-duplex: aynı anda gönderme + alma tam hız | `09` crossover tablosu | `iperf3 --bidir` | 2026-12-07: 1G çiftte aynı anda 117 / 112 MB/s (full-duplex ✓). 2.5G portun birden çok 1G düğümle aynı anda dolması (yıldız) 3+ düğümle kalan · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): 100M çiftler 10-11 MB/s iki yön. Yıldız (Ökkeş aynı anda 3 worker): gönder 58 toplam (Çağatay 34), al 141, ikisi 202 MB/s. |
| D-08 | Faz başı ~2 ms HTTP + serileştirme yükü | `09` LAN tahmini | Log: `send` − `X-Compute-Ns` − (de)serileştirme | |
| D-09 | HTTP sabit yük ~0.4 ms/istek + ~0.7 ms/MB kopya; ham TCP bunu ~%90 azaltır (XL Y2'de ~%8-12 adım kazancı) | localhost ölçümü, 2026-12-03 | Aynı benchmark LAN'da iki makine arası | 2026-12-07, 1G LAN: sabit yük (64 KB) 1.1-1.3 ms/istek, HTTP verim 106-114 MB/s (ham TCP 117'nin %90-97'si). 16 MB: HTTP 147-157 ms, ham ~143 ms. HTTP RTT 0.5 ms (Çağatay→Ökkeş), 2.1 ms (ters yön) · 2026-12-10, 4 düğüm (`runs/lan/20261210-115706`): 100M'de sabit yük 6.3-7.6 ms/istek, HTTP verim 11.6-11.7 MB/s (ham 12). |

## Hesap / CPU

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-10 | Diğer CPU'lar ana düğüm kadar hızlı | `09` LAN tahmini | Her makinede `ddt-bench model` ve `layer`; gflops → F4.5 profil | 2026-12-07, `scripts/quick_bench.sh` (100 tekrar): Çağatay (i7-13620H) t=4'te katman bazında eşit (p50 oranı 0.98), model pass %9-14 hızlı. Rabia, Selin kalan |
| D-11 | 4 thread her makinede en iyi veya yakın (i5'te 8+ thread E-çekirdek yüzünden yavaş) | K-031, `09` gece ölçümü | Her makinede `ddt-bench layer --threads 2,4,8` | 2026-12-07: Ökkeş, Çağatay ✓ t=4 en iyi. Çağatay'da t=8 daha kötü (katman toplamı 2.0×, model pass %30-50 yavaş). Rabia, Selin kalan |
| D-12 | B1 adım süreleri (Küçük 2.5, Orta 20, Büyük 90, XL 254 ms) sadece Ökkeş'in makinesinde | `09` | Her makinede B1 300 adım (CPU farkı raporu, K-003) | 2026-12-07, B1 300 adım lr 0.03, ms/adım Ökkeş / Çağatay: Küçük 2.77 / 3.01, Orta 20.75 / 19.99, Büyük 86.83 / 103.06, XL 238.91 / 253.09. Val iki makinede 4 hanede aynı. Çağatay'da Büyük +%19 (laptop ısınma/güç olabilir, tekrar) |
| D-13 | Micro-batch 64, 256'ya göre örnek başı 1.36-1.64× pahalı | S-027 | Dağıtık Y1 `load.jsonl` stage `compute_ms` | y1sim (2026-12-04): 4×64, 4×128'e göre örnek başı 1.43-1.64× pahalı. Dağıtık kalan · 2026-12-10 LAN: ✓. Y1 XL N=2 Çağatay stage (işin %56'sı) micro 4 (64) 205 ms, micro 2 (128) 130 ms = B1'deki payı |
| D-14 | Y1 stage dengesi FLOP oranıyla tutuyor (K-047 tablosu) | `09` bölme planı | Y1 koşusunda stage başı `compute_ms` | 2026-12-10 LAN: kısmen ✓. Micro 2'de worker stage hesabı FLOP payıyla tutuyor (XL 130 ms ≈ 0.56 × 231). Ana düğüm stage'i loglanmıyor |
| D-15 | Batch 512 %4-7 hızlı (tek makine) | S-027 | Gece ölçümü + dağıtık Y1/Y2 | Gece (2026-12-04): kısmen. Küçük/Orta/Büyük %0-3, XL ~%11. Dağıtık kalan |

## Y1 (F6, sadece localhost'ta test edildi)

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-16 | Pipeline örtüşüyor; durmayan akışta (K-051) backward forward bitmeden başlıyor | `tests/test_y1.py` (yapay gecikme) | 2-4 makine, `load.jsonl` `idle_ms` | 2026-12-10 LAN: N=2 1G'de stage boşta 42-53 ms/adım (micro 4), micro 2'de XL 93 ms. 100M'de boşta hesabın 25-40 katı |
| D-17 | 4 stage, 4 micro'da balon payı ~%43 (GPipe teorisi). K-051 ile daha az olmalı | `09` | Stage `idle_ms` / adım süresi | |
| D-18 | Kuyruk adım başı en fazla 2×micro (8), XL'de ~30 MB | K-050 | `max_queue` | 2026-12-10 LAN: ✓ en büyük kuyruk 3 (N=2), 2 (N=3-4) |
| D-19 | 4 model × 2-4 düğüm sonucu B0 ile toleransta (localhost) | F6.4 | Aynı test gerçek makinelerde | 2026-12-10 LAN: ✓ 4 model × N=2-4 (Büyük/XL N=2), 1000 ve 5000 adım, val B0 ile 5 hane aynı |
| D-20 | Faz başına 30 sn HTTP zaman aşımı ve bağlantı kurulamıyorsa 1 yeniden deneme yeterli (tailnet dahil) | K-060 | Worker kill, ağ kesme, yavaş link ve yanıt kaybı | |
| D-21 | Localhost testlerinde tüm düğümler aynı süreçte, thread'leri paylaşıyor; süreler anlamsız | F6 | Ayrı makinelerde aynı koşu | 2026-12-10 LAN: ayrı makinelerde ölçüldü, `09` LAN deneyi |
| D-22 | Y1 tahminleri: XL 2.5G N=3 ~1.3-1.5× monolitten hızlı | `09` LAN tahmini | Y1 XL koşusu | 2026-12-10 LAN: ✗ 2.5G çift yok. 1G N=2'de XL Y1 B1'den 1.23× yavaş (micro 2: 1.09×), tahmin 1.30× hızlı. Sebep micro-batch maliyeti ve balon, ağ değil |
| D-31 | Yerel güncelleme (K-054) `/step` turunu kaldırır: LAN'da ~0.2 ms + güncelleme, tailnet'te ~126 ms/adım kazanç | K-054 | Y1 adım süresi, `update_ns` | |

## Y2 (F7 yok, sadece simülasyon ve TestClient)

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-23 | XL Y2 yıldız: ana düğüm adım başı ~39 MB gönder + ~39 MB al | `09` | Log: aktarılan bayt | |
| D-24 | Y2 yıldız 2.5G'de ~0.25-0.4 sn/adım, a2a ~0.14 | `09`, S-022 | F7 koşusu | |
| D-25 | Y2 crossover ancak tüm düğümler 2.5G ise; 1G düğüm varken N=3 değişmez | `09` LAN tahmini | Karışık 1G/2.5G kurulumlarda Y2 | 2026-12-10 LAN: ✓ 100M düğüm her fazı belirliyor. Orta N=3 ve N=4 aynı (Y1 300/305, Y2 408/410 ms), N=2 1G'de 47/62 |
| D-26 | Crossover eşiği 2.5G'de H≈3500-8000 | `09`, F10.6 | Dağıtık n ölçümü | |
| D-27 | XL-geniş (aynı parametre, az katman) iletişimi düşürür | S-024 | F12.8 | |

## Sıkıştırma (F8)

| No | Varsayım | Kaynak | Nasıl test edilir | Sonuç |
|----|----------|--------|-------------------|-------|
| D-28 | Oran ~1.18, embedding çıktısı 12.9 (tek makine, eğitilmiş ağırlıklar) | `09` F8.2 | Koşu sırasında aktarılan bayt | |
| D-29 | Eşik ~120 MB/s (1 thread): tailnet'te ~%15 kazanç, 1G başa baş, 2.5G kayıp | `09` F8.2 | Sıkıştırma açık/kapalı Y1 ve Y2, her link | |
| D-30 | 4 sıkıştırma thread'i hesapla yarışmaz | `09` F8.2 | Açık/kapalı koşuda `compute_ms` | |
