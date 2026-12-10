# 05 — Görevler

- Numara: `F<faz>.<alt>`. Numaralar değişmez.
- "Eski" sütunu: Sheets'teki görev numarası.
- "Bağımlı": bu görev başlamadan bitmesi gereken görevler.
- Kişi `—` ise atanmadı.

---

## F0 — Kurulum (M0, 28-30 Kas)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F0.1 | GitHub reposunu aç, ekibi ekle, `main` için branch koruması (PR + 1 onay) | Yapılacak | Ökkeş | — | — | |
| F0.2 | `uv` projesi: Python 3.11; torch (CPU), numpy, fastapi, uvicorn, httpx, blosc2. `uv.lock` commit | Bitti | Ökkeş | F0.1 | — | torch 2.15 CPU, fastapi 0.165, blosc2 4.17 |
| F0.3 | Kod iskeleti: paket dizinleri, `--role master\|worker` giriş noktası, `.gitignore` | Bitti | Ökkeş | F0.2 | — | `ddt --role master\|worker`, `/ping` test endpoint'i |
| F0.4 | Veri hazırlama scripti: TinyStories train ilk ~100MB (son yarım hikaye atılır), valid; vocab üretimi; `.cache/` kodlama. Herkes aynı vocab'ı üretmeli | Bitti | Ökkeş | F0.3 | — | `uv run ddt-data`. 98.5M train, 22.2M valid karakter, vocab 90 |
| F0.5 | Tailscale hesabının açılması, 4 bilgisayarın tailnet'e katılması, IP/hostname listesinin `08`'e yazılması | Devam | Ökkeş | — | — | K-032. Herkes kendi cihazını ekler |
| F0.6 | LAN kurulumu ve kontrol: statik IP, sürüm/commit kontrolü, erişim, ham TCP ve HTTP ölçümü, rapor. Herkes tek komut çalıştırır | Bitti | Ökkeş | — | — | `uv run ddt-lan ip\|master\| join`, `src/ddt/lan.py`, README "LAN". Localhost'ta 3 düğümle test edildi. IP planı `08`. D-01 ile D-09 bununla ölçülür · 2026-12-10 LAN: 4 makine, `runs/lan/20261210-115706`. Fedora/Mac USB 100M (K-061) |

## F1 — İletişim altyapısı (M0)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F1.1 | FastAPI worker server iskeleti; endpoint listesinin kesinleştirilip `08`'e yazılması | Bitti | Rabia - Çağatay | F0.3 | 0 | Worker iskeleti PR #4, endpoint ve router yapısı PR #5 ile main'e alındı. |
| F1.2 | Tensör serileştirme: `encode(tensor) -> (bytes, headers)`, `decode(bytes, headers) -> tensor`. `application/octet-stream`, ham fp32. Birim test (shape, dtype, değer) | Devam | Rabia | F0.3 | — | Header'lar `08`'de. Taslak `net/serialize.py`'de (Ökkeş, F5 için, 2026-12-03). İçi geliştirilebilir, **imza sabit**: F5 kullanıyor |
| F1.3 | FastAPI'yi tailnet IP'sine bağlama; iki bilgisayar arası ilk istek-yanıt | Bitti | Rabia - Çağatay | F0.5, F1.1 | 1 | İki fiziksel cihazla tailnet bağlantısı doğrulandı (7515f14, PR #4). |
| F1.4 | Ortak HTTP client: `httpx` kalıcı bağlantı (keep-alive), timeout parametresi, istek başı süre ölçümü | Devam | Çağatay | F1.2 | — | |
| F1.5 | `GET /info`: CPU modeli, çekirdek, RAM, thread ayarı, OS, Python/torch sürümü, tailnet IP. Ana düğüm tüm worker'lardan toplayıp run loguna yazar | Bitti | Selin | F1.1, F1.3 | 2 | PR #13, #18. `worker/health.py` `GET /info` (lan.node_info + thread, tailnet IP; önbellekli). Ana düğüm: `master/registry.py` `collect_info(registry, log)` → run logunda `info` olayı. Ana düğüm döngüsünde çağrılması F6/F7 sahibinde |
| F1.6 | `GET /health` + ana düğümde periyodik health check (aralık S-010) | Bitti | Selin | F1.1, F1.3 | 2 | PR #13, #18. Worker `GET /health` (async, hesap sürerken de yanıt verir). Ana düğüm `HealthMonitor` / `start_monitor(app, interval, timeout, max_fails)`, ölüde `registry.on_dead` (F9.3). Değerler parametre, öneri S-010'da. `/ping` kaldırılmadı (F1.1 sahibinde) |
| F1.7 | Dinamik kayıt: worker açılışta ana düğüme `POST /register` yapar; ana düğüm aktif worker listesini tutar | Bitti | Selin | F1.5, F1.6 | 2 | PR #13, #18. K-013. `ddt --role worker --master URL [--advertise URL]` açılışta kaydolur, ana düğüm yoksa 2 sn'de bir dener. `Registry`: `urls()`, `wait_for(n)`, `on_join`, `on_dead`. Ana düğüm `GET /workers`. Ana düğüm CLI (`run`) henüz yok (F6/F7) |
| F1.8 | Ağ ölçüm aracı: düğüm çiftleri arası RTT ve bant genişliği (farklı boyutta tensör gönder-al). Her deneyden önce çalışır, sonucu loga yazar | Bitti | Selin | F1.4 | — | PR #14, #18. Öncelikli: ekip tailnet'e katılınca herkes ana düğüme `iperf3` ile ölçsün, sonuç `08` düğüm tablosuna. LAN ölçümü `ddt-lan` ile yapılıyor (F0.6, iperf3 gerekmez); deney öncesi otomatik ölçüm ve tailnet kısmı kalıyor. S-020 buna bağlı. 2026-12-05: `uv run ddt-net --nodes ad=URL ...` (`net/measure.py`, `net/endpoints.py`). Worker ve ana düğümde `/net/ping`, `/net/sink`, `/net/measure`; çift a→b ölçümünü a yapar. RTT, boyut başı süre, fit (sabit ms, MB/s), `net` olayı, `link_mb_s` → `NodeProfile.mb_s` (F4.5). F1.4 beklenmedi, düz `httpx`; F1.4 gelince ona geçer. Kalan: tailnet/LAN'da gerçek ölçüm, F10.1'den otomatik çağrı |

## F2 — Model ve baseline (M0)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F2.1 | MLP ailesi config'i: Küçük, Orta, Büyük, XL (`09`'daki tablo). Parametre sayıları kodla doğrulanır | Bitti | Ökkeş | F0.3 | 3 | `src/ddt/model/config.py`, `MODELS["kucuk"\|"orta"\|"buyuk"\|"xl"]` |
| F2.2 | B0: torch autograd ile monolit eğitim. `dagitik/model_train.py`'den taşınır, çok katmanlı hale getirilir | Bitti | Ökkeş | F2.1, F0.4 | 3 | `uv run ddt-train --method b0`. `ddt/train.py` ortak döngü, `model/reference.py`, `model/params.py` |
| F2.3 | Ortak log altyapısı: JSONL logger, `perf_counter_ns` zamanlayıcı, olay şeması (`08`) | Bitti | Selin | F0.3 | — | PR #12. Tüm fazlar kullanır. `src/ddt/obs.py`, `tests/test_obs.py`. Mevcut koda (train, worker) bağlanması kod sahiplerinde |
| F2.4 | Elle forward/backward: Linear, tanh, cross-entropy (softmax ile birlikte), embedding. Autograd kapalı, sadece torch tensör işlemleri. SGD güncellemesi | Bitti | Ökkeş | F2.1 | — | K-004. `src/ddt/model/ops.py` (saf fonksiyonlar, Y1/Y2 de kullanır) |
| F2.5 | B1: F2.4 ile monolit eğitim döngüsü | Bitti | Ökkeş | F2.4, F2.3 | — | `--method b1`, `model/manual.py`. 4 model 5000 adım koşuldu, val B0 ile aynı, hız B0 ile aynı (`09`). JSONL log F2.3 gelince eklenecek |
| F2.6 | Doğruluk testi: aynı seed ve batch ile B0 ve B1'in loss ve gradyanlarını adım adım karşılaştır (tolerans S-005) | Bitti | Ökkeş | F2.2, F2.5 | — | K-012, K-046. `tests/test_b1.py`: gradyanlar (test, Küçük, Orta) ve 30 adım sonrası ağırlıklar tolerans içinde |
| F2.7 | B0 Küçük ile lr taraması (0.01/0.03/0.1), loss eğrisine göre adım sayısının belirlenmesi; `09` ve K-030'un güncellenmesi | Devam | Ökkeş | F2.2 | — | lr=0.03 seçildi (K-043). Adım sayısı dağıtık ölçüme bağlı (K-038) |

## F3 — Model bölme (M1)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F3.1 | Y1 bölme: katmanları N stage'e ata (parametre/FLOP dengeli). Hangi model kaç stage'e bölünebilir tablosu | Bitti | Ökkeş | F2.1 | 4 | Küçük MLP en fazla 2 stage (K-015). `model/split.py` `plan_y1`, `Y1Stage`. K-047, tablo `09` |
| F3.2 | Y2 bölme: her Linear'ı N parçaya böl (kolon/satır bölme, `08`). Ana düğüm de bir parça alır | Bitti | Ökkeş | F2.1 | 4 | `plan_y2`, `Y2Shard`. K-048. Opsiyon `topology="a2a"` (S-022), düğüm profili (S-026) |
| F3.3 | Ağsız simülasyon: bölünmüş parçalarla tek süreçte eğitim. B0 ile doğruluk testi | Bitti | Ökkeş | F3.1, F3.2, F2.6 | 4 | Ağ hatalarını hesap hatalarından ayırır. `model/sim.py`, `--method y1sim\|y2sim --nodes N`. `tests/test_split.py`: 4 model × N=2-4 gradyan B0 ile toleransta |

## F4 — Ağırlık dağıtımı (M1)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F4.1 | `POST /setup`: worker'a rolü, stage/parça bilgisi, sonraki/önceki düğüm adresleri gönderilir | Devam | Rabia | F1.1, F3.1, F3.2 | 5 | Ayarı kaydeder. Parçayı `POST /weights` kurar. Sözleşme K-057, K-058 |
| F4.2 | `POST /weights`: ana düğüm başlangıç ağırlıklarını (veya checkpoint'i) worker'a yükler | Devam | Rabia | F1.2, F4.1 | 5 | `load_part(..., params, opt_state)` çağırır, tensörler `net/serialize.py` ile. F5/F6 gerçek koşusu bunu bekliyor. Format K-059 (`encode_params`/`decode_params`) |
| F4.3 | `GET /weights`: ana düğüm worker'dan güncel parçayı çeker | Devam | Çağatay | F4.2 | 5 | Checkpoint için. `export_part` kullanır (ağırlık + momentum, F5.5). Format K-059 |
| F4.4 | Ana düğümde checkpoint: tüm parçaları birleştirip `step` ile diske kaydet; checkpoint'ten yükleme | Devam | Çağatay | F4.3 | 5 | Y1/Y2 devamı ve aynı kurulumun yeniden kullanımı test edildi (K-057). Koşu aralığı `--checkpoint-every` ile seçilir. Ekip varsayılanı S-015. |
| F4.5 | Düğüm profili: worker `/setup`'ta kısa matmul benchmark'ı (gflops), ağ hızı F1.8'den (MB/s). Ana düğüm profillerle `plan_y1`/`plan_y2` çağırır, `order`'a göre stage/parça atar | Yapılacak | — | F4.1, F1.8 | — | S-026. Kod tarafı F3'te hazır (opsiyonel parametre) |

## F5 — Worker hesap altyapısı (M1)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F5.1 | `POST /forward`: girdi al, parçayla hesapla, aktivasyonu `(step, micro)` anahtarıyla sakla, çıktıyı döndür/ilet | Devam | Ökkeş | F3.3, F4.2 | 6 | `worker/compute.py`, test `tests/test_worker.py` (HTTP, B0 ile toleransta). `X-Mode: eval` ise aktivasyon saklanmaz. Sonraki düğüme iletme F6.1'de. Testler F4 olmadan geçiyor. Gerçek koşu F4.1, F4.2'yi bekliyor |
| F5.2 | `POST /backward`: çıktı gradyanını al, ağırlık gradyanını ve girdi gradyanını hesapla, girdi gradyanını döndür/ilet | Devam | Ökkeş | F5.1 | 6 | Y1 ilk stage: 204 |
| F5.3 | Gradyan biriktirme ve `POST /step` (veya backward sonunda) yerel SGD güncellemesi; saklanan aktivasyonları temizle | Devam | Ökkeş | F5.2 | 6 | |
| F5.4 | `torch.set_num_threads(4)`, sync `def` endpointler, hesap kilidi; hesap süresini `X-Compute-Ns` header'ında döndür | Devam | Ökkeş | F5.1, F2.3 | 6 | K-028. `X-Compute-Ns` var. Thread `cli.py`'de. JSONL log F2.3 gelince |
| F5.5 | Momentum durumunu parçayla birlikte tut; `/weights` GET/POST momentum'u da taşısın | Devam | Ökkeş | F5.3, F4.3 | 6 | K-030. `worker/part.py`: `load_part(..., opt_state)`, `export_part`. F4.2/F4.3 bunları çağırır |

## F6 — Y1: katman bazlı dağıtık eğitim (M2)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F6.1 | Zincir yönlendirme: her stage çıktısını sonraki stage'e, gradyanı önceki stage'e gönderir. İlk stage ana düğümde, son stage çıktıyı ana düğüme gönderir | Bitti | Ökkeş | F5.3 | — | K-054: yerel güncelleme, /step yok. K-049, K-050. Worker: `worker/pipeline.py` (kuyruk, hesap ve gönderme thread'i), komşular `load_part`'ta. Ana düğüm: `master/results.py`, `master/alerts.py`, `master/y1.py`. Localhost'ta çalışıyor (`LocalCluster`, `--workers local`). İki makine F4.1/F4.2'yi bekliyor · 2026-12-10 LAN: sen + Çağatay ve 4 makineyle zincir çalıştı |
| F6.2 | Naive mod (1 micro-batch) ile Küçük MLP uçtan uca eğitim | Bitti | Ökkeş | F6.1 | — | Localhost: `uv run ddt-train --method y1 --nodes 2 --micro 1`, 50 adım val B0 ile aynı (`tests/test_y1.py`). Kalan: iki makine · 2026-12-10 LAN: iki makine ✓ |
| F6.3 | Micro-batch pipeline (GPipe: tüm micro-batch'ler forward, sonra hepsi backward, gradyan biriktir, adım sonunda güncelle) | Bitti | Ökkeş | F6.2 | — | K-051: GPipe yerine durmayan akış (logits gelince hemen backward). Localhost: micro=4 B0 ile aynı. Yapay gecikmeli testte W1 ve W2 forward'ları örtüşüyor. Kalan: iki makine · 2026-12-10 LAN: iki makine ✓. Micro 2, XL'de 4'ten %12 hızlı (`09`) |
| F6.4 | Doğruluk testi: Y1 vs B0 (Küçük, Orta, Büyük, XL) | Bitti | Ökkeş | F6.3 | 7 | Localhost: Küçük, Orta, Büyük, XL × 2-4 düğüm B0 ile toleransta. Kalan: iki makine · 2026-12-10 LAN: 4 model, N=2-4, 1000 ve 5000 adım, val B0 ile 5 hane aynı |
| F6.5 | Y1 yük raporu: 202'deki `X-Queue`, `/step` yanıtındaki hesap/bekleme süresi ve en büyük kuyruk loglanır (`summary.json`, F2.3 gelince JSONL) | Devam | Ökkeş | F6.1 | — | K-050, K-054. Worker `GET /stats`. `runs/<run>/load.jsonl`, `summary.json` → `load` (stage başı hesap/bekleme ms, en büyük kuyruk). JSONL F2.3 gelince |

## F7 — Y2: katman içi dağıtık eğitim (M2)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F7.1 | Yıldız akışı: ana düğüm girdiyi worker'lara dağıtır (scatter), çıktıları toplar (gather). Ana düğüm kendi parçasını paralel hesaplar | Bitti | Rabia - Çağatay | F5.3 | — | Worker tarafı hazır (F5): `/forward`, `/backward`, `X-Pair` header'ı. Referans akış `model/sim.py` `Y2Sim`. İlk çiftte embedding çıktısı değil token gider, embedding worker'da (K-056) · 2026-12-10 LAN: gerçek makinelerde çalıştı |
| F7.2 | Küçük MLP uçtan uca eğitim | Bitti | Rabia - Çağatay | F7.1 | — | 2026-12-10 LAN ✓ |
| F7.3 | Ağırlık senkron sıklığı ve Y2'de pipeline kullanılıp kullanılmayacağına karar | Devam | Ökkeş - Rabia - Çağatay | F7.2 | — | Yıldız akışında localhost checkpoint maliyeti ölçüldü (09). S-002 ve S-003 ekip kararı bekliyor. |
| F7.4 | Doğruluk testi: Y2 vs B0 (Küçük, Orta, Büyük, XL) | Bitti | Rabia - Çağatay | F7.2 | 7 | 2026-12-10 LAN: 4 model, N=2-4, 1000 ve 5000 adım, val B0 ile 5 hane aynı |

## F8 — Sıkıştırma (M2)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F8.1 | blosc2 + zstd + byte shuffle ile encode/decode; `X-Compression` header'ı | Devam | Ökkeş | F1.2 | — | `net/compress.py` (zstd/lz4, shuffle/bitshuffle, kayıpsız). `encode(t, compression)`, `X-Compression`. Varsayılan kapalı (`serialize.COMPRESSION`). Test: B0 ile aynı |
| F8.2 | Ölçüm: gerçek aktivasyon/gradyan tensörlerinde sıkıştırma oranı ve süre. Tailnet'te kazanç var mı | Devam | Ökkeş | F8.1, F1.8 | — | Ağsız kısım bitti: `ddt-bench compress`, sonuç `09`. Oran ~1.18, embedding çıktısı 12.9. Kalan: gerçek link hızı (F1.8) ile kazanç |
| F8.3 | Karar: açık/kapalı/eşik boyutu. `06`'ya yaz | Devam | Ökkeş | F8.2 | — | K-052: sadece embedding çıktısı. iperf3 sonrası tailnet için gözden geçirilebilir |

## F9 — Resilience (M3)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F9.1 | Timeout ve retry politikası: yanıt gelmezse kaç kez, ne kadar beklenir | Devam | Çağatay | F6.2, F7.2 | 9 | K-060 Y1/Y2 eğitim isteklerinde uygulandı. Bağlantı hatasında tek retry, aktarım hatası ve HTTP yanıtında retry yapılmaması test edildi. Tailnet doğrulaması D-20. |
| F9.2 | İdempotency: her istekte `X-Step`, `X-Micro`, `X-Run`. Aynı istek iki kez gelirse tekrar hesaplanmaz/uygulanmaz | Devam | Çağatay | F9.1 | 9 | Worker aynı kimlikli hesap isteklerinde yanıtı yeniden kullanır. Eşzamanlı tekrar, eski adım ve Y1/Y2 B0 sonuçları test edildi. Retry politikası F9.1. |
| F9.3 | Worker kopması: ana düğüm fark eder (health/timeout), eğitimi durdurur, parçayı başka worker'a son checkpoint'ten yükler (reassign), o step'ten devam eder | İncelemede | Selin | F9.1, F4.4, F1.7 | 9 | PR #19. `--recover N`: `Aborted`/HTTP hatasında aktif worker'lar `/health` ile yoklanır, ölü olan yedekle değişir (sıra korunur), son checkpoint'ten (yoksa baştan) devam. Y1'de health monitor ölü worker'ı görünce adım timeout beklemeden durur. `src/ddt/master/recovery.py`, `train.py`. Geçmiş `summary.json` `recovery`, olaylar `logs/<koşu>/master.jsonl` (`retry`, `reassign`) |
| F9.4 | Join: yeni worker `/register` ile katılır, yedek listesine alınır. Bir worker koparsa onun yerine geçer | İncelemede | Selin | F9.3 | 9 | PR #19. K-034. Yeniden bölme yok. Yedek: `--spares` ve kurtarma açıkken ana düğüm sunucusuna `/register` ile katılan sağlıklı worker'lar. Yedek yoksa ölünün geri gelmesi `--recover-wait` sn beklenir |
| F9.5 | Ana düğüm çökmesi: worker'lar ana düğümü kaybedince işi durdurur ve bekler. Ana düğüm açılınca checkpoint'ten devam eder | İncelemede | Selin | F4.4 | 9 | PR #19. K-014. Worker (`--master` ile açıldıysa) ana düğüm `/health`'ini 2 sn'de bir yoklar, 3 kaçırmada Y1 kuyruğunu durdurur, bekler (`/health` → `master_lost`). Ana düğüm dönünce (veya `boot` değişince) yeniden kaydolur. Ana düğüm aynı komutla `--resume auto` → son checkpoint, yoksa baştan |
| F9.6 | Kesinti simülasyonu: worker kill, ağ gecikmesi/paket kaybı, ana düğüm restart. Her senaryoda son model B0 ile toleransta aynı olmalı | Devam | Selin - Çağatay | F9.3, F9.4, F9.5 | 9 | Y1/Y2 worker veya ana düğüm süreci kaybı, simüle bağlantı hatası ve localhost TCP yanıt kopması sonrası elle checkpoint kurtarma B0 ile doğrulandı. Otomatik kurtarma ile (PR #19, Selin): worker kill + yedek (sabit / `/register`), bağlantı kesintisi, kaybolan yanıt, 10 ms gecikme, ana düğüm çökmesi + `--resume auto`; Y1/Y2 localhost'ta B0 ile aynı. Tailnet denemesi açık. |

## F10 — Deneyler (M4)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F10.1 | Deney koşturucu: config (model, yöntem, düğüm sayısı, sıkıştırma) → çalıştır → logları topla. Run başında `/info` ve ağ ölçümü | Bitti | Selin | F2.3, F1.8 | — | PR #15. `uv run ddt-exp <config.toml> \| --preset matrix` (`src/ddt/experiments.py`, örnek `experiments/matrix.toml` = `09` matrisi, 26 koşu). Koşular `train.run` ile sırayla → `runs/<deney>/<koşu>/`, durum `manifest.jsonl`. Biten koşu atlanır (yeniden başlatılabilir), hata deneyi durdurmaz. Run başı `/info` ve ağ ölçümü `[pre] nodes` verilirse; F1.5/F1.8 merge olmadıysa atlanır. 2026-12-07 localhost'ta 12 koşuluk deneme (b0, b1, y1sim, y2sim, y1). Sıkıştırma boyutu train.py'de alan yok, gelince grid'e eklenir |
| F10.2 | Doğruluk deneyleri: tüm model × yöntem kombinasyonları | Bitti | Ekip | F6.4, F7.4 | 7 | Koordinasyon: Ökkeş · 2026-12-10 LAN: `runs/matrix` (22 koşu, 1000 adım), `runs/full5k` (16 koşu, 5000 adım). Sonuç `09` |
| F10.3 | Süre deneyleri: Küçük, Orta, Büyük, XL × B1, Y1, Y2 × düğüm sayısı (`09` matrisi) | Bitti | Ekip | F10.1, F10.2 | 7, 8 | Koordinasyon: Ökkeş · 2026-12-10 LAN: K-061 matrisi (18 koşu). Sonuç `09` |
| F10.4 | Tekrarlar (vakit kalırsa 3) | Yapılacak | Ekip | F10.3 | 8 | K-016. Koordinasyon: Ökkeş · 2026-12-10: yapılmadı, tek ölçüm (± yok) |
| F10.5 | Analiz: logları birleştir; adım süresi, hesap/iletişim/serileştirme/bekleme dağılımı, aktarılan bayt | Bitti | Selin | F2.3 | 7 | PR #16. `uv run ddt-analyze runs/<deney>` (`src/ddt/analysis.py`) → `analysis/{runs,summary,breakdown}.csv`, `report.md`. Tekrar ortalaması ± std, B1'e göre hız, B0'a göre val farkı, Y1 yük raporu. Süre dağılımı, aktarılan bayt, adım p50/p95 JSONL loglardan (`<koşu>/logs/` veya `logs/<koşu>/`); log yoksa boş kalır. train.py adım başı süre yazmıyor: p50/p95 sadece logdan |
| F10.6 | Crossover mikro benchmark (K-045): matris boyutu taraması, her boyutta 1 forward+backward pass, 1000 tekrar ortalaması. m4 (lokal 4 thread), m16 (lokal 16 thread, ideal), n (4 düğüm × 4 thread, Y1 ve Y2). n > m olduğu boyutu bul | Devam | Ökkeş | F5, F7.2 | — | Lokal m: `uv run ddt-bench layer\|model` (`src/ddt/bench.py`). Gece ölçümü yapıldı (2026-11-29), lokal m tamam, sonuç `09`. Kalan: dağıtık n. Sonuç F11.3'e |

## F11 — Rapor (M5)

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F11.1 | Grafikler: yöntem başına toplam süre, süre dağılımı (stacked), model boyutu vs süre, loss eğrileri | Bitti | Selin | F10.5 | 7 | PR #16. `src/ddt/plots.py`, `ddt-analyze` üretir: `time_by_model`, `breakdown`, `size_vs_time`, `loss_curves`, `nodes_effect` (PNG). Yöntem rengi/işaretçisi sabit, palet renk körlüğü kontrolünden geçti. matplotlib eklendi |
| F11.2 | Rapor: yöntem, mimari, deney düzeni, sonuçlar, darboğazlar, sınırlamalar (CPU farkları, ağ) | Yapılacak | Herkes | F11.1 | 7 | |
| F11.3 | Crossover analizi: ağ maliyeti hangi model boyutunda hesabın altına iniyor | Yapılacak | Ökkeş | F10.3, F10.6 | 8 | Hedef 4 |
| F11.4 | Sunum | Yapılacak | Herkes | F11.2 | — | K-033. Detaylar sona doğru |

## F12 — Opsiyonel

| No | Görev | Durum | Kişi | Bağımlı | Eski | Not |
|----|-------|-------|------|---------|------|-----|
| F12.1 | MLP XL deneyleri | İptal | Ökkeş | F10.3 | 8 | XL zorunlu kapsama alındı, F10.3'e dahil (K-044) |
| F12.2 | Transformer: elle forward/backward (attention, softmax, RMSNorm/LayerNorm, RoPE, SwiGLU) | Yapılacak | Ökkeş | F10.3 | — | |
| F12.3 | Transformer: 8k byte-level BPE tokenizer, ~500MB veri hazırlama | Yapılacak | Ökkeş | — | — | |
| F12.4 | Transformer: Y1 ve Y2 (12 head → 3 worker'a eşit) | Yapılacak | Ökkeş | F12.2 | — | |
| F12.5 | Kablosuz LAN üzerinde ölçüm (tailnet ile karşılaştırma) | Yapılacak | — | F10.3 | — | S-007 |
| F12.6 | Data parallelism | Yapılacak | — | F10.3 | — | |
| F12.7 | GPU testi | Yapılacak | — | F10.3 | — | |
| F12.8 | Model şekli karşılaştırması: aynı parametre (~46M) ile derin-dar (2048 ×11), XL (3584 ×4), sığ-geniş (5796 ×2), tek katman (21504 ×1). B1, Y1, Y2 süre ve val loss. Hangisi tek makinede, hangisi dağıtıkta iyi | Yapılacak | Ökkeş | F10.3 | — | S-024. En sonda, opsiyonel |
| F12.9 | Asenkron pipeline (PipeDream tarzı): ana düğüm son gradyanı beklemeden sonraki adımı başlatır, stage'ler bir adım eski ağırlıkla hesaplayabilir. Y1 ile süre ve val loss karşılaştırması | Yapılacak | — | F6.4, F10.3 | — | Opsiyonel. B0 ile birebir aynı olmaz (K-012), ana deneyler senkron kalır (K-053 gerekçesi) |
