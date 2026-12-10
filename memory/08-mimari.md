# 08 — Mimari

Durum: **taslak**. Endpointler F1.1'de kesinleşir.

## Roller

| Rol | Görev |
|-----|-------|
| Ana düğüm (`master`) | Veri, embedding, softmax + loss, eğitim döngüsü, worker kaydı, health check, checkpoint. Matris çarpımına da katılabilir. |
| Worker (`worker`) | Kendi model parçasını tutar. Forward, backward, yerel güncelleme yapar. Sonucu döndürür veya sonraki düğüme iletir. |

- Düğüm sayısı = hesap yapan bilgisayar sayısı. Ana düğüm hesaba katılır ve sayıya dahildir (K-026).
- Ana düğüm: Ökkeş (K-025).

## Süreç ve thread modeli (K-028)

- Her düğümde tek process. uvicorn `--workers 1`.
- Matris çarpımı torch intra-op thread'leriyle yapılır (`torch.set_num_threads(4)`). Torch hesap sırasında GIL'i bırakır, multiprocess gerekmez.
- Hesap endpointleri `def` (sync) yazılır. FastAPI bunları thread havuzunda çalıştırır, event loop (health check vb.) kilitlenmez.
- Hesap kilidi: aynı anda tek hesap. 2 hesap × 4 thread aşırı thread kullanımı yapar. Gönderme/alma kilitsiz devam eder.

## Y1 — Katman bazlı bölme (zincir)

```
forward:   M[emb + L1..La] ──▶ W1[La+1..Lb] ──▶ W2[..Ln] ──logits──▶ M[loss]
backward:  M[emb + L1..La] ◀── W1 ◀── W2 ◀──dlogits── M[loss]
```

- Ana düğüm ilk stage'i alır (K-026). Zincir halka şeklindedir: ana düğümden çıkar, ana düğüme döner.

- Her stage sonraki ve önceki stage'in adresini bilir (`/setup` ile verilir).
- Çıktı doğrudan sonraki stage'e gider. Ana düğüm aradan çekilir.
- Micro-batch pipeline: batch m parçaya bölünür. Stage'ler farklı micro-batch'leri aynı anda işler. Ana düğüm durmaz: logits gelince hemen backward gönderir, arada yeni micro verir (K-051). Gradyanlar birikir, adım sonunda güncellenir.
- İletim asenkron zincir (K-049). `/forward`, `/backward` mesajı kuyruğa koyup `202` döner. 202 gelmezse gönderen ana düğüme `POST /alert` yapar.
- Worker: kuyruk `2×micro`, hesap thread'i, gönderme thread'i (K-050). Yük raporu: `X-Queue`, `GET /stats`.
- Worker son backward'dan sonra kendi ağırlığını günceller, `/step` yok (K-054). Ağırlık sadece checkpoint'te çekilir.

## Y2 — Katman içi bölme (yıldız)

```
            ┌──▶ W1 ──┐
M ──x───────┼──▶ W2 ──┼──▶ M (topla)
            └──▶ M ───┘      (ana düğüm de bir parça hesaplar)
```

K-048 (geçici): ardışık iki Linear bir çift olarak bölünür. Kod: `model/split.py`.

- **A katmanı, kolon bölme:** düğüm i, `W_A[:, parça_i]` ağırlığını tutar. `h_i = tanh(x · W_A,i + b_A,i)`. tanh eleman bazlı olduğu için yerelde uygulanır.
- **B katmanı, satır bölme:** düğüm i, `W_B[parça_i, :]` ağırlığını tutar. `z_i = h_i · W_B,i`. Ana düğüm `z = Σ z_i + b_B` toplamını yapar.
- **Forward:** her çift için 1 broadcast (x) + 1 toplama (z_i).
- **Backward:** simetrik.
  - Ana düğüm `dz`'yi herkese gönderir.
  - Düğüm i `dW_B,i`, `dh_i`, `dW_A,i` ve `dx_i`'yi hesaplar.
  - Ana düğüm `dx = Σ dx_i` toplamını yapar.
- İlk çift (K-056): embedding tablosu worker'larda kopya. Ana düğüm token (uint8) gönderir, worker `dEmb_i` döner, ana düğüm toplar, günceller, `/step` ile tabloyu yollar.
- Linear sayısı tek ise (Büyük, XL: 5) son katman (→90) ana düğümde tek başına hesaplanır.
- Gizli boyut düğüm sayısına tam bölünmeyebilir: kalan ilk parçalara (256/3 → 86/85/85).
- Opsiyon `a2a` (S-022, kullanılması kesin değil): toplama ana düğüm yerine düğümler arasında. B çıktısı N dilime bölünür, düğüm k k. dilimin sahibi.
  - Reduce-scatter: her düğüm `z_i`'nin k. dilimini düğüm k'ya gönderir. Düğüm k: `Σ z_i[k] + b_B[k]`, tanh. `b_B[k]` düğüm k'da durur.
  - All-gather: her düğüm kendi dilimini diğerlerine gönderir. Son çiftte dilimler sadece ana düğüme gider.
  - Backward simetrik: kısmi `dx_i`'ler reduce-scatter, sahip tanh türevini ve `db_B[k]`'yı hesaplar, `dz` all-gather.
  - Düğüm tarafı: `Y2Shard.reduce_own`, `reduce_own_backward`. Akış: `model/sim.py` `Y2Sim`.

## Endpointler (taslak)

### Worker

| Metot | Yol | Girdi | Çıktı | Görev |
|-------|-----|-------|-------|-------|
| GET | `/health` | — | `{status, node, role, step, part, busy, queue, master_lost}`. `step`: `app.state.last_step` (hesap kodu yazarsa). `master_lost`: F9.5 | F1.6 |
| GET | `/info` | — | sistem bilgisi JSON: `ddt-lan` alanları (cpu, cores, ram_gib, os, python, torch, git, ip, nic) + threads, interop_threads, tailnet_ip, hostname | F1.5 |
| POST | `/setup` | JSON: run, method, model, index, plan, momentum, micro, next_url, prev_url, alert_url, threads (K-057, K-058). Sadece kaydeder | `{ok}` | F4.1 |
| POST | `/weights` | octet-stream, paketli ağırlık + momentum (K-059). `load_part`'ı çağırır; `/setup` yoksa `409` | `{ok}` | F4.2 |
| GET | `/weights` | — | octet-stream, paketli ağırlık + momentum (K-059) | F4.3 |
| POST | `/forward` | octet-stream (girdi) | octet-stream (çıktı) veya `202` | F5.1 |
| POST | `/backward` | octet-stream (çıktı gradyanı) | octet-stream (girdi gradyanı) veya `202` | F5.2 |
| POST | `/step` | JSON: step, lr, isteğe bağlı `embedding` (base64 fp32) | `{ok}` | F5.3. Y1'de kullanılmaz (K-054) |
| GET | `/stats` | — | Y1 adım başı yük raporu | K-050, K-054 |
| GET | `/ping` | — | `{node, role}` | F0.3 (geçici) |
| GET | `/net/ping` | — | `{ok}` (RTT) | F1.8 |
| POST | `/net/sink` | octet-stream | `{bytes}` (decode yok) | F1.8 |
| POST | `/net/measure` | JSON: target, sizes, reps | bu düğümden target'a RTT, boyut başı ms, `latency_ms`, `mb_s` | F1.8 |

### Ana düğüm

| Metot | Yol | Görev |
|-------|-----|-------|
| POST | `/register` | Worker kaydı `{name, url, info}`. Aynı isim tekrar gelirse güncellenir (yeniden katılma) — F1.7 |
| GET | `/health` | `{status, node, role, boot, step, workers}`. Worker'lar ana düğümü izler, `boot` değişirse yeniden kaydolur — F9.5 |
| GET | `/workers` | Kayıtlı worker'lar, canlı mı, son health — F1.7 (hata ayıklama) |
| POST | `/result` | Y1'de son stage çıktısı ve ilk stage gradyanı buraya gelir — F6.1 |
| POST | `/alert` | Worker hata bildirir (202 gelmedi, kuyruk dolu, hesap hatası). Ana düğüm eğitimi durdurur — K-049 |

### Router dosya yapısı (K-037)

| Dosya | Endpointler |
|-------|-------------|
| `worker/ping.py` | `GET /ping` (geçici) |
| `worker/health.py` | `GET /health`, `GET /info` |
| `worker/weights.py` | `POST /setup`, `POST /weights`, `GET /weights` |
| `worker/compute.py` | `POST /forward`, `POST /backward`, `POST /step`, `GET /stats` |
| `worker/part.py` | Endpoint yok. Parça + hesap kilidi: `load_part`, `export_part` (F4 kullanır) |
| `master/registry.py` | `POST /register`, `GET /health`, `GET /workers` |
| `master/results.py` | `POST /result` |
| `master/alerts.py` | `POST /alert` |
| `net/endpoints.py` | `GET /net/ping`, `POST /net/sink`, `POST /net/measure` (worker ve ana düğüm uygulamasına eklenir) |

Endpointler ayrı APIRouter dosyalarında tanımlanır ve uygulama
dosyalarına include_router ile bağlanır.

Geçici /ping endpointi F1.6 kapsamında /health ile değiştirilir.
Hesap endpointleri K-028 gereği senkron çalışır.

Checkpoint dönüşünde ana düğüm `POST /weights` isteğinde `If-Match` ile beklenen kurulum özetini gönderir (K-057). Worker kurulumu eşleşirse ağırlıkları yükler. Kurulum yoksa `409`, farklıysa `412` döner ve ana düğüm önce `/setup` gönderir. Bu akış ana düğüm ve worker'lar aynı sürümdeyken kullanılır.
Y1 stage'ler arası iletim şekli F6.1 kapsamında kesinleştirilir.

## Veri formatı

Body: ham bayt (`tensor.numpy().tobytes()`), little-endian. Metadata header'larda:

| Header | Örnek | Not |
|--------|-------|-----|
| `X-Run` | `y1-orta-3n-r1` | Run kimliği |
| `X-Step` | `1250` | Eğitim adımı |
| `X-Micro` | `3` | Micro-batch no (yoksa 0) |
| `X-Pair` | `1` | Y2: katman çifti no |
| `X-Shape` | `64,2048` | |
| `X-Dtype` | `float32` | |
| `X-Compression` | `none` / `blosc2-zstd` | F8. Varsayılan sadece embedding çıktısı sıkıştırılır (K-052) |
| `X-Compute-Ns` | `1834000` | Yanıtta: worker'ın hesap süresi |
| `X-Queue` | `3` | Y1 202 yanıtında: kuyruktaki mesaj sayısı (K-050) |
| `X-Lr`, `X-Micros` | `0.03`, `4` | Y1 forward/backward: worker yerel güncelleme (K-054) |
| `X-Mode` | `train` / `eval` | `eval`: aktivasyon saklanmaz (val loss). Varsayılan `train` |

Worker, hesap isteklerini uç nokta, `X-Run`, `X-Mode`, `X-Step`, `X-Micro` ve varsa `X-Pair` ile ayırt eder (F9.2). Aynı kimlikle eşzamanlı gelen istekler ilk yanıtı bekler. Başarılı yanıtlar o koşu ve mod için son adım ve bir önceki adım boyunca tekrar kullanılabilir. Daha eski istekler `409` döner. Yeni ağırlık yüklemesi bu önbelleği sıfırlar. Y2, değerlendirme çağrılarına eğitimden ayrı bir sayaç verir.

## Log şeması (JSONL)

Her düğüm kendi dosyasına yazar: `logs/<run>/<node>.jsonl`

```json
{"run":"y1-orta-3n-r1","node":"rabia","role":"worker","step":1250,"micro":3,"event":"fwd_compute","dur_ns":1834000,"bytes":0,"peer":null,"t_ns":52318000}
```

| event | Anlamı |
|-------|--------|
| `fwd_compute`, `bwd_compute`, `update` | Hesap |
| `serialize`, `deserialize`, `compress`, `decompress` | Dönüşüm |
| `send` | İstek gönderildi → yanıt alındı (toplam) |
| `wait` | Girdi beklenen boş süre (pipeline boşluğu) |
| `loss`, `val_loss`, `checkpoint` | Ana düğüm olayları. Değer ek alan `value`'da |
| `info`, `net` | Run başı: worker `/info` (F1.5), ağ ölçümü (F1.8) |
| `health_fail`, `timeout`, `retry`, `reassign`, `join`, `master_lost` | Resilience |

İletişim süresi ≈ `send` − karşı tarafın `X-Compute-Ns` değeri − (de)serileştirme süresi.

- Kod: `ddt/obs.py` (F2.3). `Logger(run, node, role)`, `log.event(...)`, `with log.timer(event, ...)`. Log yoksa `obs.NULL`. Okuma: `read_jsonl`, `read_run`.
- `t_ns`: logger açılışından beri süre. Sadece aynı düğümde sıralama için, makineler arası karşılaştırılmaz (K-011).
- Ek alanlar serbest, şema alanlarını ezemez. Bilinmeyen olay hata verir: yeni olay `obs.EVENTS`'e ve bu tabloya eklenir.
- Thread-safe, satır tamponlu (çökmede yazılanlar kalır, yarım son satır okumada atlanır).

## Hata yönetimi (özet, F9)

| Durum | Tespit | Davranış |
|-------|--------|----------|
| Worker yanıt vermiyor | Timeout / health fail | K-060 uyarınca yalnızca bağlantı kurulamadıysa 1 retry. Son hata eğitimi durdurur. `--recover N` ile (F9.3): worker'lar yoklanır, ölü olan yedekle değişir, son checkpoint'ten devam (`master/recovery.py`). |
| Yeni worker katılıyor | `/register` | Yedek listesine alınır. Bir worker koparsa yerine geçer, yeniden bölme yok (K-034) |
| Ana düğüm çöktü | Worker'lar ana düğümün `/health`'ine ulaşamıyor (3 × 2 sn) | Worker'lar Y1 kuyruğunu durdurur, bekler; ana düğüm dönünce yeniden kaydolur. Ana düğüm `--resume auto` ile son checkpoint'ten devam eder, `/setup` + `/weights` ile durumu yeniden yükler. |
| Aynı istek iki kez geldi | İstek kimliği | Önbellekteki yanıt döner, tekrar hesaplanmaz/güncellenmez |

## Düğümler

F0.5'te doldurulacak. LAN raporu (`ddt-lan`, F0.6) bu tabloyu doldurur.

LAN IP planı (switch, statik, /24, gateway yok): Ökkeş 10.10.0.1 (ana düğüm), Rabia 10.10.0.2, Çağatay 10.10.0.3, Selin 10.10.0.4. **2026-12-10 gerçek eşleme:** .1 Ökkeş (debian, 2.5G), .2 Çağatay (Nitro, 1G), .3 Fedora (i7-1165G7, USB 100M), .4 MacBook Air M1 (USB 100M). Port 8000 (HTTP), 8001 (ölçüm, ham TCP).

| Kişi | Hostname | Tailnet IP | CPU | Çekirdek | RAM | Ağ | RTT → ana düğüm | Upload / Download (iperf3) |
|------|----------|------------|-----|----------|-----|----|-----------------|----------------------------|
| Selin | | | | | | | | |
| Rabia | 192 | 100.124.145.8 | i7-1165G7 | 4 (8 thread) | 15 GiB | Wi-Fi | 126.09 ms | |
| Çağatay | | | | | | | | |
| Ökkeş | debian | 100.113.135.71 | i5-12500H | 12 (16 thread) | | | — | |
