# 06 — Kararlar

Format: `K-xxx · tarih · karar veren` — karar. Gerekçe.

## Kapsam

- **K-001** · 2026-11-28 · Ekip — Tam eğitim yapılır: forward + backward + güncelleme. Backward'da düğüm çıktı gradyanını alır, girdi gradyanını üretip gönderir.
- **K-002** · 2026-11-28 · Ekip — Önce MLP ailesi. Küçük, Orta, Büyük zorunlu. Transformer MLP bittikten sonra, gittiği yere kadar. Backward transformer için de elle yazılır.
- **K-003** · 2026-11-28 · Ekip — Testler CPU üzerinde. Her düğüm baseline ile aynı thread sayısını kullanır. CPU farkları göz ardı edilir, raporda belirtilir. GPU opsiyonel. Gerekçe: GPU'lar herkeste farklı, baseline bulmak zor.
- **K-004** · 2026-11-28 · Ekip — Torch sadece tensör/matris işlemleri için kullanılır. Dağıtık tarafta autograd yok, backward elle yazılır.
- **K-005** · 2026-11-28 · Ekip — İki baseline: B0 (torch autograd, doğruluk referansı), B1 (elle yazılmış kod tek makinede, hız referansı). Gerekçe: B1 vs Y1/Y2 farkı sadece dağıtımdan gelir.
- **K-006** · 2026-11-28 · Ekip — Data parallelism yapılmaz, opsiyonel. Gerekçe: zaman yetersiz.
- **K-044** · 2026-11-28 · Ökkeş — XL MLP (46M) zorunlu kapsama alındı. Gerekçe: matris bölmenin (Y2) monolitten hızlı olabileceği nokta en büyük modelde ortaya çıkar; crossover'ı göstermek için gerekli. K-002'deki "Küçük, Orta, Büyük zorunlu" → "Küçük, Orta, Büyük, XL zorunlu".
- **K-015** · 2026-11-28 · Ekip — Küçük MLP büyütülmez. Katman sayısının izin verdiği daha az düğümle denenir. Düğüm sayısı deney değişkenidir.
- **K-045** · 2026-11-28 · Ökkeş — Crossover mikro benchmark ile ölçülür (F10.6). m = tek makinede 1 forward+backward pass süresi, n = aynı pass dağıtık (böl, gönder, hesapla, geri al, birleştir). 1000 tekrar ortalaması. Matris boyutu taranır, n > m eşiği aranır. Ek olarak lokal 16 thread ölçülür: dağıtmak = thread eklemek + ağ maliyeti. Gerekçe: tam eğitimden daha kontrollü, boyut ekseninde sürekli eğri verir.

## Mimari

- **K-007** · 2026-11-28 · Ekip — Ağırlıklar worker'da tutulur ve worker'da güncellenir. Ana düğüm ara ara checkpoint için ağırlıkları çeker. Y2'de sıklık açık (S-002).
- **K-008** · 2026-11-28 · Ekip — Veri, embedding, softmax ve loss ana düğümde. Ana düğüm matris çarpımlarına da katılabilir. Gerekçe: veriyi göndermenin yükü olmaz.
- **K-009** · 2026-11-28 · Ekip — Y1 zincir topoloji + micro-batch pipeline (sıra → K-051). Her düğüm sonraki stage'in kimde olduğunu bilir, çıktıyı doğrudan ona gönderir. Y2 yıldız topoloji, ana düğüm merkez. Y2'de başlangıçta tek input gidip gelir; pipeline açık (S-003).
- **K-010** · 2026-11-28 · Ekip — İletişim: tailnet + FastAPI + HTTP `application/octet-stream`. Ham fp32 bayt + metadata header'larda. Client `httpx`, keep-alive.
- **K-011** · 2026-11-28 · Ekip — Ölçüm: Supabase/dış veritabanı yok. Her düğüm kendi JSONL logunu yazar. Süre `perf_counter_ns` ile ölçülür. Worker hesap süresini yanıt header'ında döndürür. Gerekçe: makine saatleri senkron değil, dış DB ölçüme ağ yükü ekler.
- **K-013** · 2026-11-28 · Ekip — Worker'lar ana düğüme dinamik olarak bağlanır (`/register`). Kopan worker için reassign, yeni worker için join desteklenir. Checkpoint ana düğümde tutulur.
- **K-014** · 2026-11-28 · Ekip — Ana düğüm çökerse worker'lar bunu fark edip durur. Ana düğüm dönünce checkpoint'ten devam edilir.
- **K-019** · 2026-11-28 · Ekip — Sıkıştırma (blosc2 + zstd + byte shuffle) denenir, faydalıysa kullanılır (F8).
- **K-025** · 2026-11-28 · Ökkeş — Ana düğüm Ökkeş'in bilgisayarı. Veri ve checkpoint'ler orada durur.
- **K-026** · 2026-11-28 · Ökkeş — Ana düğüm hesaba katılır, Y1'de de Y2'de de. Y1'de ana düğüm ilk stage'i (embedding + ilk katmanlar) alır. Düğüm sayısına ana düğüm dahildir.
- **K-027** · 2026-11-28 · Ökkeş — Y1'de stage'ler arası iletim şekli (asenkron zincir / ana düğüm sırayla çağırır) F6.1'i yapan kişi tarafından seçilir. Seçim buraya yazılır. → K-049
- **K-028** · 2026-11-28 · Ekip — Paralellik: tek worker process, matris çarpımı torch intra-op thread'leriyle (`set_num_threads(4)`). Multiprocess yok, torch hesap sırasında GIL'i bırakır. Hesap endpointleri `def` (async değil). uvicorn tek process. Worker'da hesap kilidi: aynı anda tek hesap, iletişim kilitsiz. Gerekçe: aşırı thread kullanımını ve event loop kilitlenmesini önler.
- **K-046** · 2026-11-28 · Ökkeş — Doğruluk toleransı fp32 `rtol=1e-4, atol=1e-5` (S-005 önerisi). B0-B1 testi bununla geçti. Y1/Y2 aynı toleransı kullanır.
- **K-047** · 2026-12-02 · Ökkeş — Y1 bölme (F3.1, `model/split.py` `plan_y1`): art arda Linear grupları, tüm bölmeler denenir. Darboğaz (en ağır stage, FLOP ∝ girdi×çıktı) en az olanın %5 yakınındakiler arasından ana düğüm stage'i en hafif olan seçilir. Gerekçe: ana düğüm ayrıca veri, embedding, loss ve koordinasyon yapar. Plan tablosu `09`. **Geçici**: gerçek ölçümden sonra (F6) maliyet modeline iletişim ve ana düğüm yükü eklenebilir.
- **K-048** · 2026-12-02 · Ökkeş — Y2 bölme (F3.2, `plan_y2`): S-009 önerisi uygulandı. Ardışık Linear çiftleri, A kolon / B satır bölme, ana düğüm parça 0'ı alır. Eşit olmayan bölmede kalan ilk parçalara (256/3 → 86/85/85). Linear sayısı tekse son Linear (→90, hesabın ~%1'i) ana düğümde tek başına hesaplanır, iletişim yok. **Geçici**: F7'de yıldız/ring (S-022) kararıyla gözden geçirilir.
- **K-049** · 2026-12-03 · Ökkeş — Y1 iletimi asenkron zincir (K-027 seçimi). Worker çıktıyı doğrudan sonraki düğüme, gradyanı öncekine gönderir; komşu adresleri worker'a verilir. Pipeline zorunlu. `/forward` ve `/backward` mesajı yerel kuyruğa koyup hemen `202 Accepted` döner, hesap ayrı thread'de. 202 gelmezse gönderen ana düğüme haber verir (acil durdurma). Gerekçe: ana düğüm sırayla çağırırsa pipeline olmaz, trafik ikiye katlanır. Kuyruk boyutu ve yavaş düğüm: S-025.
- **K-050** · 2026-12-03 · Ökkeş — Y1 worker kuyruğu (S-025): her worker'da `queue.Queue(maxsize=2×micro)` + tek hesap thread'i + ayrı gönderme thread'i. Sınırı adım bariyeri koyar: `/step` tüm gradyanlar gelince gider, düğüm adım başı en fazla m forward + m backward görür. Kuyruk dolarsa hata: `503` + ana düğüme haber. Yük raporu: 202 yanıtında `X-Queue` (kuyruk uzunluğu), `/step` yanıtında adımın hesap süresi, boşta bekleme süresi, en büyük kuyruk. Ana düğüm bunları loglar. Yavaş düğüm için başlangıçta profille bölme (S-026, F4.5).
- **K-051** · 2026-12-03 · Ökkeş — Y1'de adım içinde kimse durmaz. Ana düğüm gelen logits'i hemen işler ve backward'ı son stage'e gönderir, arada sıradaki micro'yu zincire verir. Worker'lar kuyruktan sırayla alıp önceki/sonraki düğüme verir. "Önce tüm forward, sonra tüm backward" (GPipe) bırakıldı. Güncelleme yine adım sonunda, tüm gradyanlar gelince (bariyer): sonuç B0 ile aynı kalır. Gönderimde 1 yeniden deneme (S-010'a kadar, güncel kapsam → K-060). Gerekçe: GPipe'ta son stage ve ana düğüm forward'lar bitene kadar boşta bekler.
- **K-052** · 2026-12-03 · Ökkeş — Sıkıştırma (S-014, F8.3): varsayılan sadece embedding çıktısı sıkıştırılır (`serialize.EMB_COMPRESSION`, blosc2 zstd clevel 1 + shuffle). Y2'de ilk çiftin yayın x'i bu (F7). Aktivasyon, gradyan, logits sıkıştırılmaz (`COMPRESSION = "none"`). Gerekçe: F8.2 ölçümü (`09`): embedding oranı ~12.9, her ağda kazandırır; diğerleri ~1.18, LAN'da kazandırmaz. iperf3 sonrası tailnet için gözden geçirilebilir (D-29). Y2 ilk çift → K-056 (embedding gönderilmez, token gider).
- **K-053** · 2026-12-03 · Ökkeş — Hesap ve iletişim fp32. İletişimde fp16/bf16 denenmez. Gerekçe: trafiği yarıya indirir ama B0 ile birebir doğruluk (K-012, K-046) bozulur, zaman ve kapsam için gereksiz ince ayar.
- **K-054** · 2026-12-03 · Ökkeş — Y1'de worker adımın son backward'ından sonra kendi ağırlığını hemen günceller (lr ve micro sayısı `X-Lr`, `X-Micros` header'larıyla gelir). `/step` turu yok; ana düğüm son gradyanı alınca sonraki adımı başlatır. Güncelleme aynı hesap thread'inde, sonraki forward'dan önce: sonuç B0 ile aynı. Ağırlık sadece checkpoint'te çekilir (K-007); fark (delta) gönderilmez, boyutu aynı. Yük raporu worker'da adım başı tutulur, ana düğüm `GET /stats` ile çeker. Asenkron pipeline (eski ağırlıkla devam) kapsam dışı, opsiyonel F12.9. Gerekçe: `/step` turu her adıma 1 RTT + güncelleme süresi ekliyordu (tailnet'te ~126 ms).
- **K-057** · 2026-12-04 · Ökkeş — `/setup` JSON alanları (F4.1): `run`, `method` (`y1`/`y2`), `model` (worker `MODELS[model]` ile cfg kurar), `index` (Y1 stage / Y2 parça no), `plan` (K-058), `momentum`, `micro` (kuyruk `2×micro`, K-050), `next_url`, `prev_url` (Y1; son stage'de next, stage 1'de prev ana düğümün `/result`'ı), `alert_url`, `threads`. `lr` ve micro sayısı `/setup`'ta yok, adım başı `X-Lr`, `X-Micros` ile gelir (K-054). `/setup` sadece ayarı `app.state.setup`'a kaydeder; `load_part`'ı `POST /weights` çağırır (parametresiz parça kurulamaz). `/setup` yokken `/weights` → `409`. Checkpoint dönüşü ve reassign'da (F9.3) aynı setup ile sadece `/weights` tekrar gönderilir. Gerekçe: `load_part` bu alanları istiyor, `08`'deki taslak eksikti.
- **K-058** · 2026-12-04 · Ökkeş — Planı ana düğüm üretir ve `/setup` ile gönderir; worker yeniden hesaplamaz. `dataclasses.asdict(plan)` → JSON; worker listeleri tuple'a çevirip `Y1Plan(**d)` / `Y2Plan(**d)` kurar. Gerekçe: profil (S-026, F4.5) kullanılırsa iki tarafın hesabı farklı plan çıkarabilir; profiller worker'da yok.
- **K-059** · 2026-12-04 · Ökkeş — `/weights` formatı (F4.2, F4.3): tek istek, paketli. Gövde: `[4 bayt manifest uzunluğu, little-endian][JSON manifest][tensörlerin ham baytları arka arkaya]`. Manifest: tensör başına `{name, shape, dtype, offset}`. Momentum aynı pakette, `opt.` önekiyle (`W1`, `b1`, `opt.W1`, ...). `net/serialize.py`: `encode_params(params, opt_state) -> (bytes, headers)`, `decode_params` (F1.2'nin devamı, Rabia). `GET /weights` aynı formatı döner, checkpoint (F4.4) de kullanabilir. Gerekçe: parça tek seferde ya hep ya hiç yüklenir, sıra/eksik takibi yok; boyut en fazla ~200 MB (XL N=2 ağırlık + momentum), sadece başlangıçta ve checkpoint'te.

- **K-060** · 2026-12-09 · F9.1 çalışma kararı — Y1/Y2 eğitim isteklerinde HTTP zaman aşımı faz başına 30 sn. Y1'de kabul edilmiş işin sonucunu bekleme süresi ayrıca 30 sn. Ana düğüm ve worker, eğitim mesajını yalnızca bağlantı kurulmadan oluşan `ConnectError` veya `ConnectTimeout` üzerine aynı hedefe ve aynı istek kimliğiyle bir kez daha gönderir (en fazla iki deneme). Okuma/yazma hatası veya zaman aşımı, HTTP hata yanıtı ve kabul edilmiş Y1 işinin sonuç zaman aşımı yeniden gönderim tetiklemez. Son hata eğitim akışını durdurur; otomatik kurtarma F9.3–F9.5 kapsamındadır. Gerekçe: bağlantı kurulamadığında istek işlenmemiştir. Yanıt veya bağlantı aktarım sırasında kaybolduğunda uzak düğüm işlemiş olabilir. 30 sn başlangıç değeri, tailnet ve yavaş bağlantıda D-20 ile doğrulanacak. Sağlık kontrolü aralığı S-010 kapsamında açık.

## Ölçüm ve deney

- **K-012** · 2026-11-28 · Ekip — Önce doğruluk, sonra hız. Y1 ve Y2, B0 ile tolerans içinde aynı sonucu üretmeli. Hata durumları doğru yönetilirse sonuç yine aynı olmalı.
- **K-016** · 2026-11-28 · Ekip — Her deney vakit kalırsa 3 kez tekrarlanır.
- **K-017** · 2026-11-28 · Ekip — Ana çıktı: Y1 ve Y2'nin eğitim süresinin monolit ile karşılaştırması + sürenin nerede harcandığı (darboğazlar). Crossover analizi ikinci hedef.
- **K-029** · 2026-11-28 · Ökkeş — Sabit adım sayısı. Model mantıklı bir seviyeye kadar eğitilir (amaç eğitilmiş model değil, ama anlamlı çıktı iyi olur). Adım sayısı B0 tek makinede eğitildikten sonra loss eğrisine bakılarak belirlenir (F2.7).
- **K-030** · 2026-11-28 · Ökkeş + Claude — Optimizer ve hiperparametreler dağıtığa uygun ve hızlı olacak şekilde:
  - **Optimizer: SGD + momentum 0.9.** Momentum durumu worker'da, kendi parçasıyla birlikte tutulur. Ek iletişim yok. Adam'a göre durum 2 kat küçük, hesap daha ucuz; düz SGD'den daha hızlı yakınsar.
  - **Batch 256.** Büyük batch, istek başına sabit ağ gecikmesini daha çok hesaba yayar (hesap/iletişim oranı artar). Adım sayısı düşer.
  - **Y1 micro-batch: 4 × 64.** 4 stage'e kadar pipeline'ı doldurur. Micro-batch başı istek yükü makul kalır.
  - **lr:** B0 Küçük üzerinde kısa tarama ile seçilir (aday 0.01, 0.03, 0.1). Scheduler: adımların son %50'sinde ×0.1 (mevcut koddaki gibi). Ana düğüm lr'yi `/step` ile gönderir.
  - **Seed 42.**
  - B0 sonuçlarına göre F2.7'de gözden geçirilir.
- **K-031** · 2026-11-28 · Ökkeş — Her düğümde 4 thread (herkeste mevcut).
- **K-038** · 2026-11-28 · Ökkeş — Adım sayısını dağıtık hız belirler. Tek dağıtık koşu için süre bütçesi konur (ör. ≤30 dk); adım sayısı ilk dağıtık ölçümden sonra bütçeye göre sabitlenir. lr taraması 5000 adımla yapılır. "Anlamlı çıktı" için B0 ayrıca uzun eğitilebilir, karşılaştırmaya girmez.
- **K-039** · 2026-11-28 · Ökkeş — Tüm yöntemler aynı init'ten başlar: `data/init/<model>_s<seed>.pt` (`ddt.model.params.get_init`). Format: `emb`, `W{i}` (girdi×çıktı), `b{i}`.
- **K-040** · 2026-11-28 · Ökkeş — Batch sırası seed'li `torch.Generator` ile üretilir; tüm yöntemler aynı batch dizisini alır.
- **K-041** · 2026-11-28 · Ökkeş — Val loss sabit alt kümede ölçülür: 20×256 pencere, seed+1. Geçici log: `runs/<run>/history.csv` + `summary.json` (F2.3 hazır olunca JSONL'e geçilir).
- **K-042** · 2026-11-28 · Ökkeş — Ortak eğitim döngüsü `ddt/train.py`. Yöntemler sadece backend değiştirir (`train_step`, `eval_loss`, `logits`, `params`). Gerekçe: veri/lr/değerlendirme her yöntemde birebir aynı kalır.
- **K-043** · 2026-11-28 · Ökkeş — lr = 0.03 (B0 Küçük taraması, aşağıdaki `09` sonuçları). Orta/Büyük için de 0.03 ile başlanır.
- **K-034** · 2026-11-28 · Ökkeş — Join: yeni worker sadece yedek olarak bekler, kopan worker'ın yerine geçer. Eğitim ortasında model yeniden bölünmez. Gerekçe: yeni katılım nadir, formalite.
- **K-061** · 2026-12-10 · Ökkeş — Deney matrisi LAN hızlarına göre daraltıldı. Fedora ve Mac'te ethernet yok, USB adaptörleri 100M (12 MB/s); Ökkeş↔Çağatay 1G (117 MB/s). Matris (`experiments/matrix.toml`, 18 koşu): B1 × 4 model; Küçük ve Orta Y1/Y2 N=2, 3, 4 (100M düğümler dahil; Y1 Küçük sadece N=2, K-015); Büyük ve XL Y1/Y2 sadece N=2 (Ökkeş + Çağatay). Her koşu kendi B1'iyle karşılaştırılır. Küçük ve Orta N=2'de de koşulduğu için aynı model iki ağda var (ağ etkisi model boyutundan ayrılır). Hız bazlı yük dağıtma (F4.5) bu durumu çözmez: darboğaz hesap değil, stage sınırındaki/yayındaki aktarım boyutu. Gerekçe: 100M'de Y2 XL ~6.5 sn/adım, büyük modellerde N=3-4 pratik değil. Önceki 26 koşuluk matris (`09`) geçersiz değil, bu LAN'da yapılabilir kısmı.

## Çalışma düzeni

- **K-018** · 2026-11-28 · Ekip — `uv`, Python 3.11, tek proje, `--role master|worker`.
- **K-020** · 2026-11-28 · Ekip — Memory tek kaynak, Sheets bırakıldı. Herkes günceller, `02` kurallarına göre. Memory Türkçe.
- **K-021** · 2026-11-28 · Ekip — Kod: isimler İngilizce, yorum ve loglar Türkçe.
- **K-037** · 2026-11-28 · Ökkeş — Endpoint'ler alan bazlı ayrı `APIRouter` dosyalarında yazılır (`02` kod kuralı 7). Gerekçe: merge conflict önlemek.
- **K-022** · 2026-11-28 · Ökkeş — GitHub reposunu Ökkeş açar. Kişi bazlı branch'ler, PR ile main'e alınır.
- **K-023** · 2026-11-28 · Ekip — Teslim 2026-12-10. Ara teslim yok.
- **K-024** · 2026-11-28 · Ekip — Görevler önce fazlara bölünür, atamalar sonra yapılır. Sheets'teki ilk atamalar korunur.
- **K-032** · 2026-11-28 · Ökkeş — Tailscale hesabını Ökkeş açar, ekibi davet eder.
- **K-033** · 2026-11-28 · Ökkeş — Teslimde rapor + sunum var. Detayları sona doğru konuşulacak.
- **K-035** · 2026-11-28 · Ökkeş — Görev atamaları GitHub reposu açıldıktan sonra yapılacak.
- **K-036** · 2026-11-28 · Ökkeş — Görev atamaları `05` ve `03`'teki gibi. Kritik yol (model, hesap, Y1) Ökkeş'te; Y2 iletişimi ve doğruluk testi Rabia-Çağatay'da; ortak dağıtık eğitimler ekipçe, koordinasyon Ökkeş.

## Optimizasyon hack

- **K-055** · 2026-12-03 · Ökkeş — LAN koşularında düğüm adresleri doğrudan LAN IP'si, Tailscale IP'si değil. Tailnet/internet koşuları tailnet IP'si ile. Gerekçe: Tailscale MTU'su 1280 (LAN 1500) ve WireGuard her paketi şifreler; 2.5G'de bu CPU yükü hesap thread'leriyle yarışır. Jumbo frame ayrı: S-030.
- **K-056** · 2026-12-03 · Ökkeş — Y2'de (yıldız ve a2a) embedding tablosu (90×32, 11.5 KB) her worker'da kopya olarak durur. Ana düğüm ilk çiftte embedding çıktısı (fp32, 2 MB) yerine token indekslerini gönderir (uint8, 256×64 = 16 KB). Worker embedding'i yerelde hesaplar. Backward'da worker `dx_i` (2 MB) yerine yerel `dEmb_i` (11.5 KB) gönderir, ana düğüm toplar ve günceller, `/step` ile güncel tabloyu (11.5 KB) worker'lara yollar. Kopyalar hep aynı kalır, momentum sadece ana düğümde. Kayıpsız, B0 testi geçmeli (toplama sırası değişir, tolerans içinde). Y2'de K-052'deki embedding sıkıştırması gereksiz kalır. Gerekçe: ilk çiftin ileri ve geri trafiği worker başı ~4 MB → ~40 KB.
