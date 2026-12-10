# Rapor ve Sunum Notları

Bu dosya, raporu (F11.2) ve sunumu (F11.4) hazırlayacak kişi için yazıldı. Projeyi hiç bilmeyen biri sadece bunu okuyarak ikisini de hazırlayabilmeli. Sayıların hepsi gerçek ölçümdür; kaynakları her bölümde yazıyor. Daha fazla ayrıntı gerekirse: `memory/09-deney-plani.md` (bütün ölçümler), `memory/06-kararlar.md` (kararlar, K-xxx), `memory/10-dogrulanacaklar.md` (varsayımlar ve sonuçları, D-xx).

Tarih: 2026-12-10 (teslim günü).

---

## 1. Proje tek cümlede

Bir sinir ağını birden fazla bilgisayara bölerek eğittik, iki farklı bölme yöntemini tek bilgisayarla karşılaştırdık ve hangi koşulda dağıtmanın işe yaradığını ölçtük.

## 2. Problem ve motivasyon

- Büyük modeller tek bir makinenin belleğine ya da hesap gücüne sığmayınca model birden fazla makineye bölünür (model parallelism).
- Bölmenin bedeli iletişimdir: makineler her adımda birbirine ara sonuç (aktivasyon) ve gradyan gönderir.
- Soru: hesabı bölmenin kazancı, ağın maliyetini ne zaman geçer? Buna **crossover** diyoruz.
- Bunu hazır kütüphane kullanmadan, sıfırdan yazdığımız bir sistemle, sıradan laptop'lar ve ev tipi ağ üzerinde ölçtük.

## 3. Hedefler (öncelik sırasıyla)

| # | Hedef | Durum |
|---|-------|-------|
| 1 | **Doğruluk:** dağıtık eğitim, tek makinedeki eğitimle aynı sonucu verir | ✓ Tam başarı |
| 2 | **Süre karşılaştırması:** dağıtık eğitimin süresi tek makineyle kıyaslanır, darboğazlar gösterilir | ✓ Yapıldı (süre dağılımı kısmen) |
| 3 | **Resilience:** makine koparsa ya da katılırsa eğitim doğru devam eder | Kod ve birim testleri var, gerçek ağda denenmedi |
| 4 | **Crossover:** ağ maliyetinin hesap maliyetinin altına indiği model boyutu | Yönü gösterildi, 2 makine ve 1G'de eşik XL'in hemen üstünde |

## 4. Yöntemler: neyi neyle karşılaştırdık

| Kod | Ad | Ne yapıyor | Rolü |
|-----|----|------------|------|
| **B0** | Monolit, autograd | Tek bilgisayar. Gradyanı PyTorch'un otomatik türevi (`backward()`) hesaplar | **Doğruluk referansı** |
| **B1** | Monolit, elle yazılmış | Tek bilgisayar. Forward ve backward'ı biz elle yazdık, autograd kapalı | **Hız referansı** |
| **Y1** | Katman bazlı bölme (pipeline) | Katmanlar makinelere dağıtılır. Veri bir zincir gibi makineden makineye akar | Dağıtık yöntem 1 |
| **Y2** | Katman içi bölme (tensor parallel) | Her katmanın ağırlık matrisi parçalara bölünür, her makine bir parça hesaplar | Dağıtık yöntem 2 |

**Neden iki baseline?** Y1 ve Y2, B1 ile aynı elle yazılmış hesap kodunu kullanıyor. Bu yüzden B1 ile Y1/Y2 arasındaki hız farkı sadece dağıtmanın kendisinden gelir. B0 ise "elle yazdığımız kod gerçekten doğru mu?" sorusunun cevabı: Y1/Y2 sonucu B0 ile aynıysa elle yazılan kod ve dağıtım doğru.

### Y1: Katman bazlı bölme (zincir, pipeline)

```
ileri:  Ana düğüm [embedding + ilk katmanlar] ──▶ Worker 1 [orta katmanlar] ──▶ Worker 2 [son katmanlar] ──▶ Ana düğüm [loss]
geri:   Ana düğüm ◀── Worker 1 ◀── Worker 2 ◀── Ana düğüm (gradyan)
```

- Her makine birkaç katmanı tutar. Çıktısını doğrudan bir sonrakine gönderir, gradyanı bir öncekine.
- **Micro-batch pipeline:** 256 örneklik batch 4 parçaya (4 × 64) bölünür. Makineler aynı anda farklı parçalar üzerinde çalışır. Böylece biri hesap yaparken diğeri boş beklemez.
- Bizim akışımız GPipe'tan farklı: önce bütün parçaların ileri geçişini bitirip sonra geri dönmüyoruz. Ana düğüm sonucu alır almaz o parçanın geri geçişini başlatıyor (K-051).
- Her worker kendi ağırlığını kendisi günceller. Ağırlıklar ağda gidip gelmez (K-054).
- Bölme, katmanların hesap yüküne (FLOP) göre dengeli yapılıyor. Örnek: XL, 2 makine → ana düğüm L1–L2 (%44), worker L3–L5 (%56).

### Y2: Katman içi bölme (yıldız)

```
            ┌──▶ Worker 1 (matrisin 1. parçası) ──┐
Ana düğüm ──x──┤                                       ├──▶ Ana düğüm (parçaları toplar)
            └──▶ Ana düğüm (kendi parçası) ──────┘
```

- Ardışık iki katman bir çift olarak bölünür: ilki kolonlara, ikincisi satırlara (Megatron-LM tarzı).
- Ana düğüm girdiyi (x) bütün worker'lara yayınlar. Her worker kendi parçasını hesaplar, ana düğüm sonuçları toplar.
- Geri geçiş simetrik.
- Ana düğüm de bir parça hesaplar.
- İlk katmanda embedding çıktısı (2 MB) yerine token'lar (16 KB) gönderiliyor, embedding her worker'da kopya duruyor (K-056).
- Dezavantajı: her worker her katman çiftinde x'in **tamamını** alır. Parçayı küçültmek gönderilen veriyi azaltmaz.

## 5. Model ve veri

**Model ailesi:** karakter seviyesinde MLP dil modeli (Bengio tarzı). 64 karakterlik bağlamdan sonraki karakteri tahmin eder. Embedding 32 boyutlu → girdi 64 × 32 = 2048. Gizli katmanlarda tanh. Vocab 90 karakter.

| Model | Mimari | Parametre | Boyut |
|-------|--------|-----------|-------|
| Küçük | 2048 → 256 → 90 | 0.55 M | 2.1 MB |
| Orta | 2048 → 1024 ×3 → 90 | 4.3 M | 16.4 MB |
| Büyük | 2048 → 2048 ×4 → 90 | 17.0 M | 64.7 MB |
| XL | 2048 → 3584 ×4 → 90 | 46.2 M | 176.3 MB |

- **Veri:** TinyStories (GPT-4 ile üretilmiş basit çocuk hikâyeleri). Eğitim için ilk ~100 MB (98.5 M karakter), doğrulama için resmi valid dosyası (22.2 M karakter).
- **Neden MLP?** Backward'ı elle yazmak zorundaydık (kural: dağıtık tarafta autograd yok, K-004). MLP'de bu yönetilebilir. Ayrıca katman genişliğiyle oynayarak hesap/iletişim oranı kolayca değiştirilebiliyor. Transformer opsiyoneldi, yapılmadı.

**Sabit ayarlar (bütün koşularda aynı):** CPU, fp32, makine başına 4 thread, SGD + momentum 0.9, batch 256, Y1'de 4 micro-batch × 64, lr 0.03 (son %50'de ×0.1), seed 42. Bütün yöntemler aynı başlangıç ağırlıklarından ve aynı batch sırasıyla başlıyor. Bu yüzden sonuçlar birebir karşılaştırılabiliyor.

## 6. Sistem: ne inşa ettik

Hepsi sıfırdan, Python 3.11 + PyTorch (sadece tensör işlemleri için) + FastAPI/HTTP.

- **Roller:** bir ana düğüm (veri, embedding, loss, eğitim döngüsü, koordinasyon) ve worker'lar (kendi model parçası: ileri, geri, güncelleme). Tek kod tabanı: `ddt --role master|worker`.
- **İletişim:** HTTP, gövdede ham fp32 bayt, metadata header'larda (`X-Step`, `X-Micro`, `X-Shape`...). Kalıcı bağlantı (keep-alive).
- **Y1 worker'ı:** gelen mesajı kuyruğa koyup hemen "alındı" (202) döner. Hesap ve gönderme ayrı thread'lerde. Böylece iletişim hesabı bloklamıyor.
- **Ağırlık dağıtımı:** ana düğüm modeli böler, `/setup` ile her worker'a görevini, `/weights` ile ağırlığını gönderir.
- **Checkpoint ve kurtarma:** ana düğüm ağırlıkları çekip kaydedebiliyor, checkpoint'ten devam edebiliyor. Aynı istek iki kez gelirse tekrar hesaplanmıyor (idempotency). Timeout ve retry politikası var (K-060).
- **Sıkıştırma:** blosc2 + zstd ile kayıpsız sıkıştırma yazıldı ve ölçüldü (bkz. §10).
- **Araçlar:**

| Komut | İş |
|-------|----|
| `ddt-data` | Veriyi indirip hazırlar |
| `ddt-train` | Tek bir eğitim koşusu (B0, B1, Y1, Y2 ve tek makinede simülasyonları) |
| `ddt-lan` | LAN kurulumu: IP verir, bütün makineleri test eder (sürüm, erişim, bant genişliği), rapor yazar |
| `ddt-net` | Makine çiftleri arası RTT ve bant genişliği |
| `ddt-bench` | Mikro benchmark (katman, model, sıkıştırma) |
| `ddt-exp` | Deney matrisini sırayla koşturur, yarıda kalırsa devam eder |
| `ddt-analyze` | Sonuçları tablolara ve grafiklere döker |

- **Büyüklük:** ~6150 satır kod, ~2750 satır test, 284 otomatik test (hepsi geçiyor). 93 commit, 4 kişi.
- **Doğruluk testleri:** her yöntem için gradyanlar ve ağırlıklar adım adım B0 ile karşılaştırılıyor. Tolerans: rtol=1e-4, atol=1e-5 (K-046).

## 7. Ekip

| Kişi | Alan |
|------|------|
| Ökkeş | Kurulum, model, elle yazılmış forward/backward, bölme planı, worker hesabı, Y1, sıkıştırma, LAN aracı, deney koordinasyonu. Ana düğüm onun bilgisayarı |
| Rabia | Sunucu, tensör serileştirme, ağırlık gönderme (`/setup`, `/weights`), Y2 iletişimi |
| Çağatay | Sunucu, HTTP istemcisi, checkpoint, timeout/retry, idempotency, Y2 iletişimi |
| Selin | Sistem bilgisi, health check, kayıt, ağ ölçümü, JSONL log altyapısı, resilience (kopma, katılma, ana düğüm çökmesi), deney koşturucu, analiz ve grafikler |

Proje yönetimi repodaki `memory/` klasöründe yapıldı: görevler, kararlar, açık sorular, doğrulanacak varsayımlar.

## 8. Deney düzeni (2026-12-10)

4 laptop bir switch üzerinden kablolu LAN'a bağlandı.

| IP | Makine | CPU | Ağ kartı | Ölçülen hız |
|----|--------|-----|----------|-------------|
| 10.10.0.1 | Ökkeş (ana düğüm), Debian | i5-12500H | 2.5G | — |
| 10.10.0.2 | Çağatay, Ubuntu | i7-13620H | 1G | 115–118 MB/s ile .1 arası |
| 10.10.0.3 | Rabia, Fedora | i7-1165G7 | USB adaptör, **100M** | 11.7 MB/s |
| 10.10.0.4 | Selin, MacBook Air | Apple M1 | USB adaptör, **100M** | 11.7 MB/s |

- **Önemli kısıt:** Fedora ve Mac'te ethernet girişi yok. USB adaptörleri sadece 100 Mb/s yapıyor; bu, 1G'nin onda biri. Plan 1G ve 2.5G üzerineydi. 2.5G'lik bir çift hiç olmadı (Ökkeş'in kartı 2.5G ama karşısında 2.5G yok).
- **Bu yüzden matris daraltıldı (K-061):**
  - Küçük ve Orta: 2, 3, 4 makine (3. ve 4. makine 100M).
  - Büyük ve XL: sadece 2 makine (Ökkeş + Çağatay, 1G).
  - Her model ayrıca B0 ve B1 ile tek makinede koşuldu.
  - Hız bazlı yük dengeleme düşünüldü ama işe yaramazdı: darboğaz hesap değil, gönderilen verinin boyutu. O boyut bölmeye göre değişmiyor.
- **Koşular:**
  - `runs/matrix`: 22 koşu, 1000 adım. Asıl hız karşılaştırması.
  - `runs/full5k`: 16 koşu, 5000 adım (B0, B1, Y1/Y2 2 makine). Tam eğitim.
  - `runs/micro`: 2 koşu, Y1 micro-batch 2 × 128 denemesi.
- Ağ testi raporu: `runs/lan/20261210-115706/report.md`.
- **Yaşanan sorunlar (sunumda "gerçek dünya" anekdotu olarak iyi gider):**
  - Firewall (Debian'da firewalld portu kesiyordu, 2026-12-07 denemesinde).
  - Fedora'da kablolu arayüze IP oturmadı, makine ARP'ye bile cevap vermiyordu; IP yeniden verilince düzeldi.
  - IP'ler planlanandan farklı kişilere düştü.
  - Çağatay'ın laptop'u güç tasarrufu modundaydı ve hesabı 2–3 kat yavaştı (Y1 XL'de stage hesabı 545 ms → performans modunda 170 ms). Ölçümden önce şarj + performans modu şart.
  - Fedora bir ara ağdan düştü, 2 koşu tekrarlandı.
  - Koşu sonrası bir port hatası bulundu ve düzeltildi.

## 9. Sonuçlar

### 9.1 Doğruluk ✓

Bütün yöntemler, bütün modellerde, bütün makine sayılarında B0 ile **aynı** val loss'u verdi. Fark 5. ondalık hanede bile 0.

5000 adımlık tam eğitim, val loss (`runs/full5k`):

| Model | B0 | B1 | Y1 (2 makine) | Y2 (2 makine) |
|-------|----|----|---------------|---------------|
| Küçük | 1.4788 | 1.4788 | 1.4788 | 1.4788 |
| Orta | 1.3677 | 1.3677 | 1.3677 | 1.3677 |
| Büyük | 1.3798 | 1.3798 | 1.3798 | 1.3798 |
| XL | 1.4018 | 1.4018 | 1.4018 | 1.4018 |

1000 adımda da aynı durum; 3 ve 4 makineli koşular dahil (Küçük 1.9309, Orta 1.9827, Büyük 2.0158, XL 2.0117). Bu değerler 2026-11-29 gece ölçümüyle de birebir aynı. Yani sonuç tekrar üretilebilir.

**Mesaj:** elle yazılmış backward doğru; ağ üzerinden bölmek matematiği hiç bozmuyor.

### 9.2 Hız

1000 adım, adım başı süre (ms). Parantez içi, B1'e göre kaç kat yavaş olduğu (1'den büyük = yavaş). Kaynak: `runs/matrix`.

| Model | B0 | B1 | Y1, 2 makine | Y2, 2 makine | Y1, 3 / 4 makine | Y2, 3 / 4 makine |
|-------|----|----|--------------|--------------|------------------|------------------|
| Küçük | 3.4 | **2.7** | 19.2 (7.0×) | 8.0 (2.9×) | — | 29.0 / 30.6 (11×) |
| Orta | 21.1 | **20.0** | 47.2 (2.4×) | 61.6 (3.1×) | 300 / 305 (15×) | 408 / 410 (20×) |
| Büyük | 81.9 | **81.3** | 108.5 (1.33×) | 164 (2.0×) | — | — |
| XL | 234.5 | **230.6** | 284.8 (1.23×) | 327.9 (1.42×) | — | — |

Micro-batch denemesi, Y1 2 makine, 2 × 128 (`runs/micro`):

| Model | B1 | Y1 micro 4×64 | Y1 micro 2×128 |
|-------|----|---------------|----------------|
| Büyük | 81.3 | 108.5 (1.33×) | 104.4 (1.28×) |
| XL | 230.6 | 284.8 (1.23×) | **252.2 (1.09×)** |

5000 adımda süreler aynı (XL: B1 231, Y1 308, Y2 341 ms). Tam eğitim süresi: XL B1 ~19.5 dk, Y1 ~26 dk, Y2 ~29 dk.

Not: Küçük modelde Y1'in sadece 2 stage'i olabilir (2 katman var), bu yüzden 3–4 makinede Y1 Küçük yok (K-015).

### 9.3 Darboğaz analizi: süre nereye gidiyor

Y1'de her worker adım başı ne kadar hesap yaptığını ve ne kadar boş beklediğini raporluyor (`load.jsonl`, `report.md`'deki "Y1 yük raporu"):

| Koşu | Worker hesap (ms/adım) | Worker boşta (ms/adım) |
|------|------------------------|------------------------|
| Y1 Büyük, 2 makine | 57 | 44 |
| Y1 XL, 2 makine, micro 4 | 205 | 53 |
| Y1 XL, 2 makine, micro 2 | 130 | 93 |
| Y1 Orta, 3 makine (100M) | 23 (iki stage toplamı) | 585 |
| Y1 Orta, 4 makine (100M) | 24 | 915 |

Bulgular:

1. **Model büyüdükçe dağıtık eğitim tek makineye yaklaşıyor.** Y1'de Küçük 7× yavaş, Orta 2.4×, Büyük 1.33×, XL 1.23× (micro 2 ile 1.09×). Sebep: hesap katman genişliğinin karesiyle, iletişim ise sadece genişlikle büyüyor. Crossover'ın yönü bu.
2. **2 makine ve 1G'de XL'de bile tek makineyi geçemedik.** Eşik XL'in biraz üstünde.
3. **Y1'deki kayıp ağdan değil.** XL'de worker işin %56'sını alıyor. Bu B1'de ~130 ms'ye denk, ama micro 64 ile 205 ms sürdü. Küçük micro-batch'lerde matris çarpımı verimsiz: örnek başı ~1.6× pahalı (D-13). Micro-batch'i 128'e çıkarınca hesap tam 130 ms'ye indi. Ama bu kez boş bekleme arttı (53 → 93 ms): az sayıda micro-batch'le pipeline'daki "balon" büyüyor. Pipeline'ın klasik ödünleşimi.
4. **Y2 her modelde Y1'den yavaş.** Y2 her katman çiftinde girdinin tamamını yayınlayıp kısmi sonuçları topluyor. Gönderilen veri Y1'dekinin birkaç katı. 1G'de beklenen sonuç buydu.
5. **100M link her şeyi belirliyor.** Orta 3–4 makinede worker'lar adım başı 7–16 ms hesap yapıp 300 ms'den fazla bekliyor (bekleme hesabın 25–40 katı). 3. makineden 4.'ye geçmek hiçbir şey değiştirmiyor (300 → 305 ms). Zincirde/yıldızda tek bir yavaş link bütün sistemi kendi hızına çekiyor.
6. **B0 ile B1 aynı hızda** (Küçük hariç %1–5 fark). Yani elle yazdığımız kod PyTorch'un autograd'ı kadar hızlı. B1'i hız referansı almak adil.

### 9.4 Ağ ölçümleri

| Çift | Ham TCP | HTTP verim | HTTP sabit yük (64 KB) | RTT |
|------|---------|------------|------------------------|-----|
| 1G (Ökkeş ↔ Çağatay) | 117–118 MB/s | 106–114 MB/s | 1.3–1.5 ms | 0.4–2 ms |
| 100M (Fedora, Mac) | 12 MB/s | 11.6–11.7 MB/s | 6.3–7.6 ms | 0.9–2.9 ms |

- HTTP'nin ham TCP'ye göre kaybı %3–10; HTTP seçimi darboğaz değil.
- Bağlantı full-duplex: aynı anda iki yön tam hız (117 / 117 MB/s).
- Yıldızda ana düğümün çıkışı paylaşılıyor: aynı anda 3 worker'a gönderirken toplam 58 MB/s.

### 9.5 Tek makine ölçümleri (deney öncesi, Ökkeş'in bilgisayarı)

- **Thread:** 4 thread en iyisi. 8 thread %25–30 yavaş, 16 thread kararsız. Sebep: i5-12500H'de 4 performans + 8 verimlilik çekirdeği var; iş eşit bölününce yavaş çekirdekler hızlıları bekletiyor. Yani tek makinede "daha çok thread" yolu kapalı; dağıtmak gerçekten hesap gücü ekliyor.
- Katman hesabı 4'e bölününce 4.2–4.8 kat hızlanıyor (cache etkisi), yani hesap tarafında bölme verimli. Kayıp iletişimde ve senkronizasyonda.
- Çağatay'ın CPU'su (i7-13620H) Ökkeş'inkiyle aynı hızda, hatta biraz hızlı (XL B1 211 ms). CPU farkı sonuçları bozmuyor.
- Crossover mikro benchmark, tek makine kısmı (K-045). Katman çifti H×H, ölçülen tek makine süresi m ve 4 makine için hesaplanan tahmin n:

| H | m (ms) | n, 2.5G (ms) | n, 1G (ms) |
|---|--------|--------------|------------|
| 1024 | 10 | 23–45 | 56 |
| 2048 | 31 | 50–93 | 115 |
| 3584 (XL) | 109 | 98–173 | 211 |
| 8192 | 543 | 300–471 | 559 |

→ Tahmin: 2.5G'de crossover H ≈ 3500–8000, 1G'de H = 8192'de bile başa baş. Deneydeki ölçüm de bununla uyumlu: 1G'de XL'de (H = 3584) yakın ama geçmiyor.

## 10. Sıkıştırma (ölçüldü, deneyde kullanılmadı)

Kayıpsız sıkıştırma (blosc2 + zstd + byte shuffle), gerçek eğitim tensörlerinde, tek makinede ölçüldü:

| Tensör | Sıkıştırma oranı |
|--------|------------------|
| Aktivasyon, gradyan, logits | 1.16–1.23 (yani %15–20 küçülme) |
| Embedding çıktısı | 12.9 |

- **Ne zaman kazandırır?** Sıkıştırma + açma süresine göre eşik ~120 MB/s (1 thread). Link bundan yavaşsa kazandırır.
- 1G'de (117 MB/s) başa baş, 2.5G'de zarar. 100M'de ise ~%15 kazanç beklenirdi.
- Karar (K-052): sadece embedding çıktısı sıkıştırılır. Ama Y2'de embedding yerine token gönderildiği (K-056) ve Y1'de embedding hiç gönderilmediği için, deneylerde sıkıştırma fiilen devre dışıydı.
- 100M koşularında sıkıştırma denenmedi (zaman yetmedi).

## 11. Yapılmayanlar ve sınırlamalar (raporda dürüstçe yazılmalı)

| Konu | Durum | Neden |
|------|-------|-------|
| 2.5G ağ | Yok | 2.5G kartı sadece bir makinede var. Tahminlere göre crossover'ın görüneceği yer burasıydı |
| 3–4 makinede 1G | Yok | 2 laptop'ta ethernet yok, USB adaptörler 100M. Büyük ve XL sadece 2 makinede ölçüldü |
| Tekrarlar (±) | Yok | Her ölçüm tek koşu. Tek makinede tekrarlı ölçümlerde sapma ~%1 çıkmıştı, bu bir miktar güven veriyor |
| Süre dağılımı (hesap / serileştirme / iletişim / bekleme ayrı ayrı) | Kısmen | JSONL log altyapısı yazıldı ama eğitim koduna bağlanmadı. Y1'de sadece hesap ve bekleme ayrımı var. Aktarılan bayt ölçülmedi |
| Resilience (kopma, katılma, ana düğüm çökmesi) | Kod ve testler var, gerçek ağda denenmedi | Zaman. Deneyde Fedora bir kez gerçekten düştü: sistem zaman aşımıyla hatayı yakaladı ve koşuyu durdurdu; diğer koşular etkilenmedi |
| Dağıtık crossover mikro benchmark (n) | Yok | Sadece tek makine (m) ölçüldü |
| Sıkıştırmanın ağda etkisi | Yok | §10 |
| Tailnet / internet üzerinden eğitim | Yok | Planda vardı, LAN'a geçildi. Tahmin: internette XL Y2 5000 adım ~22 saat sürerdi |
| Transformer, data parallelism, GPU | Yok | Opsiyoneldi |
| CPU farkları | Göz ardı edildi | Kapsam dışı (K-003). Fedora ve Mac'in CPU ölçümü yapılmadı |

## 12. Sonuç (raporun kapanışı için)

1. Pipeline (Y1) ve tensor parallel (Y2) model bölmeyi sıfırdan yazdık. İkisi de, 4 farklı makinede ve farklı işletim sistemlerinde (Debian, Ubuntu, Fedora, macOS), tek makinedeki autograd ile **bit düzeyine yakın aynı** sonucu veriyor.
2. Sıradan laptop'lar ve 1G ağda dağıtık eğitim tek makineyi geçemedi. Ama model büyüdükçe fark kapanıyor: Küçük'te 7× yavaş, XL'de %9 yavaş. Crossover 2 makine ve 1G için XL'in hemen üstünde.
3. Darboğaz model ve ağa göre değişiyor:
   - Küçük modelde iletişim ve sabit gecikme baskın.
   - Büyük modelde Y1'in sorunu ağ değil: küçük micro-batch'lerin verimsizliği ve pipeline balonu.
   - Y2 her katmanda tüm girdiyi yayınladığı için daha çok veri taşıyor.
   - Yavaş tek bir link (100M) bütün sistemi kendi hızına çekiyor. Düğüm eklemek bir şey kazandırmıyor.
4. Pratik ders: dağıtık eğitimde ağın en yavaş halkası ve makinelerin güç modu sonucu doğrudan belirliyor. Hesap bölmek kendi başına verimli (4'e bölmek 4.2–4.8× hızlandırıyor); kazancı yiyen şey iletişim ve senkronizasyon.

**Gelecek çalışma:**
- 2.5G ya da daha hızlı ağ.
- Y2'de ring all-reduce (ana düğüm darboğazını kaldırır, tahmini 2.5G'de XL ~0.14 sn/adım).
- Daha büyük micro-batch'ler ve daha çok micro-batch ile balonun küçültülmesi.
- Asenkron pipeline (PipeDream).
- Yavaş linklerde sıkıştırma.
- Daha geniş modeller (H ≥ 4096).

## 13. Sunum için önerilen akış (~12–15 slayt)

1. **Başlık:** proje adı, ekip.
2. **Problem:** model tek makineye sığmayınca bölünür; bedel iletişim. Soru: crossover nerede?
3. **Yöntemler:** B0, B1, Y1, Y2 tek slaytta. Y1 zincir ve Y2 yıldız çizimleri (§4'teki diyagramlar).
4. **Y1 ayrıntı:** pipeline, micro-batch, durmayan akış.
5. **Y2 ayrıntı:** kolon/satır bölme, yayınla-topla.
6. **Model ve veri:** 4 model tablosu, TinyStories, sabit ayarlar.
7. **Sistem:** mimari (ana düğüm + worker'lar, HTTP, kuyruk), araçlar, 284 test.
8. **Deney düzeni:** 4 laptop, switch, ağ tablosu. 100M sorunu ve matrisin buna göre daraltılması.
9. **Sonuç 1, doğruluk:** val loss tablosu (hepsi aynı) + `loss_curves.png`.
10. **Sonuç 2, hız:** `time_by_model.png` + hız tablosu.
11. **Sonuç 3, crossover yönü:** `size_vs_time.png`. "Küçük 7× → XL 1.09×".
12. **Sonuç 4, darboğaz:** Y1 hesap/bekleme tablosu, micro-batch ödünleşimi.
13. **Sonuç 5, yavaş link:** `nodes_effect.png`. 100M'de bekleme hesabın 25–40 katı.
14. **Sınırlamalar:** §11'den kısa liste.
15. **Sonuç ve gelecek çalışma:** §12.

Sunumda iyi gidecek anekdotlar: güç modu yüzünden 2–3 kat yavaşlama; tek bir yavaş adaptörün bütün sistemi yavaşlatması; elle yazılmış kodun autograd ile 4–5 haneye kadar aynı sonucu vermesi.

## 14. Grafikler ve dosyalar

Ölçüm sonuçları repoda, `runs/` altında. Sadece model checkpoint'leri (`.pt`, 5.6 GB) git'te yok; rapor ve sunum için gerekmez.

| Dosya | İçerik |
|-------|--------|
| `runs/matrix/analysis/report.md` | 1000 adım: bütün tablolar (hız, val farkı, Y1 yük) |
| `runs/matrix/analysis/time_by_model.png` | Model × yöntem süre karşılaştırması |
| `runs/matrix/analysis/size_vs_time.png` | Model boyutu vs süre (crossover yönü) |
| `runs/matrix/analysis/nodes_effect.png` | Düğüm sayısının etkisi (100M) |
| `runs/matrix/analysis/loss_curves.png` | Loss eğrileri (1000 adım) |
| `runs/full5k/analysis/loss_curves.png` | Loss eğrileri, 5000 adım, yöntemler üst üste. Doğruluk slaytı için en iyisi |
| `runs/full5k/analysis/report.md` | 5000 adım tabloları |
| `runs/matrix/analysis/summary.csv`, `runs.csv` | Ham tablo, kendi grafiğini çizmek için |
| `runs/lan/20261210-115706/report.md` | Ağ testi raporu |
| `runs/micro/` | Micro-batch 2 koşuları (analiz raporunda yok, sayılar §9.2'de) |

Mimari diyagramlar için: `memory/08-mimari.md` (Y1 ve Y2 çizimleri, endpoint listesi).
