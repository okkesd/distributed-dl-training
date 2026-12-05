# 02 — Çalışma Kuralları

## Memory

1. Memory tek kaynaktır. Bir bilgi başka yerde (WhatsApp, sözlü) kararlaştırıldıysa buraya yazılmadan geçerli sayılmaz.
2. Herkes günceller. Memory değişiklikleri de PR ile main'e girer. Kod PR'ı ile aynı PR'da olabilir.
3. Sadece ilgili satırı/bölümü değiştir. Dosyayı baştan yazma, düzenini değiştirme (conflict çıkarır).
4. Tarih formatı: `YYYY-MM-DD`.
5. Dil Türkçe, sade ve direkt. Gereksiz açıklama yok.

### Görevler (`05-gorevler.md`)

- Göreve başlayınca: durum `Devam`, kişi adın.
- PR açınca: durum `İncelemede`, PR linki.
- Merge olunca: durum `Bitti`.
- Takılırsan: durum `Bloke`, nedenini not sütununa yaz.
- Durum değerleri: `Yapılacak` · `Devam` · `İncelemede` · `Bitti` · `Bloke` · `İptal`
- Yeni alt görev gerekiyorsa ilgili fazın sonuna sıradaki numarayla ekle. Numaralar değiştirilmez.

### Kararlar (`06-kararlar.md`)

- Yeni karar: ilgili bölümün sonuna, sıradaki boş `K-xxx` numarasıyla eklenir. Tarih, karar veren, karar, gerekçe.
- Eski karar silinmez. Değişirse eski karara `~~Geçersiz~~ → K-yyy` yazılır.

### Açık sorular (`07-acik-sorular.md`)

- Yeni soru: sıradaki `S-xxx` numarası.
- Çözülünce: karar `06`'ya yazılır, soru "Çözülenler" bölümüne taşınır ve `→ K-xxx` eklenir.

## Git

1. Repo GitHub'da. `main`'e doğrudan push yok.
2. Branch: `isim/konu` (ör. `okkes/model-split`, `selin/health-check`). İsimler: `selin`, `rabia`, `cagatay`, `okkes`.
3. Her iş PR ile main'e girer. En az 1 kişinin onayı gerekir.
4. Birbirine bağlı görevler aynı PR'da toplanabilir (ör. F2.1-F2.6). PR açıklamasında görev numaraları yazılır. Her alt görevde PR açmak gerekmez.
5. Çalışmaya başlamadan önce main'den güncelle.
6. Commit mesajı Türkçe, kısa, ne yapıldığını söyler.

## Kod

1. Paket yönetimi `uv`. Python 3.11. Bağımlılık `uv add` ile eklenir, `uv.lock` commit edilir.
2. Değişken, fonksiyon, dosya isimleri İngilizce. Yorumlar, loglar, çıktılar Türkçe.
3. Tek kod tabanı. Rol argümanla seçilir: `--role master|worker`.
4. Veri dosyaları, `.cache/`, checkpoint'ler, loglar ve sonuç ham verisi git'e girmez.
5. Ölçüm kodu süreyi `time.perf_counter_ns()` ile ölçer. Makineler arası timestamp karşılaştırılmaz (K-011).
6. Yeni hesap kodu, B0 ile doğruluk testi olmadan merge edilmez.
7. Worker ve ana düğüm endpoint'leri kişi/alan bazlı ayrı dosyalarda `APIRouter` olarak yazılır. `worker/app.py` ve ana düğüm uygulaması sadece router'ları `include_router` ile ekler, içine endpoint yazılmaz. Gerekçe: aynı dosyada çalışan kişiler arasında merge conflict çıkmaz.
   | Dosya | Endpoint'ler | Sahip |
   |-------|--------------|-------|
   | `worker/health.py` | `/health`, `/info` | Selin |
   | `worker/weights.py` | `/setup`, `/weights` | Rabia - Çağatay |
   | `worker/compute.py` | `/forward`, `/backward`, `/step` | Ökkeş |
   | `master/registry.py` | `/register`, `/health`, `/workers` | Selin |
   | `master/results.py` | `/result` | Ökkeş |
   | `master/alerts.py` | `/alert` | Ökkeş |
   | `net/endpoints.py` | `/net/ping`, `/net/sink`, `/net/measure` (worker ve ana düğüm) | Selin |
   Yeni endpoint grubu gerekiyorsa yeni dosya açılır, tabloya eklenir.

## Claude ile çalışma

- Claude oturumu başında `memory/00-README.md` okunur.
- Claude da bu kurallara uyar. Claude'un yaptığı memory değişiklikleri de PR ile girer.
