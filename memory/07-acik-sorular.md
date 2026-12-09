# 07 — Açık Sorular

Format: `S-xxx` — soru. Seçenekler / öneri. İlgili görev.

## Açık

- **S-002** — Y2'de ağırlıklar ana düğüme ne sıklıkla senkronlanır: her adım mı, N adımda bir mi? → F7.3
  - İlk yıldız koşuları için öneri: tam worker ağırlıkları yalnızca istenen checkpoint'lerde ve son çıktı alınırken çekilsin. K-056 uyarınca embedding kopyası her adım güncellensin. Gerçek koşuda checkpoint aktarım süresi ölçülsün.
- **S-003** — Y2'de pipeline kullanılacak mı? Öneri (2026-12-03): batch c=2-4 parçaya bölünür, parçalar katman çiftlerinden bağımsız akar. Ana düğümün gönderimi, worker hesabı ve geri dönüş örtüşür; çift süresi `gönder + hesap + al` → yaklaşık `max(üçü) + (toplam − max)/c`. Bedel: c kat istek, küçük matris pahalı (D-13). Worker tarafı `(step, micro)` anahtarıyla hazır. → F7.3
  - İlk karşılaştırma için öneri: mevcut tek batch'li yıldız akışı kullanılsın. Pipeline'a, aynı koşullarda ölçülen süre ve B0 doğruluk karşılaştırmasıyla karar verilsin.
- **S-007** — Kablosuz LAN denemesi yapılacak mı? Yapılırsa ne zaman, kimin cihazlarıyla? Seçenekler: (a) aynı yerde aynı Wi-Fi (Tailscale aynı ağda doğrudan LAN yolunu kullanır; Wi-Fi ortak hava, 4 cihaz bant genişliğini paylaşır); (b) telefon hotspot (muhtemelen en yavaş, bazı telefonlar cihazlar arası trafiği engeller); (c) ucuz gigabit switch + kablo (USB-Ethernet adaptör gerekebilir, statik IP). Öneri: önce (a)'yı `iperf3` ile ölç, yetmezse (c). Aday: 2.5G switch (TP-Link TL-SG105-M2, ~2.200 TL). Ökkeş'in kartı 2.5GbE (RTL8125). Y2 yıldızda darboğaz ana düğümün portu: ana düğüm 2.5G ise worker'lar 1G olabilir. Tahmin XL Y2 (monolit güncel ~0.24 sn/adım): 2.5G yıldız ~0.25-0.4, 2.5G ring ~0.14, 1G yıldız ~0.45-0.8. **2026-12-02: 2.5G switch alındı, kablolar var (10G). Kartlar: Ökkeş 2.5G, bir bilgisayar 1G, üçüncüsü bilinmiyor.** Tahmin `09` → "LAN tahmini". → F12.5
- **S-010** — Health check aralığı. Öneri (Selin, 2026-12-05, F1.6'da varsayılan, parametre): health 2 sn aralık, 1 sn timeout, üst üste 3 kaçırma → ölü (~6-7 sn'de fark edilir); worker kayıt denemesi 2 sn'de bir. → F1.6
  - Eğitim isteklerinin timeout ve retry kısmı F9.1 için K-060'ta belirlendi. Sağlık kontrolü aralığı açık.
  - Kurtarma (F9.3-F9.5) önerisi (Selin, 2026-12-10, parametre): `--recover` varsayılan 0 (kapalı, ölçüm koşularını etkilemesin), deneylerde açılacaksa 3. Yedek yoksa ölü worker 60 sn beklenir (`--recover-wait`). Worker ana düğümü 2 sn'de bir yoklar, 3 kaçırmada kayıp sayar (health ile aynı). Kurtarmalı koşunun süresi kaybolan adımları içermez, `summary.json` `recovery` alanına bakılır.
- **S-020** — Gerçek ağ ölçümünden (F1.8, `iperf3`) sonra karar verilecek: (a) dağıtık koşularda adım sayısı, özellikle XL için (öneri: XL dağıtıkta 1000 adım); (b) LAN testi (F12.5) zorunlu kapsama alınacak mı. Tahminler `09` → "XL dağıtık süre tahmini". → F1.8, F12.5
- **S-015** — Checkpoint sıklığı ve formatı (`torch.save` + run metadata + momentum durumu). → F4.4
  - İlk koşular için öneri: otomatik kayıt varsayılan olarak kapalı kalsın, ölçümlü koşularda `--checkpoint-every` açıkça verilsin. Mevcut sürümlü dosya adım, plan, ağırlık, momentum, koşu yapılandırması ve batch RNG durumunu saklar. Ortak aralık, kayıt süresi ve kabul edilen yeniden eğitim miktarı ölçüldükten sonra seçilsin.
- **S-021** — Y1 ve Y2 çok büyük matrislerde bile crossover göstermezse data parallelism (K-006, F12.6) öne alınacak mı? Not: her adım gradyan ortalaması XL'de ~176MB/adım, Y2'den (~78MB) kötü. Sadece K adımda bir model ortalaması (local SGD) ile kazanır; sonuç B0 ile birebir aynı olmaz. → F10.6, F12.6
- **S-022** — Y2'de toplama ana düğümde mi (yıldız, K-009), worker'lar arası ring all-reduce ile mi? Ring'de her düğüm toplamın tamamını alır, sonraki katmana broadcast gerekmez, ana düğüm darboğaz olmaz. XL: ana düğüm adım başı ~39MB gönder + ~39MB al (yıldız) → düğüm başı ~22MB + ~22MB (ring). Topoloji yıldızdan tam bağlıya döner. Örnek H=8192, 2.5G, katman çifti ileri+geri: yıldız ~471 ms, ring ~215 ms, monolit 543 ms. Ring tur başına RTT öder (all-reduce başına 6 tur): LAN'da önemsiz, internette pahalı. Karar F7'ye gelince verilecek (Ökkeş). Seçenek F3'te hazır (2026-12-02): `plan_y2(..., topology="a2a")`, `--method y2sim --topology a2a`; doğrudan reduce-scatter + all-gather, B0 testi geçiyor. N=3'te tur sayısı yıldızla aynı (2), toplam trafik aynı, ana düğüm yükü %33 az (XL çift sınırı: 7.3 → 4.9 MB gönder). Önce yıldız, sonra a2a denenir. → F7, F10.6
- **S-023** — HTTP/serileştirme yavaş kalırsa iletim katmanı Rust/C'de veya ham TCP ile yazılır mı? Hesap iki tarafta da torch (C++), karşılaştırma bozulmaz; raporda belirtilir. Önce ölç (F1.8, F8.2), sonra Python içi çözümleri dene (sıfır kopya `torch.frombuffer`, ham socket). → F5, F8
- **S-024** — Network yükü hâlâ fazlaysa XXL yerine "XL-geniş" (aynı ~46M parametre, daha az ama daha geniş katman) kullanılır mı? Y2'de iletişim ∝ katman sayısı × genişlik, hesap ∝ katman sayısı × genişlik². Aynı parametrede genişlik artınca iletişim düşer. Yıldız, ana düğüm adım başı gönderim (tahmin): XL ~39MB, 5796 ×2 ~24MB, 21504 ×1 ~6MB. Bedeli: Y1 için kötü (az stage, dengesiz), val loss farklı olabilir. → F12.8, F10.6
- **S-026** — Parça ataması düğüm profiline (CPU hızı, ağ hızı) göre yapılacak mı? Opsiyon F3'te hazır (2026-12-02): `NodeProfile(gflops, mb_s)`, `plan_y1(..., nodes=)`, `plan_y2(..., nodes=)`. Y1: stage sınırları ve worker sırası birlikte seçilir; yavaş linkli düğüm zincir sonuna (son link sadece logits), yavaş CPU'ya küçük stage. Y2: parça boyutu gflops ile orantılı; ağ hızı Y2 parçasını değiştirmez (her worker girdinin tamamını alır). Profil verilmezse planlar eşit (K-047, K-048). Ölçüm kaynağı: gflops `/setup`'ta kısa matmul benchmark'ı, mb_s F1.8. → F4.5
- **S-027** — Batch 256 → 512'ye çıkılacak mı (K-030)? Ölçüm (B1, örnek başı µs, 4 thread): verim 256'da doyuyor, 512 %4-7 hızlı, 1024 kazanç yok. Micro-batch 64 pahalı (256'ya göre 1.36-1.64×): y1sim tek makinede B0'dan ~%35 yavaş. 512 + micro 4×128: Y1 hesabı XL'de ~%20 düşer, sabit yük (RTT, HTTP) örnek başı yarıya iner; iletişim/hesap oranı değişmez. Bedel: K-030, B0/B1 ölçümleri ve lr taraması yenilenir. Gece ölçümü yapıldı (2026-12-04, sonuç `09` "Gece ölçümü b512"): B1 örnek başı kazanç Küçük/Orta/Büyük %0-3, XL ~%11; Y1 micro 128, 64'ten %30-39 ucuz; lr taramasında b512 için 0.1 seçildi (üst uç). Risk: y1sim XL b256 lr 0.1'de patladı, b512 lr 0.1 Y1 XL'de 300 adımda sorunsuz. Karar ilk LAN ölçümünden (F6/F7) sonra. → K-030, F10
- **S-028** — Serileştirme kopyaları azaltılacak mı? Gönderme: `tobytes()` kopyası; httpx `memoryview` kabul etmez, `[memoryview]` listesi (chunked) ile kopyasız gider mi denenmeli. Alma: `request.body()` parçaları birleştirir (kopya), `decode`'daki `bytearray(body)` ikinci kopya. Ölçülen kopya yükü ~0.7 ms/MB (D-09), 2.5G'de aktarım ~3.4 ms/MB → ~%20. Ham TCP'de (S-023) `sendall(memoryview)` + `recv_into` ile kullanıcı alanında kopya kalmaz. → F1.2, F8
- **S-029** — Y1 gönderimde 202 beklemesi. Gönderme thread'i her mesajda 202'yi bekler, bu sürede hat boş. Bekleme = RTT + alıcının `decode` süresi. LAN'da mesaj başı ~1-2 ms (XL 3.7 MB aktarım ~13 ms → ~%10); tailnet'te RTT 126 ms ise worker başı adımda 8 mesaj × 126 ms ≈ 1 sn. Seçenekler: (a) alıcı 202'yi `decode`'dan önce döner, `decode` hesap thread'inde (ucuz); (b) forward ve backward için ayrı gönderme thread'i (birinin 202 beklemesi diğerini durdurmaz, ama aynı upload'u paylaşırlar); (c) ham TCP akışı, mesaj başı onay yok, hata bağlantı kopmasıyla anlaşılır (S-023). → F6, S-023
- **S-030** — Jumbo frame (MTU 9000): switch ve kartlar destekliyor mu? Kazanç: başlık payı ~%5 → ~%1, paket sayısı ~6 kat az (kesme/CPU yükü düşer). Switch özelliklerine sonra bakılacak (Ökkeş). → S-007, F12.5

## Çözülenler

- **S-005** — Doğruluk toleransı? → K-046
- **S-009** — Y2 bölme şekli? → K-048 (geçici)

- **S-006** — Tailscale hesabı? → K-032
- **S-012** — Görev atamaları? → K-036
- **S-016** — Join'de yeniden bölme? → K-034
- **S-018** — Sunum/demo? → K-033
- **S-001** — Tam eğitim mi, sabit adım mı? → K-029
- **S-004** — Optimizer? → K-030
- **S-008** — Batch, micro-batch, lr, seed? → K-030
- **S-011** — Ana düğüm hangi bilgisayar? → K-025
- **S-013** — Thread sayısı? → K-031
- **S-017** — Y1 stage'ler arası iletim şekli? → K-027 (F6.1'de karar verilecek)
- **S-019** — Y1'de ana düğüm stage alır mı? → K-026
- **S-025** — Y1 worker kuyruğu, yavaş stage? → K-050
- **S-014** — Sıkıştırma ne zaman açılır? → K-052
