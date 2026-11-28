# 03 — Ekip

| Kişi | Branch öneki | Sorumluluk alanı | Görevler |
|------|--------------|------------------|----------|
| Ökkeş | `okkes/` | Kurulum, model, hesap çekirdeği, Y1, entegrasyon, deneyler. Ana düğüm. | F0, F2 (F2.3 hariç), F3, F5, F6, F11.3, F12.1-4 |
| Rabia | `rabia/` | Server, serileştirme, ağırlık gönderme, sıkıştırma, Y2 iletişimi | F1.1-3, F4.1-2, F7, F8 |
| Çağatay | `cagatay/` | Server, HTTP client, checkpoint, timeout/retry, Y2 iletişimi | F1.1, F1.3-4, F4.3-4, F7, F9.1-2, F9.6 |
| Selin | `selin/` | Sistem bilgisi, health, kayıt, ağ ölçümü, log altyapısı, resilience, deney koşturucu, analiz | F1.5-8, F2.3, F9.3-6, F10.1, F10.5, F11.1 |

- Ortak dağıtık eğitimler (F10.2-4): ekip. Koordinasyon Ökkeş. Herkesin worker'ı açık olmalı, zaman önceden ayarlanır.
- Rapor (F11.2) ve sunum (F11.4): herkes kendi alanını yazar.
- Ana düğüm: Ökkeş'in bilgisayarı (K-025).

## Arayüz sahipliği

Başkalarının kullandığı kodun sahibi. Değişiklik sahibine sorulur.

| Arayüz | Sahip | Kullanan |
|--------|-------|----------|
| Tensör encode/decode (F1.2) | Rabia | Herkes |
| HTTP client (F1.4) | Çağatay | Ökkeş, Rabia, Selin |
| JSONL logger (F2.3) | Selin | Herkes |
| Model parçası + forward/backward API (F3, F5) | Ökkeş | Rabia, Çağatay |
| Worker kaydı ve health (F1.6-7) | Selin | Ökkeş, Çağatay |
