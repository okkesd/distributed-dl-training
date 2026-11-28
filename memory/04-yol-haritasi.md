# 04 — Yol Haritası

Teslim: **2026-12-10**. Ara teslim yok. Toplam 12 gün.

## Milestone'lar

| M | Tarih | Hedef | Fazlar | Bitti sayılma şartı |
|---|-------|-------|--------|---------------------|
| M0 | 2026-11-30 | Altyapı hazır | F0, F1, F2 | İki bilgisayar tailnet üzerinden tensör alıp veriyor. B0 ve B1 çalışıyor, doğruluk testi geçiyor. |
| M1 | 2026-12-02 | Model bölünmüş, worker hesap yapıyor | F3, F4, F5 | Bölünmüş model ağsız simülasyonda B0 ile aynı sonucu veriyor. Worker /forward ve /backward çalışıyor. |
| M2 | 2026-12-04 | İki yöntem uçtan uca çalışıyor | F6, F7, F8 | Küçük MLP Y1 ve Y2 ile tailnet üzerinde eğitiliyor, doğruluk testi geçiyor. Sıkıştırma kararı verildi. |
| M3 | 2026-12-06 | Sistem dayanıklı | F9 | Worker kill, join ve ana düğüm restart senaryoları doğru sonuçla bitiyor. |
| M4 | 2026-12-08 | Deneyler bitti | F10 | Küçük, Orta, Büyük × B1, Y1, Y2 ölçümleri alındı, loglar birleştirildi. |
| M5 | 2026-12-09 | Rapor hazır | F11 | Rapor, grafikler, sunum tamam. |
| M6 | 2026-12-10 | **Teslim** | — | — |

Opsiyonel işler (F12) sadece ilgili milestone erken biterse başlar.

## Akış

```
28-30 Kas   F0 Kurulum ──┬── F1 İletişim ───────────┐
                         └── F2 Model + baseline ───┤
01-02 Ara   F3 Bölme ── F5 Worker hesap ── F4 Ağırlık dağıtımı
03-04 Ara   F6 Y1 dağıtık eğitim  ║  F7 Y2 dağıtık eğitim  ║  F8 Sıkıştırma
05-06 Ara   F9 Resilience
07-08 Ara   F10 Deneyler
09 Ara      F11 Rapor
10 Ara      TESLİM
```

## Kritik yol

`F1 (iletişim) → F4 (ağırlık dağıtımı) → F5 (worker hesap) → F6/F7 (uçtan uca) → F10 (deneyler) → F11 (rapor)`

Kritik yoldaki bir görev bir günden fazla gecikirse önce opsiyonel işler, sonra tekrar sayısı (K-016) kesilir.

## Paralel çalışılabilecekler

- F1 (Rabia, Çağatay, Selin) ile F2-F3 (Ökkeş) birbirini beklemez.
- F6 ve F7 ayrı kişilerce paralel yapılabilir.
- F8 (sıkıştırma) F1.2 (serileştirme) bittikten sonra bağımsız ilerler.
- F10.1 (deney koşturucu) ve F10.5 (analiz scriptleri) F6/F7 beklenmeden yazılabilir.
