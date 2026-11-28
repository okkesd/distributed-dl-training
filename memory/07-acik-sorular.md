# 07 — Açık Sorular

Format: `S-xxx` — soru. Seçenekler / öneri. İlgili görev.

## Açık

- **S-002** — Y2'de ağırlıklar ana düğüme ne sıklıkla senkronlanır: her adım mı, N adımda bir mi? → F7.3
- **S-003** — Y2'de pipeline kullanılacak mı? → F7.3
- **S-005** — Doğruluk toleransı. Öneri: fp32, `torch.allclose(rtol=1e-4, atol=1e-5)`; toplama sırası farkları için. → F2.6
- **S-007** — Kablosuz LAN denemesi yapılacak mı? Yapılırsa ne zaman, kimin cihazlarıyla? → F12.5
- **S-009** — Y2 bölme şekli. Öneri (`08`): ardışık iki Linear için önce kolon bölme, sonra satır bölme. Böylece katman çifti başına tek toplama yapılır. → F3.2
- **S-010** — Health check aralığı, istek timeout süresi, retry sayısı. → F1.6, F9.1
- **S-014** — Sıkıştırma ne zaman açılır: her zaman, hiç, boyut eşiği üstünde? → F8.3
- **S-020** — Gerçek ağ ölçümünden (F1.8, `iperf3`) sonra karar verilecek: (a) dağıtık koşularda adım sayısı, özellikle XL için (öneri: XL dağıtıkta 1000 adım); (b) LAN testi (F12.5) zorunlu kapsama alınacak mı. Tahminler `09` → "XL dağıtık süre tahmini". → F1.8, F12.5
- **S-015** — Checkpoint sıklığı ve formatı (`torch.save` + run metadata + momentum durumu). → F4.4

## Çözülenler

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
