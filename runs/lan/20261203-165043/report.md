# LAN raporu — 2026-12-03 16:50

## Düğümler

| Ad | IP | CPU | Çekirdek | RAM GiB | OS | Kart | Hız Mb/s | MTU |
|----|----|-----|----------|---------|----|------|----------|-----|
| m | 127.0.0.1 | 12th Gen Intel(R) Core(TM) i5-12500H | 16 | 23.2 | Linux-6.12.95+deb12-amd64-x86_64-with-glibc2.36 | lo | None | 65536 |
| w1 | 127.0.0.1 | 12th Gen Intel(R) Core(TM) i5-12500H | 16 | 23.2 | Linux-6.12.95+deb12-amd64-x86_64-with-glibc2.36 | lo | None | 65536 |
| w2 | 127.0.0.1 | 12th Gen Intel(R) Core(TM) i5-12500H | 16 | 23.2 | Linux-6.12.95+deb12-amd64-x86_64-with-glibc2.36 | lo | None | 65536 |

## Kurulum kontrolü

- ✓ Python: 3.11.2
- ✓ torch: 2.15.0+cpu
- ✓ git commit: f7c034a
- ✓ uv.lock: 4b5aa6cf32e8
- ✗ commit edilmemiş değişiklik: m, w1, w2
- ✓ little-endian (D-02): hepsi

## HTTP RTT, ms (medyan, port 8000)

| ↓ gönderen / alan → | m | w1 | w2 |
|---|---|---|---|
| m | — | 0.772 | 0.574 |
| w1 | 0.699 | — | 0.41 |
| w2 | 0.522 | 0.4 | — |

## Ham TCP tek yön, MB/s (1G ≈ 117, 2.5G ≈ 294)

| ↓ gönderen / alan → | m | w1 | w2 |
|---|---|---|---|
| m | — | 9330 | 9238 |
| w1 | 9572 | — | 9510 |
| w2 | 8895 | 8754 | — |

## Çift yönlü (aynı anda iki yön), MB/s (D-07)

- m<>w1: m>w1 7027, w1>m 6399
- m<>w2: m>w2 6582, w2>m 6743
- w1<>w2: w1>w2 7481, w2>w1 7485

## Yıldız: m tüm worker'larla aynı anda, MB/s (D-25)

- gönder: toplam 14977 — m>w1 7448, m>w2 7529
- al: toplam 15778 — w2>m 7943, w1>m 7834
- ikisi: toplam 15754 — m>w1 4994, m>w2 3600, w1>m 3286, w2>m 3874

## HTTP (FastAPI, gövde tamamı okunur) — D-08, D-09

| Yön | Sabit yük ms (64 KB) | Verim MB/s (4→16 MB) | Ham TCP MB/s | 64 KB ms | 1024 KB ms | 4096 KB ms | 16384 KB ms |
|---|---|---|---|---|---|---|---|
| m>w1 | 0.557 | 936.9 | 9330 | 0.557 | 0.943 | 1.953 | 15.384 |
| w1>m | 0.448 | 951.5 | 9572 | 0.448 | 0.791 | 3.143 | 16.367 |
| m>w2 | 0.591 | 926.0 | 9238 | 0.591 | 0.662 | 1.91 | 15.499 |
| w2>m | 0.809 | 1022.4 | 8895 | 0.809 | 0.889 | 3.128 | 15.435 |
