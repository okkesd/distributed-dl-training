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
| m | — | 0.41 | 0.544 |
| w1 | 0.692 | — | 0.46 |
| w2 | 0.422 | 0.393 | — |

## Ham TCP tek yön, MB/s (1G ≈ 117, 2.5G ≈ 294)

| ↓ gönderen / alan → | m | w1 | w2 |
|---|---|---|---|
| m | — | 8755 | 9075 |
| w1 | 9421 | — | 9635 |
| w2 | 9431 | 9469 | — |

## Çift yönlü (aynı anda iki yön), MB/s (D-07)

- m<>w1: m>w1 7896, w1>m 7575
- m<>w2: m>w2 7839, w2>m 7937
- w1<>w2: w1>w2 7772, w2>w1 7551

## Yıldız: m tüm worker'larla aynı anda, MB/s (D-25)

- gönder: toplam 15648 — up 127.0.0.1:8211 7838, up 127.0.0.1:8221 7810
- al: toplam 16038 — down 127.0.0.1:8211 8039, down 127.0.0.1:8221 7999
- ikisi: toplam 15951 — up 127.0.0.1:8221 4818, up 127.0.0.1:8211 3423, down 127.0.0.1:8211 3333, down 127.0.0.1:8221 4377

## HTTP (FastAPI, gövde tamamı okunur) — D-08, D-09

| Yön | Sabit yük ms | Verim MB/s | Ham TCP MB/s | 64 KB ms | 1024 KB ms | 4096 KB ms | 16384 KB ms |
|---|---|---|---|---|---|---|---|
| m>w1 | -0.348 | 1091.9 | 8755 | 0.667 | 0.876 | 1.896 | 15.397 |
| w1>m | -0.435 | 1088.2 | 9421 | 0.641 | 0.793 | 1.74 | 15.382 |
| m>w2 | -0.423 | 1047.2 | 9075 | 0.807 | 0.659 | 1.932 | 16.001 |
| w2>m | -0.199 | 1094.2 | 9431 | 0.595 | 1.232 | 2.069 | 15.493 |
