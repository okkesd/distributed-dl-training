# LAN raporu — 2026-12-07 15:33

## Düğümler

| Ad | IP | CPU | Çekirdek | RAM GiB | OS | Kart | Hız Mb/s | MTU |
|----|----|-----|----------|---------|----|------|----------|-----|
| debian | 10.10.0.1 | 12th Gen Intel(R) Core(TM) i5-12500H | 16 | 23.2 | Linux-6.12.95+deb12-amd64-x86_64-with-glibc2.36 | enp3s0 | 2500 | 1500 |
| cagatay-Nitro-ANV15-51 | 10.10.0.2 | 13th Gen Intel(R) Core(TM) i7-13620H | 16 | 15.3 | Linux-7.0.0-44-generic-x86_64-with-glibc2.39 | enp63s0 | 1000 | 1500 |

## Kurulum kontrolü

- ✗ Python: {'debian': '3.11.2', 'cagatay-Nitro-ANV15-51': '3.11.9'}
- ✓ torch: 2.15.0+cpu
- ✓ git commit: 9d14be4
- ✓ uv.lock: 5ade045e5e91
- ✗ commit edilmemiş değişiklik: debian
- ✓ little-endian (D-02): hepsi

## HTTP RTT, ms (medyan, port 8000)

| ↓ gönderen / alan → | debian | cagatay-Nitro-ANV15-51 |
|---|---|---|
| debian | — | 1.759 |
| cagatay-Nitro-ANV15-51 | 0.808 | — |

## Ham TCP tek yön, MB/s (1G ≈ 117, 2.5G ≈ 294)

| ↓ gönderen / alan → | debian | cagatay-Nitro-ANV15-51 |
|---|---|---|
| debian | — | 118 |
| cagatay-Nitro-ANV15-51 | 117 | — |

## Çift yönlü (aynı anda iki yön), MB/s (D-07)

- debian<>cagatay-Nitro-ANV15-51: debian>cagatay-Nitro-ANV15-51 117, cagatay-Nitro-ANV15-51>debian 117

## HTTP (FastAPI, gövde tamamı okunur) — D-08, D-09

| Yön | Sabit yük ms (64 KB) | Verim MB/s (4→16 MB) | Ham TCP MB/s | 64 KB ms | 1024 KB ms | 4096 KB ms | 16384 KB ms |
|---|---|---|---|---|---|---|---|
| debian>cagatay-Nitro-ANV15-51 | 1.305 | 114.1 | 118 | 1.305 | 10.034 | 37.562 | 147.823 |
| cagatay-Nitro-ANV15-51>debian | 1.049 | 113.1 | 117 | 1.049 | 9.422 | 36.858 | 148.102 |
