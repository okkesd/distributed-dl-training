# LAN raporu — 2026-12-10 11:57

## Düğümler

| Ad | IP | CPU | Çekirdek | RAM GiB | OS | Kart | Hız Mb/s | MTU |
|----|----|-----|----------|---------|----|------|----------|-----|
| debian | 10.10.0.1 | 12th Gen Intel(R) Core(TM) i5-12500H | 16 | 23.2 | Linux-6.12.95+deb12-amd64-x86_64-with-glibc2.36 | enp3s0 | 2500 | 1500 |
| cagatay-Nitro-ANV15-51 | 10.10.0.2 | 13th Gen Intel(R) Core(TM) i7-13620H | 16 | 15.3 | Linux-7.0.0-44-generic-x86_64-with-glibc2.39 | enp63s0 | 1000 | 1500 |
| fedora | 10.10.0.3 | 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz | 8 | 15.4 | Linux-6.19.14-108.fc42.x86_64-x86_64-with-glibc2.41 | enp0s20f0u2u5c2 | 100 | 1500 |
| My-MacBook-Air.local | 10.10.0.4 | Apple M1 | 8 | 8.0 | macOS-15.8.2-arm64-arm-64bit | None | None | None |

## Kurulum kontrolü

- ✗ Python: {'debian': '3.11.2', 'cagatay-Nitro-ANV15-51': '3.11.9', 'fedora': '3.11.9', 'My-MacBook-Air.local': '3.11.9'}
- ✗ torch: {'debian': '2.15.0+cpu', 'cagatay-Nitro-ANV15-51': '2.15.0+cpu', 'fedora': '2.15.0+cpu', 'My-MacBook-Air.local': '2.15.0'}
- ✗ git commit: {'debian': 'd4e72c1', 'cagatay-Nitro-ANV15-51': 'e7e429f', 'fedora': 'd4e72c1', 'My-MacBook-Air.local': '76c6b2b'}
- ✓ uv.lock: 5ade045e5e91
- ✗ commit edilmemiş değişiklik: debian
- ✓ little-endian (D-02): hepsi

## HTTP RTT, ms (medyan, port 8000)

| ↓ gönderen / alan → | debian | cagatay-Nitro-ANV15-51 | fedora | My-MacBook-Air.local |
|---|---|---|---|---|
| debian | — | 2.006 | 1.098 | 1.772 |
| cagatay-Nitro-ANV15-51 | 1.822 | — | 2.032 | 2.862 |
| fedora | 1.302 | 2.104 | — | 2.235 |
| My-MacBook-Air.local | 1.662 | 2.766 | 1.418 | — |

## Ham TCP tek yön, MB/s (1G ≈ 117, 2.5G ≈ 294)

| ↓ gönderen / alan → | debian | cagatay-Nitro-ANV15-51 | fedora | My-MacBook-Air.local |
|---|---|---|---|---|
| debian | — | 117 | 12 | 12 |
| cagatay-Nitro-ANV15-51 | 118 | — | 12 | 12 |
| fedora | 12 | 12 | — | 12 |
| My-MacBook-Air.local | 12 | 12 | 12 | — |

## Çift yönlü (aynı anda iki yön), MB/s (D-07)

- debian<>cagatay-Nitro-ANV15-51: debian>cagatay-Nitro-ANV15-51 117, cagatay-Nitro-ANV15-51>debian 117
- debian<>fedora: debian>fedora 12, fedora>debian 5
- debian<>My-MacBook-Air.local: debian>My-MacBook-Air.local 10, My-MacBook-Air.local>debian 11
- cagatay-Nitro-ANV15-51<>fedora: cagatay-Nitro-ANV15-51>fedora 11, fedora>cagatay-Nitro-ANV15-51 10
- cagatay-Nitro-ANV15-51<>My-MacBook-Air.local: cagatay-Nitro-ANV15-51>My-MacBook-Air.local 10, My-MacBook-Air.local>cagatay-Nitro-ANV15-51 11
- fedora<>My-MacBook-Air.local: fedora>My-MacBook-Air.local 10, My-MacBook-Air.local>fedora 11

## Yıldız: debian tüm worker'larla aynı anda, MB/s (D-25)

- gönder: toplam 52 — debian>fedora 12, debian>My-MacBook-Air.local 12, debian>cagatay-Nitro-ANV15-51 29
- al: toplam 141 — cagatay-Nitro-ANV15-51>debian 118, fedora>debian 12, My-MacBook-Air.local>debian 12
- ikisi: toplam 201 — cagatay-Nitro-ANV15-51>debian 115, debian>My-MacBook-Air.local 10, debian>cagatay-Nitro-ANV15-51 43, My-MacBook-Air.local>debian 11, fedora>debian 10, debian>fedora 11

## HTTP (FastAPI, gövde tamamı okunur) — D-08, D-09

| Yön | Sabit yük ms (64 KB) | Verim MB/s (4→16 MB) | Ham TCP MB/s | 64 KB ms | 1024 KB ms | 4096 KB ms | 16384 KB ms |
|---|---|---|---|---|---|---|---|
| debian>cagatay-Nitro-ANV15-51 | 1.449 | 105.6 | 117 | 1.449 | 10.234 | 37.833 | 157.03 |
| cagatay-Nitro-ANV15-51>debian | 1.7 | 113.8 | 118 | 1.7 | 10.814 | 38.156 | 148.701 |
| debian>fedora | 6.243 | 11.7 | 12 | 6.243 | 90.141 | 358.662 | 1432.02 |
| fedora>debian | 6.534 | 11.6 | 12 | 6.534 | 91.21 | 361.465 | 1442.927 |
| debian>My-MacBook-Air.local | 6.408 | 11.7 | 12 | 6.408 | 90.688 | 358.159 | 1430.349 |
| My-MacBook-Air.local>debian | 6.837 | 11.6 | 12 | 6.837 | 93.219 | 363.823 | 1444.489 |
