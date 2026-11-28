# distributed-dl-training

Dağıtık sistemlerde derin öğrenme modeli eğitimi. Aynı model tek bilgisayarda ve iki dağıtık yöntemle (katman bazlı / katman içi bölme) CPU üzerinde eğitilip karşılaştırılır.

Proje yönetimi, kararlar ve görevler: [`memory/`](memory/00-README.md)

## Kurulum

### 1. uv

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Repo + bağımlılıklar

```bash
git clone https://github.com/okkesd/distributed-dl-training.git
cd distributed-dl-training
uv sync          # Python 3.11'i ve bağımlılıkları kurar (torch CPU)
uv run pytest -q
```

### 3. Tailscale

1. https://tailscale.com/download adresinden kur.
2. Ökkeş'ten auth key'i **özelden** al. Key repoya, memory'ye veya ortak gruba yazılmaz.
3. Tailnet'e katıl:
   ```bash
   # Linux / macOS
   sudo tailscale up --auth-key=tskey-auth-...
   # Windows (yönetici PowerShell)
   tailscale up --auth-key=tskey-auth-...
   ```
4. Kendi IP'ni öğren ve `memory/08-mimari.md` → "Düğümler" tablosuna yaz:
   ```bash
   tailscale ip -4
   ```
5. Ana düğüme erişimi test et:
   ```bash
   tailscale ping 100.113.135.71
   ```

### 4. Worker'ı çalıştır

```bash
uv run ddt --role worker --host <tailnet-ip> --port 8000
```

Başka bir bilgisayardan test:

```bash
curl http://<tailnet-ip>:8000/ping
```

Windows'ta güvenlik duvarı izin sorarsa, Python için izin ver (en az özel ağlar).

### 5. Veri (sadece ana düğüm)

```bash
uv run ddt-data                         # HuggingFace'ten ilk ~100MB (Range ile) + valid
uv run ddt-data --src-dir <klasör>      # veya yerel TinyStories dosyalarından
```

## Kod yapısı

```
src/ddt/
  cli.py        giriş noktası: ddt --role master|worker
  data.py       veri hazırlama, vocab, batch (F0.4)
  obs.py        JSONL log + zamanlayıcı (F2.3)
  model/        model config, B0, elle forward/backward, bölme (F2, F3)
  net/          serileştirme, HTTP client, sıkıştırma (F1.2, F1.4, F8)
  worker/       worker FastAPI uygulaması (F1, F4, F5)
  master/       ana düğüm (F1.7, F4.4, F6, F7)
tests/
```

Çalışma kuralları: [`memory/02-calisma-kurallari.md`](memory/02-calisma-kurallari.md)
