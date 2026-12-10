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
uv run ddt --role worker --host <tailnet-ip> --port 8000 --master http://<ana-düğüm-ip>:8000
```

`--master` verilirse worker açılışta ana düğüme kaydolur (`POST /register`); ana düğüm henüz açık değilse 2 sn'de bir tekrar dener. Ana düğümün worker'a ulaşacağı adres `--advertise` ile değiştirilebilir.

Başka bir bilgisayardan test:

```bash
curl http://<tailnet-ip>:8000/health
curl http://<tailnet-ip>:8000/info
```

Windows'ta güvenlik duvarı izin sorarsa, Python için izin ver (en az özel ağlar).

### 5. Veri (sadece ana düğüm)

```bash
uv run ddt-data                         # HuggingFace'ten ilk ~100MB (Range ile) + valid
uv run ddt-data --src-dir <klasör>      # veya yerel TinyStories dosyalarından
```

## Dağıtık eğitim ve checkpoint

`--workers local` ile worker'lar localhost üzerinde açılır. Uzak worker'lar
için `--workers` ile virgülle ayrılmış adresleri ver. Zincir Y1'de worker'ların
ana düğüme sonuç gönderebilmesi için `--master-url` erişilebilir bir adres olmalı.

```bash
uv run ddt-train --method y1 --nodes 2 --workers http://10.10.0.2:8000 \
  --master-url http://10.10.0.1:8001 --checkpoint-every 100
uv run ddt-train --method y2 --nodes 2 --workers http://10.10.0.2:8000 \
  --checkpoint-every 100
```

`--checkpoint-every` verilen aralıkta ve son adımda koşu dizinine
`checkpoint.pt` kaydeder. Aralık koşu bazında seçilir. Ekip varsayılanı
S-015'te açık. Devam etmek için aynı eğitim ayarlarıyla komutu
yeniden çalıştır ve `--resume runs/<koşu>/checkpoint.pt` ekle. `--steps`,
öğrenme oranı takvimi için ilk koşudaki toplam adım sayısı olarak kalır.
Devam koşusunun raporlarını ayrı tutmak için `--name` kullanabilirsin.

### Otomatik kurtarma (F9.3-F9.5)

```bash
# worker'lar ana düğüme kaydolur ve onu izler (ana düğüm sunucusu: --master-url portu)
uv run ddt --role worker --master http://10.10.0.1:8001 --advertise http://10.10.0.2:8000
# ana düğüm: kesintide 3 kez kurtar, 10.10.0.4 yedek
uv run ddt-train --method y1 --nodes 3 --workers http://10.10.0.2:8000,http://10.10.0.3:8000 \
  --master-url http://10.10.0.1:8001 --checkpoint-every 50 --recover 3 \
  --spares http://10.10.0.4:8000
```

Bir worker koparsa ana düğüm worker'ları `/health` ile yoklar, ölü olanın yerine
yedeği (`--spares` veya `/register` ile katılan sağlıklı worker) koyar ve son
checkpoint'ten devam eder; yedek yoksa ölü worker'ın dönmesini `--recover-wait`
sn bekler. Ana düğüm çökerse worker'lar durup bekler; ana düğümde aynı komutu
`--resume auto` ile çalıştırmak son checkpoint'ten devam ettirir.

## LAN (switch) kurulumu ve kontrol

Switch'te router yok, yani DHCP yok: herkes kablolu arayüzüne elle IP verir. İnternet Wi-Fi'dan devam eder.

| Kişi | LAN IP |
|------|--------|
| Ökkeş (ana düğüm) | 10.10.0.1 |
| Rabia | 10.10.0.2 |
| Çağatay | 10.10.0.3 |
| Selin | 10.10.0.4 |

1. Kabloyu switch'e tak. `git pull`, `uv sync`.
2. IP ver: `uv run ddt-lan ip --ip 10.10.0.X --apply` (Linux, NetworkManager). macOS/Windows'ta `--apply` olmadan çalıştır, yazdığı komutları uygula (Windows'ta firewall kuralı dahil).
3. Ana düğüm: `uv run ddt-lan master --expect 3`
4. Diğerleri: `uv run ddt-lan join --master 10.10.0.1`

Herkes katılınca testler otomatik koşar (~2 dk): sürüm/commit kontrolü, port 8000 erişimi ve RTT, ham TCP (tek yön, çift yön, yıldız), HTTP sabit yük ve verim. Rapor ana düğümde `runs/lan/<zaman>/report.md`, özeti herkesin ekranına düşer. Port 8000-8001 açık olmalı.

Ping çalışıyor ama "ana düğüm henüz yok" diyorsa firewall'dur. firewalld varsa (`systemctl is-active firewalld`):

```bash
sudo firewall-cmd --zone=trusted --change-interface=<arayüz> --permanent && sudo firewall-cmd --reload
```

## Ağ ölçümü (F1.8)

Her düğümde worker açıkken, herhangi bir makineden (ilk düğüm ana düğüm):

```bash
uv run ddt-net --nodes okkes=http://10.10.0.1:8000 rabia=http://10.10.0.2:8000 \
               cagatay=http://10.10.0.3:8000 selin=http://10.10.0.4:8000 --out runs/net/lan.json
```

Tüm sıralı çiftler sırayla ölçülür (`--pairs star`: sadece ana düğüm ↔ worker). Çıktı: RTT, sabit gecikme, MB/s tablosu. `--full` 16 MB'ı ekler, `--run <ad>` sonucu `logs/<ad>/net.jsonl`'e yazar.

## Analiz ve grafikler (F10.5, F11.1)

```bash
uv run ddt-analyze runs/matrix     # → runs/matrix/analysis/{runs,summary,breakdown}.csv, report.md, *.png
```

Süre dağılımı JSONL loglardan gelir (`logs/<koşu>/*.jsonl`, `--logs` ile değişir); log yoksa o kısım boş kalır.

## Deneyler (F10.1)

```bash
uv run ddt-exp experiments/matrix.toml --dry-run   # koşu listesi (09 matrisi, 26 koşu)
uv run ddt-exp experiments/matrix.toml             # çalıştır → runs/matrix/<koşu>/
uv run ddt-exp experiments/matrix.toml --only 'y1-orta' --steps 200
```

Biten koşular atlanır (`--force` ile tekrar). Durum: `runs/<deney>/manifest.jsonl`. Config formatı `src/ddt/experiments.py` başında.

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
