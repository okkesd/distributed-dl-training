#!/usr/bin/env bash
# Gece ölçümü (F10.6, K-045): boş makinede m sayılarını garantilemek için.
# ~3.5-4 saat. Çıktı: runs/night/<tarih>/{layer,model}.jsonl, train/, progress.log
# Kullanım: scripts/night_bench.sh   (repo kökünden)
set -u
cd "$(dirname "$0")/.."
OUT=runs/night/$(date +%Y%m%d-%H%M)
mkdir -p "$OUT"
PIN="taskset -c 0,2,4,6"   # i5-12500H: CPU 0-7 P-çekirdek (HT çiftleri), 8-15 E-çekirdek
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/progress.log"; }
cool() { sleep 30; }

log "başladı  load=$(cut -d' ' -f1-3 /proc/loadavg)"
ps -eo pcpu,comm --sort=-pcpu | head -8 >> "$OUT/progress.log"

model_round() {  # $1: tur adı
  for t in 4 16; do
    log "model $1 t=$t"; uv run ddt-bench model --threads $t --tag "$1" --out "$OUT/model.jsonl" >> "$OUT/bench.log" 2>&1; cool
  done
  log "model $1 t=4 pinned"; $PIN uv run ddt-bench model --threads 4 --tag "$1-pinned" --out "$OUT/model.jsonl" >> "$OUT/bench.log" 2>&1; cool
}

# 1) Model pass ölçümü (tur A)
model_round A

# 2) Katman taraması: boyut × bölme × thread
for t in 4 8 16; do
  log "layer t=$t"; uv run ddt-bench layer --threads $t --tag L --out "$OUT/layer.jsonl" >> "$OUT/bench.log" 2>&1; cool
done
log "layer t=4 pinned"; $PIN uv run ddt-bench layer --threads 4 --tag L-pinned --out "$OUT/layer.jsonl" >> "$OUT/bench.log" 2>&1; cool

# 3) Tam eğitimler: B0 ve B1, 4 model, 5000 adım (val ve ms/adım)
for m in kucuk orta buyuk xl; do
  for meth in b0 b1; do
    log "train $meth $m"
    uv run ddt-train --method $meth --model $m --steps 5000 --lr 0.03 --out-dir "$OUT/train" >> "$OUT/train.log" 2>&1; cool
  done
done

# 4) Model pass ölçümü (tur B): kayma/ısınma var mı
model_round B

log "bitti"
grep -h bitti "$OUT/train.log" >> "$OUT/progress.log"
