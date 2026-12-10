#!/usr/bin/env bash
# Kısa CPU ölçümü (D-10, D-11, D-12): ~12 dk. Her makinede aynı anda çalışır.
# Çıktı: runs/quick/<host>-<tarih>/{model,layer}.jsonl, train/, progress.log
# Kullanım: scripts/quick_bench.sh   (repo kökünden)
set -u
cd "$(dirname "$0")/.."
OUT=runs/quick/$(hostname)-$(date +%Y%m%d-%H%M)
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/progress.log"; }

log "başladı  load=$(cut -d' ' -f1-3 /proc/loadavg)  cpu=$(nproc)"
for t in 4 8; do
  log "model b1 t=$t"; uv run ddt-bench model --methods b1 --threads $t --reps 100 --tag Q --out "$OUT/model.jsonl" >> "$OUT/bench.log" 2>&1
done
for t in 2 4 8; do
  log "layer t=$t"; uv run ddt-bench layer --threads $t --reps 100 --tag Q --out "$OUT/layer.jsonl" >> "$OUT/bench.log" 2>&1
done
for m in kucuk orta buyuk xl; do
  log "train b1 $m 300 adım"
  uv run ddt-train --method b1 --model $m --steps 300 --lr 0.03 --out-dir "$OUT/train" >> "$OUT/train.log" 2>&1
done
log "bitti"
grep -h "mean=" "$OUT/bench.log" | grep "model\|b1" | head -20 >> "$OUT/progress.log"
echo "Sonuç: $OUT"
