#!/usr/bin/env bash
# Gece ölçümü: batch 512 (S-027). Batch 256 sonuçları: runs/night/20261129-0100.
# 1) lr taraması (Küçük, Orta)  2) B0/B1 4 model 5000 adım  3) pass ölçümü  4) Y1 micro-batch maliyeti
# ~2.5-3 saat. Çıktı: <OUT>/{progress.log, train/, train.log, model.jsonl, y1sim/}
# Kullanım: scripts/night_b512.sh [OUT] [DATA_DIR]   (repo kökünden veya worktree'den)
set -u
cd "$(dirname "$0")/.."
OUT=${1:-runs/night/$(date +%Y%m%d-%H%M)-b512}
DATA=${2:-data}
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/progress.log"; }
cool() { sleep 30; }
train() { uv run --offline ddt-train --data-dir "$DATA" --batch 512 "$@" >> "$OUT/train.log" 2>&1; cool; }

log "başladı  commit=$(git rev-parse --short HEAD)  load=$(cut -d' ' -f1-3 /proc/loadavg)"
ps -eo pcpu,comm --sort=-pcpu | head -8 >> "$OUT/progress.log"

# 1) lr taraması
for m in kucuk orta; do
  for lr in 0.03 0.06 0.1; do
    log "lr $m $lr"; train --method b1 --model $m --steps 5000 --lr $lr --out-dir "$OUT/lr"
  done
done
LR=$(uv run --offline python - "$OUT/lr" <<'EOF'
import json, sys, pathlib
runs = [json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob("b1-orta-*/summary.json")]
print(min(runs, key=lambda r: r["val_loss"])["config"]["lr"])
EOF
)
LR=${LR:-0.03}
log "seçilen lr=$LR (Orta val'e göre)"
grep -h bitti "$OUT/train.log" >> "$OUT/progress.log"

# 2) Tam eğitimler
for m in kucuk orta buyuk xl; do
  for meth in b0 b1; do
    log "train $meth $m"; train --method $meth --model $m --steps 5000 --lr "$LR" --out-dir "$OUT/train"
  done
done

# 3) Pass ölçümü (batch 512, 256 ile karşılaştırma için)
log "bench model b512"
uv run --offline ddt-bench model --batch 512 --reps 500 --threads 4 --tag b512 --out "$OUT/model.jsonl" >> "$OUT/bench.log" 2>&1; cool

# 4) Y1 micro-batch maliyeti: 4×64 (b256) vs 4×128 (b512), tek makine
for m in orta buyuk xl; do
  for b in 256 512; do
    log "y1sim $m b$b"
    uv run --offline ddt-train --data-dir "$DATA" --method y1sim --nodes 3 --micro 4 --batch $b \
      --model $m --steps 300 --eval-every 300 --lr "$LR" --name "y1sim-n3-$m-b$b" --out-dir "$OUT/y1sim" >> "$OUT/train.log" 2>&1; cool
  done
done

log "bitti"
grep -h bitti "$OUT/train.log" >> "$OUT/progress.log"
