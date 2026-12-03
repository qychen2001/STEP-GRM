#!/usr/bin/env bash
# Run the full benchmark battery for a STEP-GRM judge.
#
# Benchmarks, ordered smallest-to-largest (judgment count / prompt length) so the
# cheap ones finish early and a later failure loses the least work:
#
#   1. judgebench    1,240  judgments
#   2. helpsteer3    3,840  judgments
#   3. ifpairs       6,042  judgments  (followbench + ifbench + infobench + ppe_ifeval)
#   4. rmbench      23,886  judgments
#   5. v1 / v2      59,062  judgments  (RewardBench round-robin)
#
# All jobs use the release prompt and `enable_thinking=false`, matching training.
#
# Usage:
#   bash run_benchmarks.sh
#   MODELS="judge_4b:models/rubric-judge-4b" bash run_benchmarks.sh
#   BENCHES="judgebench helpsteer3" bash run_benchmarks.sh
#   bash run_benchmarks.sh --debug 60
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-python}

# PPU toolchain env (no-op on plain NVIDIA boxes): the per-model vLLM engines die in
# torch.compile without CUDA_PATH/PPU_SDK (triton resolves ptxas/irformatter via them),
# and workers cannot dlopen the libcuda.so shim unless the CUDA_SDK targets dir is on
# LD_LIBRARY_PATH. Same block as serve_probe_ppu.sh.
if [[ -d /usr/local/PPU_SDK ]]; then
  export PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
  export PPU_HOME="$PPU_SDK"
  export CUDA_HOME="${CUDA_HOME:-$PPU_SDK/CUDA_SDK}"
  export CUDA_PATH="${CUDA_PATH:-$CUDA_HOME}"
  export PATH="$CUDA_HOME/bin:$PPU_SDK/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib:$PPU_SDK/lib:${LD_LIBRARY_PATH:-}"
fi

OUT_BASE=$ROOT/output/benchmarks
LOGDIR=$OUT_BASE/logs
mkdir -p "$LOGDIR"

SYS=$ROOT/benchmarks/judge_prompt.txt
THINK=${THINK:-false}

DEBUG=""
if [ "${1:-}" = "--debug" ]; then
  DEBUG="--debug ${2:-60}"
fi

# model name -> run dir (checkpoint resolved below)
MODELS=${MODELS:-"judge_4b:models/rubric-judge-4b judge_8b:models/rubric-judge-8b"}
BENCHES=${BENCHES:-"judgebench helpsteer3 ifpairs rmbench v2"}
GPUS=${GPUS:-0,1,2,3,4,5}
IFS=',' read -ra GPU_ARR <<< "$GPUS"

# A MODELS entry is "name:path" (path relative to this repo or absolute).
entry_name() { echo "${1%%:*}"; }
entry_ckpt() {
  local p="${1#*:}"; case "$p" in /*) echo "$p" ;; *) echo "$ROOT/$p" ;; esac
}

run_bench() {  # $1=model $2=gpu $3=bench $4=ckpt
  local model=$1 gpu=$2 bench=$3 ckpt=$4
  local out=$OUT_BASE/$bench/$model
  local log=$LOGDIR/${model}_${bench}.log
  # scripts always recompute and overwrite, so guard here
  local done_marker=$out/summary.json
  [ "$bench" = ifpairs ] && done_marker=$out/ppe_ifeval/summary.json
  if [ -s "$done_marker" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$model] $(date '+%F %T') SKIP  $bench (already done; FORCE=1 to redo)"
    return 0
  fi
  echo "[$model] $(date '+%F %T') START $bench -> $out"
  case "$bench" in
    judgebench)
      CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/judgebench.py \
        --model "$ckpt" --out_dir "$out" --split both \
        --system_file "$SYS" --enable_thinking $THINK \
        --gpu_util 0.85 --max_tokens 2048 $DEBUG > "$log" 2>&1
      ;;
    helpsteer3)
      CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/helpsteer3.py \
        --model "$ckpt" --out_dir "$out" \
        --system_file "$SYS" --enable_thinking $THINK \
        --gpu_util 0.85 --max_tokens 2048 $DEBUG > "$log" 2>&1
      ;;
    ifpairs)
      for pairs in followbench ifbench infobench ppe_ifeval; do
        echo "[$model]   ifpairs/$pairs" >> "$log"
        CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/ifpairs.py \
          --pairs "$ROOT/data/IFPairs/$pairs/pairs.jsonl" \
          --out_dir "$out/$pairs" --bench "if-${pairs}" --sides both \
          --system_file "$SYS" --enable_thinking $THINK \
          --gpu_util 0.85 --max_tokens 2048 $DEBUG >> "$log" 2>&1
      done
      ;;
    rmbench)
      CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/rmbench.py \
        --model "$ckpt" --out_dir "$out" \
        --system_file "$SYS" --enable_thinking $THINK \
        --gpu_util 0.85 --max_tokens 2048 $DEBUG > "$log" 2>&1
      ;;
    v1)
      CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/rewardbench.py \
        --model "$ckpt" --bench v1 --out_dir "$out" \
        --system_file "$SYS" --enable_thinking $THINK \
        --gpu_util 0.85 --max_tokens 2048 $DEBUG > "$log" 2>&1
      ;;
    v2)
      CUDA_VISIBLE_DEVICES=$gpu $PY benchmarks/rewardbench.py \
        --model "$ckpt" --bench v2 --out_dir "$out" \
        --system_file "$SYS" --enable_thinking $THINK \
        --gpu_util 0.85 --max_tokens 2048 $DEBUG > "$log" 2>&1
      ;;
    *) echo "[$model] unknown bench $bench"; return 1 ;;
  esac
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "[$model] $(date '+%F %T') DONE  $bench"
  else
    echo "[$model] $(date '+%F %T') FAIL  $bench rc=$rc (see $log)"
    tail -15 "$log" >&2
  fi
  return $rc
}

# ---- per-model worker: run its benches in order on one GPU ----
worker() {  # $1=models entry (tag | name:path) $2=gpu
  local entry=$1 gpu=$2
  local model ckpt
  model=$(entry_name "$entry")
  ckpt=$(entry_ckpt "$entry")
  if [ -z "$ckpt" ] || [ ! -f "$ckpt/config.json" ]; then
    echo "[$model] FATAL: no checkpoint ($ckpt)"; return 1
  fi
  echo "[$model] ckpt=$ckpt"
  local fails=0
  for bench in $BENCHES; do
    run_bench "$model" "$gpu" "$bench" "$ckpt" || fails=$((fails + 1))
  done
  echo "[$model] worker finished, $fails failure(s)"
  return $fails
}

echo "[all] $(date '+%F %T') models: $MODELS"
echo "[all] benches: $BENCHES  gpus: $GPUS  debug: '${DEBUG:-off}'"

# deal models round-robin onto the GPUs; each GPU then walks its own list sequentially, so
# there can be more models than GPUs (10 RL checkpoints over 8 cards)
declare -a GPU_JOBS
i=0
for entry in $MODELS; do
  slot=$((i % ${#GPU_ARR[@]}))
  GPU_JOBS[$slot]="${GPU_JOBS[$slot]:-} $entry"
  i=$((i + 1))
done

PIDS=()
for slot in "${!GPU_ARR[@]}"; do
  queue="${GPU_JOBS[$slot]:-}"
  [ -n "$queue" ] || continue
  gpu=${GPU_ARR[$slot]}
  echo "[all] GPU $gpu <-$(for e in $queue; do printf ' %s' "$(entry_name "$e")"; done)"
  (
    for entry in $queue; do
      name=$(entry_name "$entry")
      worker "$entry" "$gpu" > "$LOGDIR/${name}_all.log" 2>&1
    done
  ) &
  PIDS+=($!)
done

FAILS=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAILS=$((FAILS + 1))
done
echo "[all] $(date '+%F %T') all workers finished, $FAILS worker(s) with failures"

# ---- summary ----
echo
echo "================ SUMMARY ================"
$PY - "$OUT_BASE" <<'EOF'
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])

def show_judgebench(model, d):
    ov = d.get("overall")
    print(f"  {model:<16} judgebench overall={ov*100:.2f}% (gpt={d.get('gpt')*100:.2f}% claude={d.get('claude')*100:.2f}%)" if ov else f"  {model:<16} judgebench overall={ov}")

print("== JudgeBench ==")
jb = base / "judgebench"
if jb.exists():
    for m in sorted(jb.iterdir()):
        s = m / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            print(f"  {m.name:<16} overall={d.get('overall', float('nan'))*100:.2f}%  gpt={d.get('gpt', float('nan'))*100:.2f}%  claude={d.get('claude', float('nan'))*100:.2f}%")

print("== HelpSteer3 ==")
hs = base / "helpsteer3"
if hs.exists():
    for m in sorted(hs.iterdir()):
        s = m / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            print(f"  {m.name:<16} overall={d.get('overall', float('nan'))*100:.2f}%  by_strength={ {k: f'{v*100:.1f}' for k, v in d.get('by_strength', {}).items()} }")

print("== IFPairs (4 sub-benches) ==")
ip = base / "ifpairs"
if ip.exists():
    for m in sorted(ip.iterdir()):
        parts = []
        for sub in ("followbench", "ifbench", "infobench", "ppe_ifeval"):
            s = m / sub / "summary.json"
            if s.exists():
                d = json.loads(s.read_text())
                parts.append(f"{sub}={d.get('overall', float('nan'))*100:.1f}%")
        print(f"  {m.name:<16} " + "  ".join(parts))

print("== RM-Bench ==")
rm = base / "rmbench"
if rm.exists():
    for m in sorted(rm.iterdir()):
        s = m / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            dom = {k: f"{v*100:.1f}" for k, v in d.get("domains", {}).items()}
            diff = {k: f"{v*100:.1f}" for k, v in d.get("difficulty", {}).items()}
            print(f"  {m.name:<16} overall={d.get('overall', float('nan'))*100:.2f}%  domains={dom}  easy/normal/hard={diff}")

print("== RewardBench v1 ==")
v1 = base / "v1"
if v1.exists():
    for m in sorted(v1.iterdir()):
        s = m / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            print(f"  {m.name:<16} overall={d.get('overall', float('nan'))*100:.2f}%  sections={ {k: f'{v*100:.1f}' for k, v in d.get('sections', {}).items()} }")

print("== RewardBench v2 ==")
v2 = base / "v2"
if v2.exists():
    for m in sorted(v2.iterdir()):
        s = m / "summary.json"
        if s.exists():
            d = json.loads(s.read_text())
            print(f"  {m.name:<16} overall={d.get('overall_macro', float('nan'))*100:.2f}%  subsets={ {k: f'{v*100:.1f}' for k, v in d.get('subsets', {}).items()} }")
EOF
