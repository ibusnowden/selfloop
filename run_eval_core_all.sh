#!/usr/bin/env bash
# run_eval_core_all.sh — post-hoc CORE eval (n_per_task=200, 5 tasks × acc_norm) on every saved
# checkpoint from the autoresearch loop.  Fills in the 2 in-loop crash holes (exp6, exp9 — NCCL
# teardown killed the eval; the .pt files are intact) and re-verifies the other 9 in one batch
# at a fixed n so the draft table is internally consistent.
#
# Each (checkpoint, task) cell writes:
#   logs/core_eval/<run_id>.log  — full eval_core.py stdout
#   logs/core_eval/<run_id>.json — parsed per-task numbers (made by the post-step awk pass)
#
#   sbatch /project/inniang/selfloop/run_eval_core_all.sh
#
#SBATCH --job-name=core-eval-all
#SBATCH --partition=bigTiger
#SBATCH --gres=gpu:rtx_5000:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/project/inniang/selfloop/logs/core-eval-all-%j.out

set -euo pipefail

cd /project/inniang/selfloop
source /project/inniang/.venv/bin/activate
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/project/inniang/hf-cache
export HF_HUB_OFFLINE=0     # eval_core.py uses HF datasets; need network for the few it hasn't cached

OUT_DIR="logs/core_eval"
mkdir -p "$OUT_DIR"

# (run_id, commit, exp-tag, in-loop core_score from results.tsv).  Order = chronological by jobid.
declare -a EXPS=(
  "3598e39c|997fd75|baseline|0.337"
  "16fa6c83|0e509bd|exp2-batch16|0.317"
  "3c7559e7|040e993|exp2b-batch32|0.327"
  "69cc8ece|1eb6c01|exp3-compile|0.324"
  "5a31c82f|fecf177|exp4-cosine|0.324"
  "9f42352c|5c34230|exp5-lrmax1.2e-3|0.337"
  "e0429956|f58f450|exp6-crash-lrmax2.4e-3|MISSING"
  "9d8a68bd|23ddbb0|exp7-wsd|0.334"
  "b84856a8|2ffe017|exp8-lrmax1.6e-3|0.343"
  "19fed9e2|4abed8e|exp9-crash-stable4000|MISSING"
  "d09d8511|bc04d16|exp10-lrmin1.6e-5|0.328"
)

echo "[core-eval] node=$(hostname) job=${SLURM_JOB_ID:-local$$}"
echo "[core-eval] $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tr '\n' ' | ')"
echo "[core-eval] 11 checkpoints; 2 waves (8 parallel + 3 parallel) on 8 GPUs"

run_one () {
  # $1=gpu  $2=run_id  $3=commit  $4=tag  $5=prior_score
  local gpu="$1" rid="$2" commit="$3" tag="$4" prior="$5"
  local logf="$OUT_DIR/${rid}.log"
  local ckpt="checkpoints/${rid}.pt"
  echo "[core-eval] GPU $gpu  ->  $tag  ($commit, $rid)  prior=$prior  log=$logf"
  CUDA_VISIBLE_DEVICES="$gpu" python eval_core.py \
      --model_path "$ckpt" \
      --n_per_task 200 \
      > "$logf" 2>&1
}

# Wave 1: first 8 experiments, one per GPU.
declare -a pids=() tags=()
for i in 0 1 2 3 4 5 6 7; do
  IFS='|' read -r rid commit tag prior <<<"${EXPS[$i]}"
  run_one "$i" "$rid" "$commit" "$tag" "$prior" &
  pids+=("$!"); tags+=("$tag")
  sleep 1
done

echo "[core-eval] wave 1 launched (${#pids[@]} jobs); waiting..."
rc=0
for j in "${!pids[@]}"; do
  if wait "${pids[$j]}"; then echo "[core-eval] OK    ${tags[$j]}"
  else code=$?; echo "[core-eval] FAIL  ${tags[$j]}  (exit $code)"; rc=1; fi
done

# Wave 2: remaining 3 on GPUs 0-2.
pids=(); tags=()
for k in 0 1 2; do
  idx=$((8 + k))
  IFS='|' read -r rid commit tag prior <<<"${EXPS[$idx]}"
  run_one "$k" "$rid" "$commit" "$tag" "$prior" &
  pids+=("$!"); tags+=("$tag")
  sleep 1
done

echo "[core-eval] wave 2 launched (${#pids[@]} jobs); waiting..."
for j in "${!pids[@]}"; do
  if wait "${pids[$j]}"; then echo "[core-eval] OK    ${tags[$j]}"
  else code=$?; echo "[core-eval] FAIL  ${tags[$j]}  (exit $code)"; rc=1; fi
done

echo "[core-eval] all 11 done (rc=$rc); per-checkpoint logs in $OUT_DIR/"
echo "[core-eval] aggregation:  awk-extract from $OUT_DIR/*.log → core_table.tsv (next step)"
exit "$rc"
