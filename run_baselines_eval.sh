#!/usr/bin/env bash
# run_baselines_eval.sh — scale-matched baselines on the same 6-task / n=200 / acc_norm
# protocol as our selfloop CORE eval.  Pythia-14M matches our parameter count almost
# exactly (14.1M vs 14.5M); Pythia-70M, Pythia-160M, GPT-Neo-125M sit 5×–11× above.
#
#   sbatch /project/inniang/selfloop/run_baselines_eval.sh
#
#SBATCH --job-name=core-eval-baselines
#SBATCH --partition=bigTiger
#SBATCH --gres=gpu:rtx_5000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/project/inniang/selfloop/logs/core-eval-baselines-%j.out

set -euo pipefail
cd /project/inniang/selfloop
source /project/inniang/.venv/bin/activate
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/project/inniang/hf-cache
export HF_HUB_OFFLINE=1            # already prefetched on head node

OUT_DIR="logs/core_eval_baselines"
mkdir -p "$OUT_DIR"

# (tag, hf-name)
declare -a BASES=(
  "pythia-14m|EleutherAI/pythia-14m"
  "pythia-70m|EleutherAI/pythia-70m"
  "pythia-160m|EleutherAI/pythia-160m"
  "gpt-neo-125m|EleutherAI/gpt-neo-125m"
)

echo "[bl-eval] node=$(hostname) job=${SLURM_JOB_ID:-local$$}  ${#BASES[@]} baselines on 4 GPUs"

declare -a pids=() tags=()
for i in "${!BASES[@]}"; do
  tag="${BASES[$i]%%|*}"; model="${BASES[$i]#*|}"
  logf="$OUT_DIR/${tag}.log"
  echo "[bl-eval] GPU $i  ->  $tag  ($model)  -> $logf"
  CUDA_VISIBLE_DEVICES="$i" python eval_core_hf.py \
      --model "$model" --n_per_task 200 \
      > "$logf" 2>&1 &
  pids+=("$!"); tags+=("$tag")
  sleep 1
done

echo "[bl-eval] launched ${#pids[@]} jobs; waiting..."
rc=0
for j in "${!pids[@]}"; do
  if wait "${pids[$j]}"; then echo "[bl-eval] OK    ${tags[$j]}"
  else code=$?; echo "[bl-eval] FAIL  ${tags[$j]}  (exit $code)"; rc=1; fi
done

echo "[bl-eval] done (rc=$rc); per-model logs in $OUT_DIR/"
exit "$rc"
