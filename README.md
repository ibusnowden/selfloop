# selfloop Autoresearch — Looped Transformer on FineWeb-Edu

> **Give an AI agent eight RTX 6000s and let it autonomously improve a 14.5M-parameter looped transformer.**

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch) and [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). Sibling repos: [`/project/inniang/tinyMI`](../tinyMI) (sparse autoencoders) and [`/project/inniang/tinyRL`](../tinyRL) (GRPO on GSM8K).

The idea: give an AI agent a small but real pretraining setup and let it experiment autonomously. It modifies `train_loop.py`, trains for 15 minutes, checks if val_bpb improved, keeps or discards, and repeats. You wake up to a log of experiments and (hopefully) a better looped transformer.

---

## The Task

Train a **decoder-only Looped Transformer** — a single shared transformer block applied 16 times with a learned timestep embedding added at each iteration — on FineWeb-Edu. The architecture follows:

- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers* (arXiv 2502.17416, ICLR 2025)
- Kevin et al., *On Expressive Power of Looped Transformers via Timestep Encoding* (arXiv 2410.01405, ICML 2025)

The model is ~14.5M params (vocab 32 000, d_model 384, n_head 6, num_loops 16, block_size 1024).

The **primary metric is `val_bpb`** — in-loop bits-per-byte on a fixed set of random validation windows from the held-out FineWeb-Edu shard. The agent iterates to push it lower.

`core_score` — average byte-length-normalised accuracy on HellaSwag / ARC-Easy / ARC-Challenge / SciQ / OpenBookQA — is reported at the end of every run as an informational sanity-check (does **not** drive keep/discard).

For external claims, distinguish the two bpb paths:

- `train_loop.py` reports **in-loop `val_bpb`** on 64 fixed random validation windows. This is the keep/discard metric in `results.tsv`.
- `eval_bpb.py` is the **standalone full-shard verifier**. Run it on a checkpoint before claiming a full validation-shard bpb.

---

## How It Works

The repo has a few files that matter:

- **`setup_loop.sh`** — one-time data prep (downloads the Mistral 32k tokeniser, tokenises a FineWeb-Edu shard, pre-fetches CORE eval datasets). Run once.
- **`train_loop.py`** — the single file the agent edits. Contains the full training loop. **This file is modified by the agent.**
- **`model.py`** — the LoopedTransformer architecture. Read-only.
- **`eval_bpb.py`** — standalone bpb verifier. Read-only.
- **`eval_core.py`** — standalone CORE downstream eval. Read-only.
- **`program.md`** — instructions for the AI agent. Point your agent here and let it go.

Each experiment runs for a **fixed 15-minute training budget** (+ ~1–2 min CORE eval). The optimization metric is **in-loop `val_bpb`** (lower is better).

---

## Quick Start

```bash
# 1. Install dependencies (shared venv is at /project/inniang/.venv)
source /project/inniang/.venv/bin/activate
pip install -r requirements.txt

# 2. Tokenise FineWeb-Edu shard + fetch CORE datasets (one-time, ~10-20 min)
bash setup_loop.sh

# 3. Manual single experiment (8-GPU DDP, ~17 min total)
torchrun --standalone --nnodes=1 --nproc_per_node=8 train_loop.py > run.log 2>&1
# (or NPROC_PER_NODE=1 python train_loop.py for a single-GPU debug run)

# 4. Verify with the standalone evaluators
python eval_bpb.py  --model_path checkpoints/<run_id>.pt
python eval_core.py --model_path checkpoints/<run_id>.pt
```

---

## Running the Agent

Spin up your Claude / Codex / whatever agent in this repo, then prompt:

```
Hi, have a look at program.md and let's kick off a new experiment!
```

The `program.md` file is a lightweight "skill" that sets up the autonomous research loop.

---

## SLURM Batch Job

For unattended runs on the cluster:

```bash
sbatch sbatch_autoresearch.sh
```

Runs on 8 × RTX 6000 Ada (`bigTiger` partition, single node, DDP via torchrun) for 6 hours (~20–24 experiments). Logs go to `logs/`.

---

## Project Structure

```
setup_loop.sh             — data prep + setup verification (run once)
train_loop.py             — model + optimiser + training loop (agent modifies this)
model.py                  — LoopedTransformer architecture (read-only)
eval_bpb.py               — standalone bpb evaluator (read-only)
eval_core.py              — standalone CORE downstream eval (read-only)
program.md                — agent instructions
analysis.ipynb            — experiment analysis & progress plots
sbatch_autoresearch.sh    — SLURM batch script
requirements.txt          — dependencies
```

---

## Design Choices

- **Single file to modify.** The agent only touches `train_loop.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 15 minutes, regardless of platform. ~3–4 experiments/hour.
- **bpb in-loop, CORE at end.** In-loop `val_bpb` is a smooth, low-variance signal that drives keep/discard. CORE is heavier but only runs once at the very end of each experiment, in a `try/except` so a CORE failure never invalidates a run. Use `eval_bpb.py` separately for full-shard bpb verification.
- **8-GPU single-node DDP.** Each experiment uses all 8 GPUs of one bigTiger RTX 6000 node via `torchrun --standalone`. Only rank 0 logs/validates/checkpoints/runs CORE. Effective batch ≈ `BATCH_SIZE × GRAD_ACCUM_STEPS × 8`.
- **Self-contained.** No external dependencies beyond PyTorch + HF transformers/datasets + sentencepiece. One node, one editable file, one decision metric.

---

## Experiment Analysis

After running experiments, open `analysis.ipynb` to generate a progress plot:

```bash
jupyter notebook analysis.ipynb
```

Reads `results.tsv` and produces:
- `progress.png`: a single wide in-loop `val_bpb` trajectory with kept experiments, discarded context points, and the running-best frontier
- outcome counts and keep rate
- kept-experiment listing with commits, memory, and descriptions
- summary statistics: baseline, best, total improvement, and top per-experiment hits

---

## License

MIT

---

*"Artificial intelligence advances by inventing games and gloating to goad others to play."*
— Professor Ben Recht

*gotta go fast*
