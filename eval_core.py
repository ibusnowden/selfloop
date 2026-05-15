"""
eval_core.py — Lightweight downstream-task evaluator (CORE-style)
==================================================================
A trimmed, dependency-free port of nanochat CORE: 6 multiple-choice tasks
scored with byte-length-normalised log-likelihood. The CORE score is the
simple mean of per-task accuracies.

Tasks (~500 examples each by default):
  - HellaSwag         (4 endings)        via HF Rowan/hellaswag
  - ARC-Easy          (4 choices)        via HF allenai/ai2_arc
  - ARC-Challenge     (4 choices)        via HF allenai/ai2_arc
  - PIQA              (2 choices)        via local data/piqa/ (no HF mirror)
  - SciQ              (4 choices)        via HF allenai/sciq
  - OpenBookQA        (4 choices)        via HF allenai/openbookqa

PIQA needs a one-time local download (its HF mirror is script-only and
datasets>=4.0 removed `trust_remote_code`):
  mkdir -p data/piqa && cd data/piqa &&
  curl -sLO https://yonatanbisk.com/piqa/data/valid.jsonl &&
  curl -sLO https://yonatanbisk.com/piqa/data/valid-labels.lst

Usage:
    python eval_core.py --model_path checkpoints/<run_id>.pt
    python eval_core.py --model_path checkpoints/<run_id>.pt --n_per_task 200

This file is READ-ONLY in the autoresearch loop.
"""

import argparse, json, math, time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset

from model import LoopedTransformer
from eval_bpb import load_checkpoint

# PIQA is not loadable via `datasets` (its HF mirror is script-only and `trust_remote_code` was
# removed in datasets >= 4.0).  The raw validation files (1838 examples) are bundled in
# `data/piqa/` — download once from https://yonatanbisk.com/piqa/data/ if missing.
_PIQA_DIR = Path(__file__).parent / "data" / "piqa"


# ──────────────────────────────────────────────
# 1.  Per-task example streams
#     Each yields (prompt_text, candidates_list, gold_idx)
# ──────────────────────────────────────────────

def _hellaswag_examples(n: int):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    if n: ds = ds.select(range(min(n, len(ds))))
    for ex in ds:
        ctx = (ex["ctx_a"] + " " + ex["ctx_b"]).strip()
        prompt = ex["activity_label"] + ": " + ctx
        cands  = [" " + e for e in ex["endings"]]
        yield prompt, cands, int(ex["label"])

def _arc_examples(config: str, n: int):
    ds = load_dataset("allenai/ai2_arc", config, split="validation")
    if n: ds = ds.select(range(min(n, len(ds))))
    for ex in ds:
        prompt = "Question: " + ex["question"] + "\nAnswer:"
        labels = ex["choices"]["label"]
        texts  = ex["choices"]["text"]
        cands  = [" " + t for t in texts]
        gold = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
        yield prompt, cands, gold

def _sciq_examples(n: int):
    ds = load_dataset("allenai/sciq", split="validation")
    if n: ds = ds.select(range(min(n, len(ds))))
    for ex in ds:
        # SciQ has correct_answer + 3 distractors
        prompt = (ex.get("support", "") + " " + ex["question"]).strip()
        prompt = "Question: " + prompt + "\nAnswer:"
        # Order: correct first, then distractors → randomise nothing, gold_idx=0
        cands_raw = [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]]
        cands = [" " + c for c in cands_raw]
        yield prompt, cands, 0

def _openbookqa_examples(n: int):
    ds = load_dataset("allenai/openbookqa", "main", split="validation")
    if n: ds = ds.select(range(min(n, len(ds))))
    for ex in ds:
        prompt = "Question: " + ex["question_stem"] + "\nAnswer:"
        labels = ex["choices"]["label"]
        texts  = ex["choices"]["text"]
        cands  = [" " + t for t in texts]
        gold = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
        yield prompt, cands, gold

def _piqa_examples(n: int):
    examples_path = _PIQA_DIR / "valid.jsonl"
    labels_path = _PIQA_DIR / "valid-labels.lst"
    if not examples_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"PIQA data not found at {_PIQA_DIR}. Download with:\n"
            f"  mkdir -p {_PIQA_DIR} && cd {_PIQA_DIR} && "
            f"curl -sLO https://yonatanbisk.com/piqa/data/valid.jsonl && "
            f"curl -sLO https://yonatanbisk.com/piqa/data/valid-labels.lst"
        )
    with examples_path.open() as f_ex, labels_path.open() as f_lab:
        for i, (ex_line, lab_line) in enumerate(zip(f_ex, f_lab)):
            if n and i >= n:
                break
            ex = json.loads(ex_line)
            gold = int(lab_line.strip())
            prompt = "Question: " + ex["goal"] + "\nAnswer:"
            cands = [" " + ex["sol1"], " " + ex["sol2"]]
            yield prompt, cands, gold


TASKS = {
    "hellaswag":      lambda n: _hellaswag_examples(n),
    "arc_easy":       lambda n: _arc_examples("ARC-Easy",      n),
    "arc_challenge":  lambda n: _arc_examples("ARC-Challenge", n),
    "piqa":           lambda n: _piqa_examples(n),
    "sciq":           lambda n: _sciq_examples(n),
    "openbookqa":     lambda n: _openbookqa_examples(n),
}


# ──────────────────────────────────────────────
# 2.  Scoring: continuation logp under the model
# ──────────────────────────────────────────────

@torch.no_grad()
def score_continuation(
    model: LoopedTransformer,
    tokenizer,
    prompt: str,
    cand: str,
    device: str,
) -> tuple[float, int]:
    """Return (sum_logp_over_cand_tokens, n_cand_bytes) for a single (prompt,cand)."""
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + cand, add_special_tokens=False)
    cand_ids = full_ids[len(p_ids):]
    if len(cand_ids) == 0:
        return -1e9, max(len(cand.encode("utf-8")), 1)

    block_size = model.block_size
    # If even the candidate alone is too long, truncate it (rare); otherwise truncate prompt
    if len(cand_ids) > block_size - 1:
        cand_ids = cand_ids[: block_size - 1]
    if len(full_ids) > block_size:
        # Keep all of the (possibly-truncated) cand at the end + as much prompt as fits
        full_ids = full_ids[: len(full_ids) - len(cand_ids)][-(block_size - len(cand_ids)):] + cand_ids
        prompt_len = len(full_ids) - len(cand_ids)
    else:
        prompt_len = len(p_ids)

    x = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)
    logits = model(x)                                                          # (1, T, V)
    log_probs = F.log_softmax(logits, dim=-1)                                  # (1, T, V)

    # The logits at position i predict token i+1. The candidate occupies
    # positions [prompt_len, prompt_len+len(cand_ids)-1] in full_ids; we read
    # log_probs at positions [prompt_len-1, prompt_len+len(cand_ids)-2].
    start = max(prompt_len - 1, 0)
    end   = start + len(cand_ids)
    target = torch.tensor(cand_ids, dtype=torch.long, device=device)
    selected = log_probs[0, start:end, :].gather(-1, target.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(selected.sum().item())
    n_bytes = max(len(cand.encode("utf-8")), 1)
    return sum_lp, n_bytes


def evaluate_task(
    model: LoopedTransformer,
    tokenizer,
    examples: Iterable,
    device: str,
) -> dict:
    correct_acc = 0
    correct_norm = 0
    total = 0
    for prompt, cands, gold in examples:
        scores_raw, scores_norm = [], []
        for c in cands:
            lp, n_bytes = score_continuation(model, tokenizer, prompt, c, device)
            scores_raw.append(lp)
            scores_norm.append(lp / n_bytes)
        pred_acc  = max(range(len(cands)), key=lambda i: scores_raw[i])
        pred_norm = max(range(len(cands)), key=lambda i: scores_norm[i])
        if pred_acc  == gold: correct_acc  += 1
        if pred_norm == gold: correct_norm += 1
        total += 1
    return {
        "n":        total,
        "acc":      correct_acc  / max(total, 1),
        "acc_norm": correct_norm / max(total, 1),
    }


# ──────────────────────────────────────────────
# 3.  Main entry
# ──────────────────────────────────────────────

def evaluate(model_path: str, n_per_task: int = 500, device: str = "cuda",
             tokenizer_name: str = "mistralai/Mistral-7B-v0.1") -> dict:
    print(f"  Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    print(f"  Loading checkpoint: {model_path}")
    model = load_checkpoint(model_path, device=device)
    model.eval()

    results: dict = {}
    accs_norm: list[float] = []
    t0 = time.perf_counter()
    for name, stream in TASKS.items():
        t1 = time.perf_counter()
        print(f"\n  ── {name}  (n_per_task={n_per_task}) ──")
        try:
            res = evaluate_task(model, tokenizer, stream(n_per_task), device)
            elapsed = time.perf_counter() - t1
            print(f"    n={res['n']:4d}  acc={res['acc']:.4f}  acc_norm={res['acc_norm']:.4f}  ({elapsed:.1f}s)")
            results[name] = res
            accs_norm.append(res["acc_norm"])
        except Exception as e:
            print(f"    SKIPPED: {type(e).__name__}: {str(e)[:120]}")
            results[name] = {"error": str(e)[:200]}

    total_elapsed = time.perf_counter() - t0
    core_score = sum(accs_norm) / max(len(accs_norm), 1)
    summary = {
        "core_score":      core_score,
        "tasks":           results,
        "elapsed_s":       total_elapsed,
        "n_per_task":      n_per_task,
        "tasks_completed": len(accs_norm),
    }

    print(f"\n{'='*50}")
    print(f"  CORE   ({len(accs_norm)} tasks, ~{n_per_task} ex each)")
    for name, res in results.items():
        if "acc_norm" in res:
            print(f"    {name:18s}  acc_norm={res['acc_norm']:.4f}")
        else:
            print(f"    {name:18s}  ERROR")
    print(f"  core_score: {core_score:.6f}")
    print(f"  elapsed:    {total_elapsed:.1f}s")
    print(f"{'='*50}\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--n_per_task", type=int, default=500)
    p.add_argument("--tokenizer",  default="mistralai/Mistral-7B-v0.1")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluate(args.model_path, n_per_task=args.n_per_task, device=device,
             tokenizer_name=args.tokenizer)


if __name__ == "__main__":
    main()
