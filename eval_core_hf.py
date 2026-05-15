"""eval_core_hf.py — same 6-task CORE eval as eval_core.py, but for HuggingFace causal LMs.

Used to produce SCALE-MATCHED baselines (Pythia-14M / 70M / 160M, GPT-Neo-125M, …) on the
identical task generators + identical n_per_task + identical acc/acc_norm scoring as we use
for the selfloop LoopedTransformer.  This lets us compare apples-to-apples at fixed compute
+ fixed eval methodology, without trying to recover a real DCLM-CORE-comparable number
(which would require lm-evaluation-harness + 22 tasks + centering + few-shot; see notes
in the draft).

Each baseline model is loaded with ITS OWN tokenizer (Pythia / GPT-Neo use the GPT-NeoX BPE
or the GPT-2 BPE — different from our selfloop checkpoints which use Mistral-7B-v0.1).  Per-
example ranking of candidates is tokenizer-fair (same tokenizer used for all candidates of
a given example); the acc_norm "bytes" denominator is bytes-of-the-raw-text and so is
tokenizer-independent.

Usage:
  python eval_core_hf.py --model EleutherAI/pythia-70m --n_per_task 200 \
       --out logs/core_eval_baselines/pythia-70m.log
"""

from __future__ import annotations

import argparse, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_core  # re-use TASKS + evaluate_task; we provide a parallel score_continuation


@torch.no_grad()
def score_continuation_hf(model, tokenizer, prompt: str, cand: str, device: str, max_len: int):
    """Same contract as eval_core.score_continuation but for a HF causal-LM forward pass."""
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + cand, add_special_tokens=False)
    cand_ids = full_ids[len(p_ids):]
    if len(cand_ids) == 0:
        return -1e9, max(len(cand.encode("utf-8")), 1)

    # Truncate the same way eval_core does — match the protocol.
    if len(cand_ids) > max_len - 1:
        cand_ids = cand_ids[: max_len - 1]
    if len(full_ids) > max_len:
        full_ids = full_ids[: len(full_ids) - len(cand_ids)][-(max_len - len(cand_ids)):] + cand_ids
        prompt_len = len(full_ids) - len(cand_ids)
    else:
        prompt_len = len(p_ids)

    x = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    out = model(x)
    logits = out.logits if hasattr(out, "logits") else out[0]      # (1, T, V)
    log_probs = F.log_softmax(logits, dim=-1)

    start = max(prompt_len - 1, 0)
    end = start + len(cand_ids)
    target = torch.tensor(cand_ids, dtype=torch.long, device=device)
    selected = log_probs[0, start:end, :].gather(-1, target.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(selected.sum().item())
    n_bytes = max(len(cand.encode("utf-8")), 1)
    return sum_lp, n_bytes


def evaluate_task_hf(model, tokenizer, examples, device, max_len: int) -> dict:
    correct_acc = correct_norm = total = 0
    for prompt, cands, gold in examples:
        scores_raw, scores_norm = [], []
        for c in cands:
            lp, n_bytes = score_continuation_hf(model, tokenizer, prompt, c, device, max_len)
            scores_raw.append(lp)
            scores_norm.append(lp / n_bytes)
        if max(range(len(cands)), key=lambda i: scores_raw[i])  == gold: correct_acc  += 1
        if max(range(len(cands)), key=lambda i: scores_norm[i]) == gold: correct_norm += 1
        total += 1
    return {"n": total, "acc": correct_acc / max(total, 1), "acc_norm": correct_norm / max(total, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF hub name or local path of a causal LM")
    p.add_argument("--n_per_task", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = p.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    print(f"  Loading model: {args.model}  (dtype={args.dtype})")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    max_len = getattr(model.config, "max_position_embeddings", None) or 2048
    print(f"  vocab_size={tokenizer.vocab_size}  max_len={max_len}  params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    results, accs_norm = {}, []
    t0 = time.perf_counter()
    for name, stream in eval_core.TASKS.items():
        t1 = time.perf_counter()
        print(f"\n  ── {name}  (n_per_task={args.n_per_task}) ──")
        try:
            res = evaluate_task_hf(model, tokenizer, stream(args.n_per_task), args.device, max_len)
            elapsed = time.perf_counter() - t1
            print(f"    n={res['n']:4d}  acc={res['acc']:.4f}  acc_norm={res['acc_norm']:.4f}  ({elapsed:.1f}s)")
            results[name] = res
            accs_norm.append(res["acc_norm"])
        except Exception as e:
            print(f"    SKIPPED: {type(e).__name__}: {str(e)[:160]}")
            results[name] = {"error": str(e)[:200]}

    core = sum(accs_norm) / max(len(accs_norm), 1)
    print(f"\n{'='*50}\n  CORE   ({len(accs_norm)} tasks, ~{args.n_per_task} ex each)")
    for name, res in results.items():
        if "acc_norm" in res:
            print(f"    {name:18s}  acc_norm={res['acc_norm']:.4f}")
        else:
            print(f"    {name:18s}  ERROR")
    print(f"  core_score: {core:.6f}\n  elapsed:    {time.perf_counter()-t0:.1f}s\n{'='*50}\n")


if __name__ == "__main__":
    main()
