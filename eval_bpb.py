"""
eval_bpb.py — Standalone bits-per-byte evaluator
==================================================
Run this independently of training to verify a claimed val_bpb on the held-out
FineWeb-Edu validation shard.

Usage:
    python eval_bpb.py --model_path checkpoints/<run_id>.pt
    python eval_bpb.py --model_path checkpoints/<run_id>.pt --val_bin data/fineweb_edu_val.bin

Bits-per-byte:
    bpb = sum_nll_nats / (ln(2) * total_bytes)
        = (mean_nll_per_token / ln(2)) / bytes_per_token

The val shard's `bytes_per_token` is recorded in
`data/fineweb_edu_val.meta.json` by setup_loop.sh, so the result is
tokenizer-agnostic.

This file is READ-ONLY in the autoresearch loop.
"""

import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import LoopedTransformer


def evaluate_bpb(
    model: LoopedTransformer,
    val_tokens: np.ndarray,
    bytes_per_token: float,
    block_size: int,
    batch_size: int = 16,
    device: str = "cuda",
    max_windows: int | None = None,
) -> dict:
    """
    Compute bpb on a contiguous tokenized validation shard.

    Walks non-overlapping (block_size,) windows. For each window we evaluate the
    cross-entropy of every position 1..T (i.e. every target token), summed in
    nats, then convert to bits-per-byte.
    """
    model.eval()
    n_tokens = val_tokens.shape[0]
    win = block_size
    # number of full windows
    n_windows = (n_tokens - 1) // win   # leave 1 token trailing for the +1 shift
    if max_windows is not None:
        n_windows = min(n_windows, max_windows)

    total_nll_nats = 0.0
    total_targets  = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for start_w in range(0, n_windows, batch_size):
            end_w = min(start_w + batch_size, n_windows)
            B = end_w - start_w
            x = np.empty((B, win), dtype=np.int64)
            y = np.empty((B, win), dtype=np.int64)
            for i, w in enumerate(range(start_w, end_w)):
                offset = w * win
                x[i] = val_tokens[offset : offset + win]
                y[i] = val_tokens[offset + 1 : offset + win + 1]
            x_t = torch.from_numpy(x).to(device, non_blocking=True)
            y_t = torch.from_numpy(y).to(device, non_blocking=True)

            logits = model(x_t)            # (B, T, V)
            # token-level nll in nats
            nll = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y_t.view(-1),
                reduction="sum",
            )
            total_nll_nats += float(nll.item())
            total_targets  += B * win

    elapsed = time.perf_counter() - t0
    mean_nll_per_token_nats = total_nll_nats / max(total_targets, 1)
    bpt = mean_nll_per_token_nats / math.log(2)              # bits per token
    bpb = bpt / bytes_per_token                              # bits per byte

    return {
        "bpb":               bpb,
        "bits_per_token":    bpt,
        "mean_nll_nats":     mean_nll_per_token_nats,
        "tokens_evaluated":  total_targets,
        "windows":           n_windows,
        "bytes_per_token":   bytes_per_token,
        "elapsed_s":         elapsed,
    }


def load_checkpoint(path: str, device: str = "cuda") -> LoopedTransformer:
    """Load a LoopedTransformer state_dict written by train_loop.py."""
    state = torch.load(path, map_location=device, weights_only=False)
    cfg   = state["config"]
    model = LoopedTransformer(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        num_loops=cfg["num_loops"],
        block_size=cfg["block_size"],
    ).to(device)
    model.load_state_dict(state["model"])
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True, help="checkpoint .pt file")
    p.add_argument("--val_bin", default="data/fineweb_edu_val.bin")
    p.add_argument("--meta",     default="data/fineweb_edu_val.meta.json")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_windows", type=int, default=None,
                   help="limit number of windows (for speed); default uses all")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    meta = json.loads(Path(args.meta).read_text())
    bpt_target = meta["bytes_per_token"]
    print(f"  Val shard: {args.val_bin} ({meta['n_tokens']:,} tokens, {meta['n_bytes']:,} bytes, {bpt_target:.4f} B/tok)")

    val_tokens = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    print(f"  Loaded val tokens: {val_tokens.shape[0]:,}")

    print(f"  Loading checkpoint: {args.model_path}")
    model = load_checkpoint(args.model_path, device=device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {n_params/1e6:.2f}M params, num_loops={model.num_loops}, block_size={model.block_size}")

    res = evaluate_bpb(
        model,
        val_tokens,
        bytes_per_token=bpt_target,
        block_size=model.block_size,
        batch_size=args.batch_size,
        device=device,
        max_windows=args.max_windows,
    )

    print(f"\n{'='*50}")
    print(f"  bpb              : {res['bpb']:.4f}")
    print(f"  bits_per_token   : {res['bits_per_token']:.4f}")
    print(f"  mean_nll_nats    : {res['mean_nll_nats']:.4f}")
    print(f"  tokens_evaluated : {res['tokens_evaluated']:,}")
    print(f"  windows          : {res['windows']:,}")
    print(f"  elapsed          : {res['elapsed_s']:.1f}s")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
