#!/bin/bash
# selfloop Autoresearch — One-time data preparation
# Tokenizes a slice of FineWeb-Edu with the Mistral 32k tokenizer and
# pre-downloads the CORE eval datasets so eval_core.py runs offline.
#
# Usage:
#   bash setup_loop.sh

set -euo pipefail

cd "$(dirname "$0")"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  selfloop Autoresearch — Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Activate shared venv if present
if [ -f "/project/inniang/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source /project/inniang/.venv/bin/activate
fi

# Install/update deps
pip install -r requirements.txt 2>/dev/null || echo "  (pip install skipped or failed — assuming deps already present)"

mkdir -p data checkpoints logs

TRAIN_TOKENS="${SELFLOOP_TRAIN_TOKENS:-500000000}"   # 500 M tokens of train
VAL_TOKENS="${SELFLOOP_VAL_TOKENS:-10000000}"        # 10  M tokens of val

python - <<PY
import os, sys, time
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from datasets import load_dataset

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

TRAIN_BIN = DATA_DIR / "fineweb_edu_train.bin"
VAL_BIN   = DATA_DIR / "fineweb_edu_val.bin"
TRAIN_TARGET = ${TRAIN_TOKENS}
VAL_TARGET   = ${VAL_TOKENS}

print(f"  Loading Mistral-7B-v0.1 tokenizer (vocab=32000)…")
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1", use_fast=True)
assert tok.vocab_size == 32000, f"unexpected vocab_size={tok.vocab_size}"
EOS = tok.eos_token_id
print(f"  EOS token id: {EOS}")

def tokenize_doc(text: str) -> np.ndarray:
    ids = tok.encode(text, add_special_tokens=False)
    ids.append(EOS)
    arr = np.asarray(ids, dtype=np.uint16)
    # sanity: vocab fits in uint16 (32000 < 65536)
    return arr

def materialise(out_path: Path, target_tokens: int, ds_iter, track_bytes: bool = False):
    if out_path.exists() and out_path.stat().st_size >= target_tokens * 2 * 0.95:
        print(f"  {out_path} already exists ({out_path.stat().st_size/1e6:.1f} MB) — skipping")
        consumed = 0
        for doc in ds_iter:
            consumed += 1
            if consumed * 1024 >= target_tokens:
                break
        return
    print(f"  Writing {out_path} (target {target_tokens/1e6:.0f} M tokens)…")
    t0 = time.perf_counter()
    total_tokens = 0
    total_bytes = 0
    chunks = []
    chunk_size = 0
    CHUNK_FLUSH = 50_000_000
    with open(out_path, "wb") as f:
        for doc in ds_iter:
            text = doc["text"]
            if track_bytes:
                total_bytes += len(text.encode("utf-8"))
            arr = tokenize_doc(text)
            chunks.append(arr)
            chunk_size += arr.size
            total_tokens += arr.size
            if chunk_size >= CHUNK_FLUSH:
                np.concatenate(chunks).tofile(f)
                chunks, chunk_size = [], 0
                elapsed = time.perf_counter() - t0
                tps = total_tokens / max(elapsed, 1e-9)
                print(f"    {total_tokens/1e6:7.1f} M tokens   ({tps/1e3:6.1f} k tok/s, {elapsed/60:5.1f} min)")
            if total_tokens >= target_tokens:
                break
        if chunks:
            np.concatenate(chunks).tofile(f)
    elapsed = time.perf_counter() - t0
    print(f"  ✓ {out_path}: {total_tokens/1e6:.1f} M tokens in {elapsed/60:.1f} min")
    if track_bytes:
        import json
        meta_path = out_path.with_suffix(".meta.json")
        meta = {
            "n_tokens":        int(total_tokens),
            "n_bytes":         int(total_bytes),
            "bytes_per_token": total_bytes / max(total_tokens, 1),
            "tokenizer":       "mistralai/Mistral-7B-v0.1",
            "vocab_size":      32000,
            "dtype":           "uint16",
            "source":          "HuggingFaceFW/fineweb-edu (sample-10BT)",
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"  ✓ {meta_path}: bytes_per_token={meta['bytes_per_token']:.4f}")

# Stream FineWeb-Edu sample-10BT (smallest official sample)
print(f"\n  Streaming HuggingFaceFW/fineweb-edu (sample-10BT) …")
ds = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)
ds_iter = iter(ds)

materialise(TRAIN_BIN, TRAIN_TARGET, ds_iter, track_bytes=False)
materialise(VAL_BIN,   VAL_TARGET,   ds_iter, track_bytes=True)

print(f"\n  Pre-downloading CORE eval datasets (offline cache)…")
EVAL_DATASETS = [
    ("Rowan/hellaswag",         None,             "validation"),
    ("allenai/ai2_arc",         "ARC-Easy",       "validation"),
    ("allenai/ai2_arc",         "ARC-Challenge",  "validation"),
    ("ybisk/piqa",              None,             "validation"),
    ("allenai/sciq",            None,             "validation"),
    ("allenai/openbookqa",      "main",           "validation"),
]
for name, config, split in EVAL_DATASETS:
    try:
        d = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
        print(f"    ✓ {name:35s} {(config or '-'):14s} {split:10s} : {len(d):6d} ex")
    except Exception as e:
        print(f"    ✗ {name:35s} {(config or '-'):14s} : {type(e).__name__}: {str(e)[:80]}")

print(f"\n  Checking GPU availability…")
import torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"    GPU: {name}")
    print(f"    VRAM: {vram_gb:.0f} GB")
else:
    print("    (no GPU on this node — that's expected on a login node; sbatch will allocate one)")

print()
print("Setup OK — ready to train")
print("  Smoke run (any GPU):  SELFLOOP_REQUIRE_RTX6000=0 TIME_BUDGET_S=60 python train_loop.py > smoke.log 2>&1")
print("  Single experiment:    python train_loop.py > run.log 2>&1")
print("  6-h sbatch loop:      sbatch sbatch_autoresearch.sh")
PY
