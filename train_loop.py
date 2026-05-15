"""
selfloop Autoresearch — 8-GPU DDP Looped Transformer on FineWeb-Edu
=====================================================================
Goal: minimise in-loop val_bpb (bits-per-byte on fixed random validation
windows from a held-out FineWeb-Edu shard) in 15 minutes of wall-clock training
on 8 × NVIDIA RTX 6000 Ada with a ~14.5M looped transformer (16 iterations of
a single shared block, with a learned timestep embedding added at each
iteration — Saunshi 2502.17416 + Kevin671 2410.01405).

Distributed via torchrun (single-node, 8 GPUs). Gradients are all-reduced by
DDP; only rank 0 logs, validates, checkpoints, and runs the post-training
CORE eval. For grad-accum we use `model.no_sync()` on all but the last micro
step to skip redundant all-reduces.

Use eval_bpb.py separately to verify a checkpoint on the full contiguous
validation shard before making full-shard bpb claims.

This is the ONLY file the autoresearch agent modifies.
Everything is fair game: NUM_LOOPS, optimiser, batch size, LR schedule,
gradient accumulation, dropout, weight init, etc. The architecture file
(model.py) and the evaluators (eval_bpb.py, eval_core.py) are read-only.

Run:
    torchrun --standalone --nnodes=1 --nproc_per_node=8 train_loop.py > run.log 2>&1

Set NPROC_PER_NODE=1 in the env (and skip torchrun) for a single-GPU debug run.
"""

import contextlib, json, math, os, sys, time, uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW

from model import LoopedTransformer

# ──────────────────────────────────────────────
# 0.  Hyperparameters (ALL in one place — tune freely)
# ──────────────────────────────────────────────

# Time / hardware
TIME_BUDGET_S    = int(os.environ.get("TIME_BUDGET_S", 900))    # 15 minutes default
REQUIRE_RTX6000  = os.environ.get("SELFLOOP_REQUIRE_RTX6000", "1").lower() not in {"0", "false", "no"}

# Data
DATA_DIR  = Path("data")
TRAIN_BIN = DATA_DIR / "fineweb_edu_train.bin"
VAL_BIN   = DATA_DIR / "fineweb_edu_val.bin"
VAL_META  = DATA_DIR / "fineweb_edu_val.meta.json"

# Model architecture (matches model.py defaults → ~14.5M params)
VOCAB_SIZE  = 32000
D_MODEL     = 384
N_HEAD      = 6
NUM_LOOPS   = 16
BLOCK_SIZE  = 1024

# Training schedule — warmup → stable (flat LR_MAX) → cosine cool-down (WSD).
# exp11 doubles BATCH_SIZE 16→32 so each step ~2× tokens; step count drops from
# ~5670 to ~2900 → all schedule landmarks halved. With BATCH=32 the linear scaling
# rule wants LR ~2× higher anyway, so the current 1.6e-3 is at-or-below optimal.
TOTAL_STEPS    = 100_000          # loop ceiling — wall-clock budget stops the run first
WARMUP_STEPS   = 250              # exp11: 500→250 (halved with batch doubling)
STABLE_STEPS   = 2_200            # hold LR_MAX flat through this step …
DECAY_END_STEP = 2_700            # … then cosine-decay LR_MAX→LR_MIN by here
LR_MAX         = 1.6e-3           # exp8: 1.33× exp7's 1.2e-3 — model is strongly LR-bound (exp5)
                                  # and the WSD cool-down can absorb the extra late-stage noise.
LR_MIN         = 1.6e-5           # exp10: cool-down floor → ≈ LR_MAX/100 (was /10); decay-to-near-zero
                                  # is the textbook WSD recipe and usually lands a touch lower.
GRAD_CLIP      = 1.0
WEIGHT_DECAY   = 0.10

# Batch (PER-RANK micro-batch under DDP)
BATCH_SIZE       = 32             # exp11: 16→32 per-GPU; eff. batch 256 seqs × 1024 tok = 262k tok/step
GRAD_ACCUM_STEPS = 1              # global effective batch = BATCH_SIZE × GRAD_ACCUM_STEPS × world_size

# Validation (in-loop, rank-0 only)
VAL_EVERY        = 125            # exp11: 250→125 to keep ~20 val checkpoints across the shorter step count
VAL_WINDOWS      = 64             # 64 × 1024 ≈ 65 k tokens per val
VAL_BATCH_SIZE   = 16

# Checkpoints / logging
SEED      = 42
LOG_EVERY = 25
SAVE_DIR  = "checkpoints"

# CORE eval at end (rank 0 only)
CORE_EVAL_AT_END   = True
CORE_N_PER_TASK    = 200

# ──────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)


# ──────────────────────────────────────────────
# 1.  DDP setup helpers
# ──────────────────────────────────────────────

def setup_distributed() -> tuple[int, int, bool]:
    """Initialise torchrun-style distributed. Returns (local_rank, world_size, is_ddp)."""
    if "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        world_size = dist.get_world_size()
        return local_rank, world_size, True
    torch.cuda.set_device(0)
    return 0, 1, False


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


# ──────────────────────────────────────────────
# 2.  Data loader (memmap)
# ──────────────────────────────────────────────

def load_token_memmap(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `bash setup_loop.sh` first")
    return np.memmap(path, dtype=np.uint16, mode="r")


def random_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n = tokens.shape[0]
    starts = rng.integers(low=0, high=n - block_size - 1, size=batch_size)
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)
    for i, s in enumerate(starts):
        x[i] = tokens[s : s + block_size]
        y[i] = tokens[s + 1 : s + 1 + block_size]
    return torch.from_numpy(x), torch.from_numpy(y)


# ──────────────────────────────────────────────
# 3.  In-loop bpb validation (rank-0 only; barrier on others)
# ──────────────────────────────────────────────

@torch.no_grad()
def validate_bpb(
    inner_model: LoopedTransformer,
    val_tokens: np.ndarray,
    val_starts: np.ndarray,
    bytes_per_token: float,
    block_size: int,
    batch_size: int,
    device,
    autocast_dtype,
) -> dict:
    inner_model.eval()
    total_nll_nats = 0.0
    total_targets  = 0
    for i in range(0, len(val_starts), batch_size):
        s_chunk = val_starts[i : i + batch_size]
        B = len(s_chunk)
        x = np.empty((B, block_size), dtype=np.int64)
        y = np.empty((B, block_size), dtype=np.int64)
        for k, s in enumerate(s_chunk):
            x[k] = val_tokens[s : s + block_size]
            y[k] = val_tokens[s + 1 : s + 1 + block_size]
        x_t = torch.from_numpy(x).to(device, non_blocking=True)
        y_t = torch.from_numpy(y).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            logits = inner_model(x_t)
        nll = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            reduction="sum",
        )
        total_nll_nats += float(nll.item())
        total_targets  += B * block_size

    mean_nll = total_nll_nats / max(total_targets, 1)
    bpt = mean_nll / math.log(2)
    bpb = bpt / bytes_per_token
    inner_model.train()
    return {"bpb": bpb, "bits_per_token": bpt, "mean_nll": mean_nll, "tokens": total_targets}


# ──────────────────────────────────────────────
# 4.  LR schedule
# ──────────────────────────────────────────────

def lr_at(step: int, warmup: int, stable_end: int, decay_end: int, lr_min: float, lr_max: float) -> float:
    if step < warmup:
        return lr_max * step / max(warmup, 1)
    if step < stable_end:
        return lr_max
    pct = (step - stable_end) / max(decay_end - stable_end, 1)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(pct, 1.0)))
    return lr_min + (lr_max - lr_min) * cos


def set_lr(optimizer, lr: float):
    for g in optimizer.param_groups:
        g["lr"] = lr


def ddp_should_stop(local_stop: bool, device: torch.device, is_ddp: bool) -> bool:
    """Return True on all ranks if any rank reached the wall-clock budget."""
    if not is_ddp:
        return local_stop
    stop_t = torch.tensor([1 if local_stop else 0], dtype=torch.int32, device=device)
    dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
    return bool(stop_t.item())


# ──────────────────────────────────────────────
# 5.  Main
# ──────────────────────────────────────────────

def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — submit with sbatch_autoresearch.sh.")

    local_rank, world_size, is_ddp = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    dev_name = torch.cuda.get_device_name(device)

    if REQUIRE_RTX6000 and "RTX 6000" not in dev_name:
        if is_main():
            print(f"  WARN: expected RTX 6000 Ada but rank 0 sees {dev_name}; "
                  "set SELFLOOP_REQUIRE_RTX6000=0 to silence this. Aborting.")
        cleanup_distributed()
        raise RuntimeError(f"unexpected GPU: {dev_name}")

    autocast_dtype = torch.bfloat16
    run_id = uuid.uuid4().hex[:8]
    if is_ddp:
        # Broadcast a single run_id from rank 0 so all ranks share it
        run_id_t = torch.tensor(list(run_id.encode()), dtype=torch.uint8, device=device)
        dist.broadcast(run_id_t, src=0)
        run_id = bytes(run_id_t.cpu().numpy()).decode()

    # ── Load data ─────────────────────────────
    train_tokens = load_token_memmap(TRAIN_BIN)
    val_tokens   = load_token_memmap(VAL_BIN)
    meta = json.loads(VAL_META.read_text())
    bytes_per_token = float(meta["bytes_per_token"])

    val_rng = np.random.default_rng(SEED)
    val_starts = val_rng.integers(low=0, high=val_tokens.shape[0] - BLOCK_SIZE - 1, size=VAL_WINDOWS)

    if is_main():
        print(f"\n{'='*60}")
        print(f"  selfloop Autoresearch  |  run_id={run_id}")
        print(f"  GPU per rank : {dev_name}")
        print(f"  World size   : {world_size}  ({'DDP' if is_ddp else 'single-GPU'})")
        print(f"  VRAM/GPU     : {torch.cuda.get_device_properties(device).total_memory/1e9:.0f} GB")
        print(f"  Train tokens : {train_tokens.shape[0]:,}")
        print(f"  Val tokens   : {val_tokens.shape[0]:,}  (B/tok={bytes_per_token:.4f})")
        print(f"  Eff. batch   : {BATCH_SIZE} × {GRAD_ACCUM_STEPS} × {world_size} = {BATCH_SIZE*GRAD_ACCUM_STEPS*world_size} sequences/step")
        print(f"  Tokens/step  : {BATCH_SIZE*GRAD_ACCUM_STEPS*world_size*BLOCK_SIZE:,}")
        print(f"  Budget       : {TIME_BUDGET_S}s")
        print(f"{'='*60}\n")

    # ── Build model ───────────────────────────
    model = LoopedTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_head=N_HEAD,
        num_loops=NUM_LOOPS,
        block_size=BLOCK_SIZE,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    inner_model = model.module if is_ddp else model
    model = torch.compile(model)

    if is_main():
        print(f"  Model        : LoopedTransformer  d_model={D_MODEL} n_head={N_HEAD} num_loops={NUM_LOOPS}")
        print(f"  Params       : {n_params:,}  (~{n_params/1e6:.2f} M)")

    # ── Optimiser ─────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=LR_MAX, betas=(0.9, 0.95), eps=1e-8,
        weight_decay=WEIGHT_DECAY, fused=True,
    )

    # ── Training loop ─────────────────────────
    rank = dist.get_rank() if is_ddp else 0
    train_rng = np.random.default_rng(SEED + 1 + 1000 * rank)   # disjoint windows per rank
    t_start = time.perf_counter()
    best_bpb = float("inf")
    best_ckpt: Path | None = None
    step = 0
    total_tokens_seen = 0
    peak_vram = 0
    accum_loss = 0.0

    if is_main():
        print(f"\n  🏁 TRAIN  budget={TIME_BUDGET_S}s\n")

    for step in range(1, TOTAL_STEPS + 1):
        elapsed = time.perf_counter() - t_start
        if ddp_should_stop(elapsed >= TIME_BUDGET_S, device, is_ddp):
            if is_main():
                print(f"\n  ⏰ time budget reached at step {step}")
            break

        lr = lr_at(step, WARMUP_STEPS, STABLE_STEPS, DECAY_END_STEP, LR_MIN, LR_MAX)
        set_lr(optimizer, lr)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for accum_idx in range(GRAD_ACCUM_STEPS):
            is_last = accum_idx == GRAD_ACCUM_STEPS - 1
            sync_ctx = (model.no_sync() if (is_ddp and not is_last) else contextlib.nullcontext())
            with sync_ctx:
                x, y = random_batch(train_tokens, BATCH_SIZE, BLOCK_SIZE, train_rng)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    _, loss = model(x, y)
                loss = loss / GRAD_ACCUM_STEPS
                loss.backward()
                step_loss += float(loss.item())
                total_tokens_seen += BATCH_SIZE * BLOCK_SIZE

        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))
        accum_loss += step_loss

        if is_main() and step % LOG_EVERY == 0:
            mean_loss = accum_loss / LOG_EVERY
            tps = total_tokens_seen * world_size / max(elapsed, 1e-9)
            print(
                f"  step {step:5d} | {elapsed:6.0f}s | "
                f"loss {mean_loss:.4f} | lr {lr:.2e} | "
                f"tok/s {tps/1e3:7.1f}k | "
                f"vram {peak_vram/1e9:5.2f}G"
            )
            accum_loss = 0.0

        if step % VAL_EVERY == 0:
            if is_main():
                res = validate_bpb(
                    inner_model, val_tokens, val_starts,
                    bytes_per_token=bytes_per_token,
                    block_size=BLOCK_SIZE,
                    batch_size=VAL_BATCH_SIZE,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
                star = " ★" if res["bpb"] < best_bpb else ""
                print(f"\n  ═ VAL step {step:5d}  bpb {res['bpb']:.4f}  bpt {res['bits_per_token']:.4f}{star} ═\n")
                if res["bpb"] < best_bpb:
                    best_bpb = res["bpb"]
                    ckpt_dir = Path(SAVE_DIR)
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    best_ckpt = ckpt_dir / f"{run_id}.pt"
                    torch.save({
                        "model":  inner_model.state_dict(),
                        "config": {
                            "vocab_size": VOCAB_SIZE, "d_model": D_MODEL, "n_head": N_HEAD,
                            "num_loops": NUM_LOOPS,   "block_size": BLOCK_SIZE,
                        },
                        "step": step, "bpb": best_bpb, "run_id": run_id,
                    }, best_ckpt)
            if is_ddp:
                dist.barrier()

    # ── Final val if not already done ─────────
    if step % VAL_EVERY != 0 and is_main():
        res = validate_bpb(
            inner_model, val_tokens, val_starts,
            bytes_per_token=bytes_per_token,
            block_size=BLOCK_SIZE,
            batch_size=VAL_BATCH_SIZE,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        if res["bpb"] < best_bpb:
            best_bpb = res["bpb"]
            ckpt_dir = Path(SAVE_DIR)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt = ckpt_dir / f"{run_id}.pt"
            torch.save({
                "model":  inner_model.state_dict(),
                "config": {
                    "vocab_size": VOCAB_SIZE, "d_model": D_MODEL, "n_head": N_HEAD,
                    "num_loops": NUM_LOOPS,   "block_size": BLOCK_SIZE,
                },
                "step": step, "bpb": best_bpb, "run_id": run_id,
            }, best_ckpt)

    if is_ddp:
        dist.barrier()

    elapsed = time.perf_counter() - t_start
    peak_vram_mb = peak_vram / (1024 ** 2)
    total_tokens_M = total_tokens_seen * world_size / 1e6  # all-rank tokens

    # ── Autoresearch summary block (REQUIRED FORMAT, rank-0 only) ────
    if is_main():
        print(f"\n{'='*60}")
        print(f"  val_bpb:           {best_bpb:.6f}")
        print(f"  training_seconds:  {elapsed:.1f}")
        print(f"  total_seconds:     {elapsed:.1f}")
        print(f"  peak_vram_mb:      {peak_vram_mb:.1f}")
        print(f"  total_tokens_M:    {total_tokens_M:.1f}")
        print(f"  num_steps:         {step}")
        print(f"  num_params_M:      {n_params/1e6:.2f}")
        print(f"  num_loops:         {NUM_LOOPS}")
        print(f"  world_size:        {world_size}")
        print(f"  best_ckpt:         {best_ckpt or 'none'}")
        print(f"{'='*60}")

    # ── CORE downstream eval (rank 0 only, after tearing down DDP) ──
    if is_main() and CORE_EVAL_AT_END and best_ckpt is not None:
        # Free training-time state before reloading model in eval_core
        del model, inner_model
        torch.cuda.empty_cache()
        if is_ddp:
            cleanup_distributed()
        try:
            import eval_core
            summary = eval_core.evaluate(
                str(best_ckpt),
                n_per_task=CORE_N_PER_TASK,
                device="cuda",
            )
            print(f"  core_score:        {summary['core_score']:.6f}")
        except Exception as e:
            print(f"  core_score:        0.000000   ({type(e).__name__}: {str(e)[:100]})")
    elif is_main():
        print(f"  core_score:        0.000000   (no checkpoint or CORE disabled)")
        if is_ddp:
            cleanup_distributed()
    else:
        if is_ddp:
            cleanup_distributed()


if __name__ == "__main__":
    try:
        train()
    finally:
        cleanup_distributed()
