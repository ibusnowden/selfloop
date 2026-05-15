# selfloop Autoresearch — Looped Transformer on FineWeb-Edu

This is an experiment to have the LLM do its own pretraining research on a
**~14.5M-parameter looped transformer** (single shared block applied 16 times,
with a learned timestep embedding added at each iteration).

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `may04`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current `main`.
3. **Read the in-scope files**: the repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `train_loop.py` — the file you modify. Optimiser, batch size, NUM_LOOPS, LR schedule, weight init, dropout, gradient accumulation, etc.
   - `model.py` — architecture (DO NOT MODIFY). Read it so you know what knobs you have.
   - `eval_bpb.py` — standalone bpb verifier (DO NOT MODIFY).
   - `eval_core.py` — standalone CORE downstream eval (DO NOT MODIFY).
4. **Verify data exists**: tokenised FineWeb-Edu must already live under `data/`. If `data/fineweb_edu_train.bin` or `data/fineweb_edu_val.bin` is missing, run `bash setup_loop.sh` (one-time, ~10–20 min).
5. **Initialise results.tsv**: create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single bigTiger node with 8 × RTX 6000 Ada (DDP via torchrun). The training script runs for a **fixed time budget of 15 minutes** (wall clock training time) plus ~1–2 minutes of CORE eval at the end. Launch it as: `torchrun --standalone --nnodes=1 --nproc_per_node=8 train_loop.py > run.log 2>&1`.

For a quick single-GPU debug run: `NPROC_PER_NODE=1 SELFLOOP_REQUIRE_RTX6000=0 TIME_BUDGET_S=60 python train_loop.py > smoke.log 2>&1`.

**What you CAN do:**
- Modify `train_loop.py` — this is the only file you edit. Everything is fair game: NUM_LOOPS, optimiser, batch size (per-rank micro-batch), gradient accumulation, learning rate schedule, weight init, dropout, layernorm placement, warmup, weight decay, etc.
- BATCH_SIZE is **per-GPU**; effective batch is `BATCH_SIZE × GRAD_ACCUM_STEPS × world_size` (= 8 ranks). Tune accordingly.

**What you CANNOT do:**
- Modify `model.py`, `eval_bpb.py`, `eval_core.py`, or `setup_loop.sh`. They are read-only.
- Install new packages or add dependencies. You can only use what's already in `requirements.txt`.
- Modify the data pipeline (the tokenised FineWeb-Edu shard is fixed).

**The goal is simple: get the lowest in-loop `val_bpb` (bits-per-byte on fixed random windows from the held-out FineWeb-Edu shard).** Since the time budget is fixed, you don't need to worry about training time — it's always 15 minutes.

Evaluation contract:

- `val_bpb` is the primary keep/discard metric. It is emitted by `train_loop.py` on a fixed random 64-window validation sample, lower is better, and this is what goes in `results.tsv`.
- `core_score` is a downstream sanity-check. It averages byte-normalized multiple-choice accuracy over HellaSwag / ARC-Easy / ARC-Challenge / SciQ / OpenBookQA, higher is better, but it does not decide keep/discard.
- `eval_bpb.py` is the standalone full-shard verifier. Do not describe a `results.tsv` value as full validation-shard bpb unless you actually reran `eval_bpb.py` on that checkpoint.

`core_score` (downstream multiple-choice accuracy on HellaSwag / ARC-E / ARC-C / SciQ / OpenBookQA) is also reported at the end of every run as a sanity-check. **It is informational and does NOT drive keep/discard.** Only `val_bpb` does.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically (RTX 6000 Ada = 48 GB per GPU; reported `peak_vram_mb` is the per-rank peak, not summed).

**Simplicity criterion**: all else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal-or-better val_bpb is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: your very first run should always be the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
val_bpb:           1.123456
training_seconds:  900.1
total_seconds:     1015.3
peak_vram_mb:      18234.5
total_tokens_M:    1965.4
num_steps:         12000
num_params_M:      14.46
num_loops:         16
world_size:        8
best_ckpt:         checkpoints/abcd1234.pt
core_score:        0.234567
```

You can extract the key metrics from the log file:

```
grep "^val_bpb:\|^core_score:\|^peak_vram_mb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 6 columns:

```
commit  val_bpb  core_score  memory_gb  status  description
```

1. `git commit` hash (short, 7 chars)
2. in-loop `val_bpb` achieved (lower is better, e.g. `1.123456`) — use `99.999999` for crashes
3. `core_score` (higher is better, e.g. `0.234567`) — use `0.000000` for crashes or when CORE eval errored
4. peak memory in GB, round to .1f (e.g. `18.2` — divide `peak_vram_mb` by 1024) — use `0.0` for crashes
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit   val_bpb    core_score  memory_gb  status   description
a1b2c3d  1.234567   0.215000    18.2       keep     baseline: NUM_LOOPS=16, AdamW, cosine 6e-4
b2c3d4e  1.198765   0.231000    18.4       keep     batch 32, accum 1
c3d4e5f  1.250000   0.190000    18.0       discard  NUM_LOOPS=8 (worse, fewer params shared)
d4e5f6g  99.999999  0.000000    0.0        crash    OOM at batch 64
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/may04`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on.
2. Tune `train_loop.py` with an experimental idea by directly hacking the code.
3. `git commit`.
4. Run the experiment: `python train_loop.py > run.log 2>&1` (redirect everything — do NOT use `tee` or let output flood your context).
5. Read out the results: `grep "^val_bpb:\|^core_score:\|^peak_vram_mb:" run.log`.
6. If the grep output for `val_bpb` is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the `results.tsv` file, leave it untracked by git).
8. If `val_bpb` improved (lower), you "advance" the branch, keeping the git commit.
9. If `val_bpb` is equal or worse, you `git reset` back to where you started.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind, but you should probably do this very, very sparingly (if ever).

**Timeout**: each experiment should take ~15 minutes of training plus ~1–2 minutes of CORE eval. If a run exceeds 25 minutes total, kill it and treat it as a failure (discard and revert).

**Crashes**: if a run crashes (OOM, or a bug, or etc.), use your judgment. If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log `crash` as the status in the tsv, and move on. **A CORE eval failure alone is NOT a crash** — `train_loop.py` catches CORE exceptions and prints `core_score: 0.000000`; the run is still valid as long as `val_bpb` was produced.

**NEVER STOP**: once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read the in-scope files for new angles, try combining previous near-misses, try more radical changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~17 minutes then you can run approx 3–4/hour, for a total of about 24–32 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept.
