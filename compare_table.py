#!/usr/bin/env python3
"""compare_table.py — unified comparison table: 11 selfloop runs + 4 scale-matched HF baselines,
on the same 6-task / n=200 / acc_norm protocol.

Outputs a markdown table with:
  - per-task acc_norm columns (HellaSwag, ARC-E, ARC-C, PIQA, SciQ, OBQA)
  - raw_mean column        — simple mean of the 6 acc_norms (our "CORE" so far)
  - centered_clamp column  — DCLM-style centering: max(0, (acc-chance)/(1-chance)), then mean
                             A "what would DCLM CORE-style scoring look like on our 6 tasks" view.

Per-task random baselines (DCLM-aligned):
  HellaSwag 0.25, ARC-E 0.25, ARC-C 0.25, PIQA 0.50, SciQ 0.25, OBQA 0.25.

Reads:
  logs/core_eval/<run_id>.log           — selfloop per-checkpoint
  logs/core_eval_baselines/<tag>.log    — HF baseline per-model
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent
SELFLOOP_DIR = ROOT / "logs" / "core_eval"
BASELINES_DIR = ROOT / "logs" / "core_eval_baselines"

# (display_tag, label_for_log_file, params_M, val_bpb)
SELFLOOP = [
    ("baseline       (~14.5M, val 1.359)",   "3598e39c", 14.5,  1.358636),
    ("exp2 batch16   (~14.5M, val 1.357)",   "16fa6c83", 14.5,  1.357120),
    ("exp2b batch32  (~14.5M, val 1.370)",   "3c7559e7", 14.5,  1.370127),
    ("exp3 compile   (~14.5M, val 1.353)",   "69cc8ece", 14.5,  1.353249),
    ("exp4 cosine    (~14.5M, val 1.371)",   "5a31c82f", 14.5,  1.371323),
    ("exp5 lr 1.2e-3 (~14.5M, val 1.331)",   "9f42352c", 14.5,  1.330775),
    ("exp6 lr 2.4e-3 (~14.5M, crash ~1.339)","e0429956", 14.5,  None),
    ("exp7 WSD       (~14.5M, val 1.296)",   "9d8a68bd", 14.5,  1.295531),
    ("exp8 lr 1.6e-3 (~14.5M, val 1.291)",   "b84856a8", 14.5,  1.291231),
    ("exp9 longer    (~14.5M, crash ~1.290)","19fed9e2", 14.5,  None),
    ("exp10 deep WSD (~14.5M, val 1.289)",   "d09d8511", 14.5,  1.288701),
]

BASELINES = [
    ("Pythia-14M",       "pythia-14m",     14.1, None),
    ("Pythia-70M",       "pythia-70m",     70.4, None),
    ("Pythia-160M",      "pythia-160m",   162.3, None),
    ("GPT-Neo-125M",     "gpt-neo-125m",  125.2, None),
]

TASK_ORDER = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa"]
TASK_DISPLAY = {
    "hellaswag": "HSwag", "arc_easy": "ARC-E", "arc_challenge": "ARC-C",
    "piqa": "PIQA", "sciq": "SciQ", "openbookqa": "OBQA",
}
RANDOM_BASELINE = {
    "hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25,
    "piqa": 0.50, "sciq": 0.25, "openbookqa": 0.25,
}

PER_TASK_RE = re.compile(
    r"──\s+(\S+)\s+\(n_per_task=\d+\).+?n=\s*(\d+)\s+acc=(\d\.\d+)\s+acc_norm=(\d\.\d+)",
    re.DOTALL,
)


def parse_log(p: Path) -> dict[str, float]:
    """Return {task: acc_norm} for each task found; missing keys → not present."""
    if not p.exists():
        return {}
    out = {}
    for m in PER_TASK_RE.finditer(p.read_text(errors="replace")):
        task = m.group(1).lower()
        out[task] = float(m.group(4))
    return out


def centered_mean(per_task: dict[str, float]) -> float:
    """DCLM-style centering: max(0, (acc - random) / (1 - random)); mean over available tasks."""
    vals = [
        max(0.0, (per_task[t] - RANDOM_BASELINE[t]) / (1.0 - RANDOM_BASELINE[t]))
        for t in TASK_ORDER if t in per_task
    ]
    return sum(vals) / len(vals) if vals else float("nan")


def raw_mean(per_task: dict[str, float]) -> float:
    vals = [per_task[t] for t in TASK_ORDER if t in per_task]
    return sum(vals) / len(vals) if vals else float("nan")


def row_to_md(tag: str, params_M: float, val_bpb, per_task: dict[str, float]) -> str:
    raw = raw_mean(per_task)
    centered = centered_mean(per_task)
    cells = [tag, f"{params_M:.1f}M"]
    cells.append(f"{val_bpb:.3f}" if isinstance(val_bpb, float) else "—")
    for t in TASK_ORDER:
        cells.append(f"{per_task[t]:.3f}" if t in per_task else "—")
    cells.append(f"{raw:.4f}" if not (raw != raw) else "—")  # NaN check
    cells.append(f"{centered:.4f}" if not (centered != centered) else "—")
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    hdr = ["Model / Run", "Params", "val_bpb"] + [TASK_DISPLAY[t] for t in TASK_ORDER] + ["Raw mean", "Centered (DCLM-style)"]
    lines = ["| " + " | ".join(hdr) + " |",
             "|" + "|".join(["---"] * len(hdr)) + "|"]

    # selfloop runs
    for tag, label, params, vbpb in SELFLOOP:
        per_task = parse_log(SELFLOOP_DIR / f"{label}.log")
        lines.append(row_to_md(tag, params, vbpb, per_task))

    # blank separator row (markdown tables don't have section breaks, so use a "---" row)
    lines.append("| **— baselines —** |" + "|" * (len(hdr) - 1) + "|")

    for tag, label, params, vbpb in BASELINES:
        per_task = parse_log(BASELINES_DIR / f"{label}.log")
        lines.append(row_to_md(tag, params, vbpb, per_task))

    out = "\n".join(lines) + "\n"
    print(out)
    # Bare-table artifact — the narrative-wrapped version lives in compare_table.md
    # (hand-maintained) and is not overwritten by reruns.
    (ROOT / "compare_table_raw.md").write_text(out)
    print(f"Wrote {ROOT/'compare_table_raw.md'}")


if __name__ == "__main__":
    main()
