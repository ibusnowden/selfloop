#!/usr/bin/env python3
"""aggregate_core_eval.py — parse the per-checkpoint stdout logs from run_eval_core_all.sh and
emit two artifacts:

  1. core_table.tsv     — machine-readable, columns:
                          tag  commit  run_id  hellaswag  arc_easy  arc_challenge  sciq  obqa  core_score
  2. core_table.md      — markdown table aligned with results.tsv (val_bpb), for the draft.

The expected stdout format is the print block at the end of eval_core.evaluate():

  ── hellaswag  (n_per_task=200) ──
    n= 200  acc=0.AAAA  acc_norm=0.BBBB  (NN.Ns)
  ...
  ==================================================
    CORE   (5 tasks, ~200 ex each)
      hellaswag           acc_norm=0.BBBB
      arc_easy            acc_norm=0.BBBB
      ...
    core_score: 0.ZZZZZZ
    elapsed:    NN.Ns
  ==================================================

Usage: python aggregate_core_eval.py  (no args — paths are hard-coded against the layout)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

LOG_DIR = Path("/project/inniang/selfloop/logs/core_eval")
RESULTS_TSV = Path("/project/inniang/selfloop/results.tsv")
OUT_TSV = Path("/project/inniang/selfloop/core_table.tsv")
OUT_MD = Path("/project/inniang/selfloop/core_table.md")

# chronological order matches run_eval_core_all.sh's EXPS list
EXPS = [
    ("3598e39c", "997fd75", "baseline"),
    ("16fa6c83", "0e509bd", "exp2-batch16"),
    ("3c7559e7", "040e993", "exp2b-batch32"),
    ("69cc8ece", "1eb6c01", "exp3-compile"),
    ("5a31c82f", "fecf177", "exp4-cosine"),
    ("9f42352c", "5c34230", "exp5-lrmax1.2e-3"),
    ("e0429956", "f58f450", "exp6-crash-lrmax2.4e-3"),
    ("9d8a68bd", "23ddbb0", "exp7-wsd"),
    ("b84856a8", "2ffe017", "exp8-lrmax1.6e-3"),
    ("19fed9e2", "4abed8e", "exp9-crash-stable4000"),
    ("d09d8511", "bc04d16", "exp10-lrmin1.6e-5"),
]

TASK_ORDER = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa"]
TASK_DISPLAY = {
    "hellaswag": "HellaSwag",
    "arc_easy": "ARC-E",
    "arc_challenge": "ARC-C",
    "piqa": "PIQA",
    "sciq": "SciQ",
    "openbookqa": "OBQA",
}

PER_TASK_RE = re.compile(r"──\s+(\S+)\s+\(n_per_task=\d+\).+?n=\s*(\d+)\s+acc=(\d\.\d+)\s+acc_norm=(\d\.\d+)", re.DOTALL)
CORE_RE = re.compile(r"core_score:\s*(\d\.\d+)")


def parse_log(p: Path) -> dict | None:
    if not p.exists():
        return None
    txt = p.read_text(errors="replace")
    per_task = {}
    for m in PER_TASK_RE.finditer(txt):
        task = m.group(1).lower()
        per_task[task] = {"n": int(m.group(2)), "acc": float(m.group(3)), "acc_norm": float(m.group(4))}
    m_core = CORE_RE.search(txt)
    core_score = float(m_core.group(1)) if m_core else None
    return {"per_task": per_task, "core_score": core_score}


def load_val_bpb() -> dict[str, str]:
    """commit -> val_bpb (as string from results.tsv)."""
    out = {}
    if not RESULTS_TSV.exists():
        return out
    with RESULTS_TSV.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            out[row["commit"]] = row["val_bpb"]
    return out


def main() -> None:
    val_bpb = load_val_bpb()

    # write TSV
    with OUT_TSV.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["tag", "commit", "run_id", "val_bpb"] + [TASK_DISPLAY[t] for t in TASK_ORDER] + ["core_score"])
        rows = []
        for run_id, commit, tag in EXPS:
            log = parse_log(LOG_DIR / f"{run_id}.log")
            row = [tag, commit, run_id, val_bpb.get(commit, "?")]
            if log is None:
                rows.append(row + ["NA"] * 5 + ["NA"])
                w.writerow(row + ["NA"] * 5 + ["NA"])
                continue
            task_vals = []
            for t in TASK_ORDER:
                v = log["per_task"].get(t)
                task_vals.append(f"{v['acc_norm']:.4f}" if v else "NA")
            core = f"{log['core_score']:.4f}" if log["core_score"] is not None else "NA"
            full_row = row + task_vals + [core]
            rows.append(full_row)
            w.writerow(full_row)

    # write markdown
    headers = ["Tag", "Commit", "val_bpb"] + [TASK_DISPLAY[t] for t in TASK_ORDER] + ["CORE"]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        # Drop run_id from md (commit is the public identifier).
        tag, commit, _run_id, vbpb, *rest = row
        lines.append("| " + " | ".join([tag, f"`{commit}`", vbpb] + list(rest)) + " |")
    OUT_MD.write_text("\n".join(lines) + "\n")

    # print to stdout
    print("\n".join(lines))
    print(f"\nWrote {OUT_TSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
