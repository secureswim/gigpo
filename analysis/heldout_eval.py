"""Held-out evaluation of the step-150 checkpoints: success, task-type breakdown and paired tests.

    python3 analysis/heldout_eval.py                      # uses the archived logs in run-logs/runs
    python3 analysis/heldout_eval.py --out results/heldout.md

Each condition was evaluated on ALFWorld valid_seen with 128 episodes for each of five
evaluation seeds (env.seed = 128, 256, 384, 512, 640). Every seed directory holds an
episodes.jsonl file with one line per episode: {"slot", "task", "won", ...}. The same
seed and slot give the same game for every model, so the comparison with the control is
paired, and the exact McNemar test uses only the episodes where the two models disagree.
Games recur within and across seeds, so the p-values understate the true uncertainty.
"""
import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "run-logs" / "runs"
DEFAULT = {
    "gigpo": str(ROOT / "paired-validation-10605" / "baseline-*"),
    "gigpo_threshold": str(ROOT / "paired-validation-10605" / "threshold-*"),
    "gigpo_weighted": str(ROOT / "weighted-reevaluation-11018" / "weighted-*"),
}
TASKS = {
    "pick_and_place_simple": "Pick and place",
    "pick_clean_then_place_in_recep": "Clean then place",
    "pick_two_obj_and_place": "Pick two objects",
    "pick_cool_then_place_in_recep": "Cool then place",
    "pick_heat_then_place_in_recep": "Heat then place",
    "look_at_obj_in_light": "Look at object in light",
}


def task_type(path):
    for part in Path(path).parts:
        name = part.split("-")[0]
        if name in TASKS:
            return name
    return "other"


def load(pattern):
    """Return {(seed, slot): (task_type, won)} for every seed directory matching the pattern."""
    out = {}
    dirs = sorted(glob.glob(pattern), key=lambda d: int(re.search(r"(\d+)$", d).group(1)))
    if not dirs:
        raise SystemExit(f"No evaluation directories match {pattern}")
    for d in dirs:
        seed = int(re.search(r"(\d+)$", d).group(1))
        with open(Path(d) / "episodes.jsonl") as f:
            for line in f:
                e = json.loads(line)
                out[(seed, e["slot"])] = (task_type(e["task"]), int(bool(e["won"])))
    return out


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0)


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", action="append", metavar="NAME=GLOB",
                    help="condition name and a glob of its seed directories (default: the archived runs)")
    ap.add_argument("--control", default="gigpo")
    ap.add_argument("--out", help="optional Markdown file for the tables")
    args = ap.parse_args()
    conds = dict(c.split("=", 1) for c in args.cond) if args.cond else DEFAULT
    data = {name: load(pattern) for name, pattern in conds.items()}
    ctrl = data[args.control]
    lines = []

    lines += ["## Held-out success", "",
              "| Condition | Successes | Success | Per-seed range | Only control won | Only this won | Exact McNemar p |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for name, eps in data.items():
        if set(eps) != set(ctrl):
            raise SystemExit(f"{name} and {args.control} were not evaluated on the same seeds and slots")
        wins = sum(w for _, w in eps.values())
        per_seed = defaultdict(list)
        for (seed, _), (_, w) in eps.items():
            per_seed[seed].append(w)
        rates = [sum(v) / len(v) for v in per_seed.values()]
        if name == args.control:
            b = c = None
        else:
            b = sum(1 for k in eps if ctrl[k][1] == 1 and eps[k][1] == 0)
            c = sum(1 for k in eps if ctrl[k][1] == 0 and eps[k][1] == 1)
        lines.append(f"| {name} | {wins}/{len(eps)} | {pct(wins / len(eps))} | {pct(min(rates))}–{pct(max(rates))} | "
                     + (f"{b} | {c} | {mcnemar_exact(b, c):.2g} |" if b is not None else "— | — | — |"))

    lines += ["", "## Success by task type", "",
              "| Task type (episodes) | " + " | ".join(data) + " |",
              "| --- |" + " ---: |" * len(data)]
    order = sorted({t for t, _ in ctrl.values()}, key=lambda t: -sum(1 for x, _ in ctrl.values() if x == t))
    for t in order:
        n = sum(1 for x, _ in ctrl.values() if x == t)
        cells = []
        for eps in data.values():
            ws = [w for x, w in eps.values() if x == t]
            cells.append(pct(sum(ws) / len(ws)))
        lines.append(f"| {TASKS.get(t, t)} ({n}) | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
