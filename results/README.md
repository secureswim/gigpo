# Results

All numbers come from the logs archived in [`run-logs/`](../run-logs/README.md). Every training run is Qwen2.5-1.5B-Instruct on text ALFWorld, seed 0, 150 steps, on one NVIDIA B200.

| File | Contents | Produced by |
| --- | --- | --- |
| `heldout.md` | held-out success of the step-150 checkpoints, paired tests, task-type breakdown | `python3 analysis/heldout_eval.py --out results/heldout.md` |
| `summary.csv` | in-training validation and stability metrics per run | `python3 analysis/summarize.py --runs <runs> --threshold 0.70 --out results/summary.csv` |
| `figures/` | learning curves, training diagnostics, anchor-group diagnostics | `python3 analysis/plot_curves.py --runs <runs> --out results/figures --threshold 0.70` |
| `diagnostic/` | anchor-group report from the control's first 20 steps, and the thresholds used | `python3 analysis/choose_thresholds.py --diag <control>/gigpo_diag/step_groups.jsonl` |
| `omni-short-10333/` | the first smoke test on Omni | — |
| `decisions.md` | team decisions made before the runs | — |

`<runs>` is a folder holding `gigpo_seed0`, `gigpo_threshold_seed0` and `gigpo_weighted_seed0`. In the archive these are `run-logs/runs/full-10605/gigpo_seed0` and `run-logs/runs/extensions-10605/gigpo_{threshold,weighted}_seed0`.

## Held-out success

The step-150 checkpoint of each run was evaluated on ALFWorld `valid_seen`, 128 episodes for each of five evaluation seeds. All three models saw the same games in the same slots, so the comparison is paired.

| Condition | Success (640 episodes) | Per-seed range | vs. control (exact McNemar) |
| --- | ---: | --- | --- |
| GiGPO (control) | **87.0%** (557) | 83.6–89.8% | — |
| GiGPO + threshold filter | 84.4% (540) | 78.9–90.6% | 52 lost, 35 gained; p = 0.086 |
| GiGPO + divergence weight | 77.8% (498) | 74.2–82.8% | 84 lost, 25 gained; p = 1.2 × 10⁻⁸ |

The paper reports 86.7 ± 1.7% for GiGPO at this model size (Feng et al., 2025, Table 1). Games recur within and across evaluation seeds, and each condition has a single training seed, so the p-values understate the true uncertainty.

## Learning curves

![Validation success during training](figures/success_curves.png)

| Run | Final validation | Mean of last 3 | First check ≥ 70% (env. steps) |
| --- | ---: | ---: | ---: |
| `gigpo_seed0` | 93.0% | 90.6% | step 115 (581k) |
| `gigpo_threshold_seed0` | 89.8% | 89.1% | step 115 (605k) |
| `gigpo_weighted_seed0` | 88.3% | 87.8% | step 110 (563k) |

In-training validation uses 128 episodes every 5 steps and is noisy. With one seed per condition, a difference of one check (5 steps) is within noise.

## Anchor-group diagnostic

From the control's first 20 training steps (13,759 anchor groups, 120,576 step samples):

- 63.7% of step samples already receive zero micro advantage, because their group has one member or equal returns.
- Of the samples that do receive one, 40.3% come from penalty-scale groups (return std below 0.075), which differ only by the −0.1 invalid-action penalty. This share falls from 58.1% of spread groups in steps 1–5 to 6.5% in steps 16–20.
- `WEIGHT_TAU` = 1.175, the median return std of spread groups.

Full report: [`diagnostic/diagnostic_report.md`](diagnostic/diagnostic_report.md).
