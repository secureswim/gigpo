# Background notes

These notes explain the method, the design decisions and the evidence behind the project. The procedure for running the experiments is in [`../RUNBOOK_OMNI.md`](../RUNBOOK_OMNI.md), and the results are in [`../results/`](../results/README.md).

## Contents

| File | What it covers |
| --- | --- |
| [`method_and_code.md`](method_and_code.md) | how GiGPO computes advantages, the upstream file map and the metric names |
| [`experiment_protocol.md`](experiment_protocol.md) | what is compared, what is held fixed and the outcome measures |
| [`extension_design.md`](extension_design.md) | the two extensions, the diagnostics and the decision rule |
| [`reward_and_return_structure.md`](reward_and_return_structure.md) | the exact reward and return values in text ALFWorld, and what a group's return spread can mean |
| [`threshold_rule.md`](threshold_rule.md) | rule v2 for `MIN_GROUP_SIZE`, `MIN_RETURN_STD` and `WEIGHT_TAU`, why rule v1 was retired, and how to read the diagnostic report |
| [`dapo_and_related_work.md`](dapo_and_related_work.md) | DAPO, Dr. GRPO and how they relate to the extensions |
| [`compute.md`](compute.md) | the jobs we ran, the hardware, and the budget formula |

## Glossary

| Term | Meaning |
| --- | --- |
| **Anchor observation / anchor group** | Step samples from the 8 rollouts of the same task (`index`) that saw an identical observation. GiGPO compares their returns. One trajectory that revisits a state contributes several members. |
| **Episode (macro) advantage** | GRPO-style advantage of the whole episode relative to the other rollouts of the same task. Never changed by our extensions. |
| **Step (micro) advantage** | An anchor-group member's return centred on the group mean and, under `mean_std_norm`, divided by the group std. Added to the macro advantage with weight ω = 1. |
| **Return spread `s_g`** | Unbiased std of the discounted step returns in a group. The quantity the extensions act on. |
| **Spread group** | Group with ≥ 2 members and `s_g` > 1e-6. Only these carry a nonzero micro advantage. |
| **Bands** | Diagnostic classes of spread groups. *Mixed*: some members' trajectories later win, others do not. *Timing*: all later win, `s_g` ≥ 0.075. *Penalty-scale*: `s_g` < 0.075, removed by `gigpo_threshold`. |
| **`MIN_GROUP_SIZE`, `MIN_RETURN_STD`, `WEIGHT_TAU`** | Extension settings written to `thresholds.env` by `analysis/choose_thresholds.py` under rule v2: 2, 0.075 (fixed) and the median `s_g` of control steps 1–20 (1.175 in our run). |
| **Micro mass** | Σ\|step advantage\| over the batch. `gigpo_weighted` rescales its weights to keep it unchanged. |
| **Control** | `gigpo_seed0`, original GiGPO. Its training diagnostics set the thresholds. |
| **H1 / H2 / H3** | Team approval points in the runbook: resources, budget, anything unplanned. Recorded in `results/decisions.md`. |
| **Hardware knobs** | `N_GPUS`, `MICRO_BS`, `GPU_MEM_UTIL`, `VAL_BATCH`, `REF_OFFLOAD` in `cluster/omni/resources.env`. The only settings allowed to differ from the paper, and identical across runs. |
| **Patched tree** | `work/verl-agent-ext`, a copy of `upstream-verl-agent/` plus `extension/`. Built by `prepare.sh`, never edited by hand. |

## Where the evidence is

| Question | Source |
| --- | --- |
| What did each run do? | `run-logs/runs/<run>/launches.txt` and `train.log` |
| Where did the thresholds come from? | `results/diagnostic/diagnostic_report.md` and `thresholds.env` |
| How did the final checkpoints do on held-out tasks? | `results/heldout.md`, from `run-logs/runs/paired-validation-10605/` and `weighted-reevaluation-11018/` |
| What was the first GPU evidence? | `results/omni-short-10333/README.md` (reduced-settings smoke test, before the extension) |
| Is the upstream snapshot unmodified? | `python3 week1/check_baseline_scripts.py` and `UPSTREAM_SHA256SUMS.txt` |
| Does the code still behave? | `python3 -m pytest -q tests` (CPU only) |
