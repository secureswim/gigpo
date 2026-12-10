# Step-level credit assignment in GiGPO

Reinforcement Learning course project, IIIT-Delhi, 2026.
Siddharth Kumar, Aditi Kumar, Vansh Narula.

GiGPO (Feng et al., NeurIPS 2025) trains LLM agents with two advantages. One is an episode-level advantage, as in GRPO. The other is a step-level advantage computed inside *anchor groups*: steps from different rollouts of the same task that saw the same observation. We reproduced GiGPO on text ALFWorld with Qwen2.5-1.5B-Instruct. We then tested whether suppressing or down-weighting the step-level signal of weak anchor groups helps.

## Findings

1. **The reproduction matches the paper.** Our GiGPO run reaches 87.0% held-out success on one B200 GPU; the paper reports 86.7 ± 1.7% on 2×H100.
2. **Degenerate anchor groups are already silent.** Groups of one, or groups whose members all got the same return, get exactly zero step advantage under GiGPO's normalisation. That covers 63.7% of step samples in the first 20 steps, so filtering them would change nothing.
3. **Standard-deviation normalisation is scale-free.** Every two-member group gets a step advantage of ±1/√2, whether its returns differ by 10 (one success, one failure) or by 0.1 (one invalid-action penalty). In the first 20 steps, 40.3% of the step samples with nonzero signal came from such penalty-scale groups.
4. **Neither extension helped.** Zeroing the signal of penalty-scale groups gave 84.4% (paired p = 0.086 against the control). Weighting groups by their return spread gave 77.8% (p = 1.2 × 10⁻⁸). Neither learned faster during training.

Our interpretation: ALFWorld is deterministic, so a small return gap is not noise. It records that one action was invalid, which is a useful signal early in training. Each condition has a single training seed, so these comparisons are preliminary.

## Results

Held-out success of the step-150 checkpoints on ALFWorld `valid_seen`, over the same 640 episodes (5 evaluation seeds × 128) for every model:

| Condition | What it changes | Held-out success | Model |
| --- | --- | ---: | --- |
| `gigpo` | nothing (control) | **87.0%** | [baseline-seed0](https://huggingface.co/vanshnarula/gigpo-qwen2.5-1.5b-alfworld-baseline-seed0) |
| `gigpo_threshold` | zeroes the step advantage of groups with return std < 0.075 | 84.4% | [threshold-seed0](https://huggingface.co/vanshnarula/gigpo-qwen2.5-1.5b-alfworld-threshold-seed0) |
| `gigpo_weighted` | scales each group's step advantage by `s/(s+τ)·(n−1)/n`, keeping the total fixed (τ = 1.175) | 77.8% | [weighted-seed0](https://huggingface.co/vanshnarula/gigpo-qwen2.5-1.5b-alfworld-weighted-seed0) |

![Validation success during training](results/figures/success_curves.png)

More tables, the task-type breakdown and the anchor-group diagnostic are in [`results/README.md`](results/README.md). The proposal is [`proposal.pptx`](proposal.pptx).

## What we changed in GiGPO

GiGPO's step advantage for a step at time *t* in anchor group *g* is (G_t − mean_g G) / std_g G, where G_t is the discounted return from that step. It is added to the episode advantage, and the policy is updated with the usual clipped PPO objective plus a KL penalty. Both extensions change only the step term; everything else is identical across the three runs.

- **Threshold filter:** the step advantage is set to zero when the group's return std s_g is below 0.075. That value sits just above 0.1/√2 = 0.0707, the largest std of a group whose returns differ only by the invalid-action penalty.
- **Divergence weight:** the step advantage is multiplied by w_g = s_g / (s_g + τ) · (n_g − 1)/n_g, then rescaled so that Σ|step advantage| over the batch is unchanged. τ is the median s_g of the control's first 20 steps.

Both thresholds were fixed from the reward structure and the control's training batches before any validation result was seen ([`knowledge_base/threshold_rule.md`](knowledge_base/threshold_rule.md), [`results/decisions.md`](results/decisions.md)).

The code is in [`extension/gigpo_ext.py`](extension/gigpo_ext.py) and [`extension/verl-agent-ext.patch`](extension/verl-agent-ext.patch). With `group_filter=none`, the patched trainer computes advantages bit-identical to upstream.

## Reproducing

The full procedure, including installation and resource checks, is in [`RUNBOOK_OMNI.md`](RUNBOOK_OMNI.md). It is written for IIIT Delhi's Omni Slurm cluster, but the steps carry over to any machine with one 80 GB GPU and plenty of host RAM. In short:

```bash
bash cluster/omni/prepare.sh                     # environment, model, data, patched tree, tests
source cluster/omni/resources.env
SEED=0 bash cluster/omni/submit_chain.sh gigpo <jobs> $RESOURCE_FLAGS
python3 analysis/choose_thresholds.py --diag runs/gigpo_seed0/gigpo_diag/step_groups.jsonl
SEED=0 bash cluster/omni/submit_chain.sh gigpo_threshold <jobs> $RESOURCE_FLAGS
SEED=0 bash cluster/omni/submit_chain.sh gigpo_weighted  <jobs> $RESOURCE_FLAGS
```

The tables and figures can be regenerated from the archived logs without a GPU:

```bash
python3 analysis/heldout_eval.py
python3 analysis/summarize.py --runs <runs> --threshold 0.70
python3 analysis/plot_curves.py --runs <runs> --out results/figures --threshold 0.70
python3 -m pytest -q tests        # 35 CPU tests
```

## Repository layout

| Path | Contents |
| --- | --- |
| `extension/` | the anchor-group diagnostics, threshold filter and divergence weight, and the trainer patch |
| `upstream-verl-agent/` | the official verl-agent code at commit `f974dc5` (the paper-era snapshot), unmodified |
| `scripts/run_condition.sh` | launches one condition with matched settings; refuses overrides of protected experiment settings |
| `cluster/omni/` | Omni setup and Slurm scripts |
| `setup/` | builds the patched copy of upstream and runs preflight checks |
| `analysis/` | threshold rule and diagnostic report, run summaries, learning curves, held-out evaluation |
| `tests/` | CPU tests for the extension, launcher and analysis tools |
| `results/` | result tables, figures, the anchor-group diagnostic and team decisions |
| `run-logs/` | the training and evaluation logs from Omni |
| `knowledge_base/` | background notes on the method, reward structure, threshold rule, related work and compute |
| `week1/` | snapshot check, ALFWorld check and smoke test |
| `RUNBOOK_OMNI.md` | step-by-step procedure for running the experiments |

## Limitations

- One training seed per condition. The paper's own seed-to-seed spread (±1.7 points) is about the size of the threshold filter's gap.
- We did not run our own GRPO baseline; the GRPO figure is the paper's (72.8 ± 3.6%).
- ALFWorld only. The 128-episode evaluations draw from a limited pool of games, so games recur across seeds.
- The weighted run's in-training validation (88.3%) is well above its held-out result (77.8%); we have not explained that gap.
- The script that wrote the per-episode evaluation records (`episodes.jsonl`) is not in this repository. The evaluations ran the trainer with `trainer.val_only=True` from each step-150 checkpoint, with `env.seed` set to 128, 256, 384, 512 and 640.

## References

- L. Feng, Z. Xue, T. Liu, B. An. [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978). NeurIPS 2025. Code: [langfengQ/verl-agent](https://github.com/langfengQ/verl-agent).
- Q. Yu et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. 2025.
- M. Shridhar et al. ALFWorld: Aligning Text and Embodied Environments for Interactive Learning. ICLR 2021.

The upstream code in `upstream-verl-agent/` keeps its Apache-2.0 license and notices.
