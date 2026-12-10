# Compute

All runs were done on IIIT Delhi's Omni Slurm cluster by following [`RUNBOOK_OMNI.md`](../RUNBOOK_OMNI.md). The raw logs are in [`run-logs/`](../run-logs/README.md).

## What we ran

| Job | Hardware | What it did |
| --- | --- | --- |
| Smoke test, allocation 10333 | one H200 MIG slice (`3g.71gb`), 64 GiB host RAM | one GiGPO step with reduced batch settings, to check the software stack ([record](../results/omni-short-10333/README.md)) |
| Full training, allocation 10605 | one NVIDIA B200 (node B2002) | `gigpo`, `gigpo_threshold` and `gigpo_weighted`, seed 0, 150 steps each |
| Held-out evaluation, allocation 10605 | one NVIDIA B200 | step-150 checkpoints of `gigpo` and `gigpo_threshold`, 5 × 128 episodes each |
| Held-out evaluation, allocation 11018 | B200 environment, same settings | step-150 checkpoint of `gigpo_weighted`, the same 5 × 128 episodes |

Each training run logged about 17–19 hours of step time on the B200. The paper trained the same configuration on 2×H100. Each 128-episode evaluation took about 7–10 minutes.

## How the runs were launched

Every condition goes through the same launcher, `scripts/run_condition.sh`, which runs the pinned upstream ALFWorld script from the patched tree with identical shared settings. The runbook submits each run as a chain of resuming Slurm jobs:

```bash
source cluster/omni/resources.env
SEED=0 bash cluster/omni/submit_chain.sh gigpo <jobs> $RESOURCE_FLAGS
```

Our three runs used this launcher inside one persistent allocation (10605) on a B200 node. Each run folder's `launches.txt` records the exact command, the code checksums and the hardware knobs: one GPU, micro-batch 16, vLLM memory share 0.5, validation batch 128 and reference-model offload. The two extensions started only after `analysis/choose_thresholds.py` had written the thresholds from the control's first 20 steps.

## Budget formula

`week1/check_smoke.py` prints `ESTIMATED_HOURS_PER_RUN` from a smoke run's measured step time, counting validation every 5 steps and excluding queue time.

```
credits per run = ESTIMATED_HOURS_PER_RUN × N_GPUS × credit price per GPU-hour
plan cost       = credits per run × number of runs
```

## Hardware notes

- **Per job:** one full GPU with at least 80 GB (not a MIG slice), and as much host RAM as the partition allows. Each run keeps 256 ALFWorld processes alive (128 training and 128 validation environments).
- **Knobs** (`N_GPUS`, `MICRO_BS`, `GPU_MEM_UTIL`, `VAL_BATCH`, `REF_OFFLOAD`) live in `cluster/omni/resources.env` and were identical for every run.
- **Disk:** each checkpoint with optimizer state is roughly 20 GB, and 2 are kept per run. Keep at least 100 GB free.
