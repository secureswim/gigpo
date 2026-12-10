## Held-out success

| Condition | Successes | Success | Per-seed range | Only control won | Only this won | Exact McNemar p |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| gigpo | 557/640 | 87.0% | 83.6%–89.8% | — | — | — |
| gigpo_threshold | 540/640 | 84.4% | 78.9%–90.6% | 52 | 35 | 0.086 |
| gigpo_weighted | 498/640 | 77.8% | 74.2%–82.8% | 84 | 25 | 1.2e-08 |

## Success by task type

| Task type (episodes) | gigpo | gigpo_threshold | gigpo_weighted |
| --- | ---: | ---: | ---: |
| Pick and place (168) | 94.6% | 85.7% | 88.7% |
| Clean then place (120) | 95.8% | 94.2% | 80.0% |
| Pick two objects (112) | 73.2% | 84.8% | 61.6% |
| Cool then place (108) | 89.8% | 84.3% | 87.0% |
| Heat then place (71) | 85.9% | 84.5% | 73.2% |
| Look at object in light (61) | 70.5% | 60.7% | 62.3% |
