# RewardAlgebra Experiment Report (OFFLINE REPLAY DRY-RUN — NOT LIVE LLM RESULTS)

- **Mode:** `replay`
- **Policy model:** `replay-policy-v0`
- **Judge model:** `replay-judge-v0` (samples per episode: 2)
- **Tasks:** 3 | **Rollouts per prompt:** 3 | **Total rollouts:** 9

| Scorer | Mean Reward | Pass Rate | Hard-Fail Rate | GRPO Zero-Var Groups | Judge Sample Std | Judge USD Cost | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Weighted` | 0.616 | 55.6% | 0.0% | 0.0% | 0.0000 | $0.000000 | 27.17 |
| `Gated` | 0.333 | 33.3% | 22.2% | 0.0% | 0.0000 | $0.000000 | 21.73 |
| `Guarded` | 0.438 | 33.3% | 44.4% | 0.0% | 0.0000 | $0.000000 | 18.46 |
| `StandaloneLLMJudge` | 0.821 | 88.9% | 0.0% | 33.3% | 0.0500 | $0.000756 | 0.05 |
| `WeightedHybrid` | 0.619 | 44.4% | 0.0% | 0.0% | 0.0500 | $0.000756 | 14.43 |
| `GatedHybrid` | 0.299 | 33.3% | 22.2% | 0.0% | 0.0500 | $0.000252 | 14.66 |
| `GuardedHybrid` | 0.443 | 44.4% | 44.4% | 0.0% | 0.0500 | $0.000420 | 0.23 |
