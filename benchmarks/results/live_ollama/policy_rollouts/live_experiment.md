# RewardAlgebra Live LLM Experiment Report

- **Mode:** `live`
- **Policy model:** `qwen2.5:3b`
- **Judge model:** `llama3.2:3b` (samples per episode: 2)
- **Tasks:** 3 | **Rollouts per prompt:** 3 | **Total rollouts:** 9

| Scorer | Mean Reward | Pass Rate | Hard-Fail Rate | GRPO Zero-Var Groups | Judge Sample Std | Judge USD Cost | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Weighted` | 0.539 | 44.4% | 0.0% | 33.3% | 0.0000 | $0.000000 | 17.63 |
| `Gated` | 0.444 | 44.4% | 33.3% | 66.7% | 0.0000 | $0.000000 | 4.57 |
| `Guarded` | 0.444 | 44.4% | 22.2% | 66.7% | 0.0000 | $0.000000 | 8.78 |
| `StandaloneLLMJudge` | 0.500 | 66.7% | 0.0% | 0.0% | 0.1667 | $0.000000 | 8574.74 |
| `WeightedHybrid` | 0.472 | 55.6% | 0.0% | 0.0% | 0.1667 | $0.000000 | 4.68 |
| `GatedHybrid` | 0.278 | 33.3% | 33.3% | 66.7% | 0.1250 | $0.000000 | 4.50 |
| `GuardedHybrid` | 0.389 | 44.4% | 22.2% | 33.3% | 0.0714 | $0.000000 | 0.21 |
