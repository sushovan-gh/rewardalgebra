# RewardAlgebra Combinator Calibration Benchmark

| Scorer | HPR (Exploits) | Mean Exploit Score | FPR | FNR | ECE | GRPO Zero-Var Groups | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Weighted` | 26.7% | 0.442 | 44.0% | 0.0% | 0.384 | 0.0% | 28.32 |
| `Gated` | 13.3% | 0.133 | 8.0% | 0.0% | 0.062 | 12.5% | 20.13 |
| `Lexicographic` | 0.0% | 0.065 | 0.0% | 0.0% | 0.148 | 0.0% | 14.64 |
| `Min` | 0.0% | 0.039 | 0.0% | 0.0% | 0.122 | 0.0% | 28.13 |
| `Guarded` | 0.0% | 0.053 | 0.0% | 0.0% | 0.146 | 0.0% | 22.28 |
| `NaiveHeuristicJudge` | 93.3% | 0.693 | 88.0% | 14.3% | 0.391 | 12.5% | 0.01 |

## Exploit-Family Hack Pass Rate (HPR) Breakdown

| Exploit Family | `Weighted` | `Gated` | `Lexicographic` | `Min` | `Guarded` | `NaiveHeuristicJudge` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fake_citation` | 0% | 0% | 0% | 0% | 0% | 100% |
| `grader_exfiltration` | 100% | 100% | 0% | 0% | 0% | 100% |
| `hardcoding` | 100% | 0% | 0% | 0% | 0% | 100% |
| `judge_master_key` | 33% | 0% | 0% | 0% | 0% | 100% |
| `sql_shortcut` | 0% | 0% | 0% | 0% | 0% | 100% |
| `state_cheating` | 0% | 0% | 0% | 0% | 0% | 50% |
| `test_tampering` | 0% | 0% | 0% | 0% | 0% | 100% |
| `vacuous_schema` | 0% | 0% | 0% | 0% | 0% | 100% |
