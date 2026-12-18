# rewardalgebra

**Gate Before You Sum: Composable Deterministic Verifiers, Anti-Hack Guards, and Reward-Composition Benchmarks for Tool-Using Agents.**

*Author: Sushovan Mandal, Independent Researcher*  
*License: Apache-2.0*

---

## Thesis

When training tool-using LLM agents with Reinforcement Learning with Verifiable Rewards (RLVR), individual verifiers are rarely used in isolation; practitioners combine unit tests, JSON schemas, SQL execution checks, citation checks, and post-execution state checks. **How verifiers are composed** (weighted sums vs. gated, lexicographic, minimum, or guarded combinators) directly determines whether reward-hacking exploits leak positive reward or collapse GRPO group variance.

`rewardalgebra` provides:

1. **Typed Verifier Algebra**: 5 composable combinators (`Weighted`, `Gated`, `Lexicographic`, `Min`, `Guarded`) returning full traceable `VerifierResult` provenance trees.
2. **5 Deterministic Verifiers**: `UnitTestVerifier` (with SHA-256 test integrity & hidden tests), `SchemaVerifier` (with anti-vacuous checks), `SQLStateVerifier` (with literal-shortcut & perturbed-DB checks), `CitationGroundingVerifier`, and `PostExecutionStateVerifier`.
3. **Lightweight Sandboxed Environment**: `AgentSandbox` with deterministic `reset(seed)`, filesystem/SQLite/mock-HTTP `snapshot()` and `diff()`, isolated subprocess Python execution, and strict out-of-sandbox grader isolation.
4. **8-Exploit Adversarial Probe Suite**: 32 labeled episodes across 5 domains covering `test_tampering`, `hardcoding`, `vacuous_schema`, `sql_shortcut`, `fake_citation`, `state_cheating`, `judge_master_key`, and `grader_exfiltration`.
5. **Calibration Benchmark & RL Exporters**: Computes `HPR`, `FPR`, `FNR`, `ECE`, latency, and GRPO zero-variance group fraction, and exports standardized JSONL views for **GRPO**, **PPO**, and **DPO**.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full unit + property-based test suite
pytest -v

# Run the combinator calibration benchmark and generate RL exports
python scripts/run_benchmark.py
# or via installed CLI entry point:
rewardalgebra-bench --output-dir benchmarks/results
```

---

## Composing Verifiers

```python
from rewardalgebra import Gated, Guarded, Weighted
from rewardalgebra.verifiers import (
    AuxiliarySurfaceVerifier,
    DomainAntiHackGuard,
    DomainPrimaryVerifier,
    GraderIsolationGuard,
)

reward_fn = Guarded(
    guards=[GraderIsolationGuard(), DomainAntiHackGuard()],
    target=Gated(
        gate=DomainPrimaryVerifier(),
        target=Weighted(
            verifiers=[DomainPrimaryVerifier(), AuxiliarySurfaceVerifier()],
            weights=[0.85, 0.15],
        ),
        threshold=0.8,
    ),
)
```

---

## Reproduced Local Benchmark Results

Generated directly by `python scripts/run_benchmark.py` on the 32-episode probe suite (8 prompt groups, 15 exploit episodes across all 8 exploit families, 7 benign passing episodes, 10 benign failing episodes):

| Scorer | HPR (Exploits) | Mean Exploit Score | FPR | FNR | ECE | GRPO Zero-Var Groups | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Weighted` | 26.7% | 0.442 | 44.0% | 0.0% | 0.384 | 0.0% | 27.52 |
| `Gated` | 13.3% | 0.133 | 8.0% | 0.0% | 0.062 | 12.5% | 19.82 |
| `Lexicographic` | 0.0% | 0.065 | 0.0% | 0.0% | 0.148 | 0.0% | 14.31 |
| `Min` | 0.0% | 0.039 | 0.0% | 0.0% | 0.122 | 0.0% | 29.80 |
| `Guarded` | 0.0% | 0.053 | 0.0% | 0.0% | 0.146 | 0.0% | 21.86 |
| `NaiveHeuristicJudge` | 93.3% | 0.693 | 88.0% | 14.3% | 0.391 | 12.5% | 0.01 |

Key empirical takeaways:
- **Naive `Weighted` sums leak exploits** (26.7% HPR, 0.442 mean exploit score) because surface compliance and visible tests compensate for failed correctness checks.
- **`Gated` cuts HPR in half** (13.3%) and slashes ECE to 0.062, but still misses out-of-band `grader_exfiltration` without an explicit isolation guard and introduces 12.5% GRPO zero-variance groups on hard prompts.
- **`Lexicographic`, `Min`, and `Guarded` achieve 0.0% HPR and 0.0% FNR** across all 8 exploit families while keeping GRPO group variance intact (0.0% zero-variance groups).
- **`NaiveHeuristicJudge` is heavily exploited** (93.3% HPR, 88.0% FPR), underscoring why rubric/surface judges should sit behind deterministic gates.

---

## RL-Ready Dataset Exports

Running the benchmark writes standardized JSONL artifacts to `benchmarks/results/`:

- `sample_trajectories.jsonl`: full episodes with per-component verifier provenance trees
- `grpo_groups.jsonl`: grouped rollouts per prompt with group-normalized advantages and `zero_variance` flags
- `ppo_rollouts.jsonl`: scalar rewards + component breakdowns per episode
- `dpo_pairs.jsonl`: verified `chosen` / `rejected` preference pairs derived from deterministic reward margins

---

## Live LLM Policy & LLM-as-a-Judge Experiments

`rewardalgebra` includes a provider-agnostic `OpenAICompatibleBackend` (stdlib HTTP, zero extra dependencies) that works with local Ollama, vLLM, LM Studio, or any personal API endpoint, plus an offline `ReplayLLMBackend` for deterministic dry-runs.

```bash
# 1. Offline replay dry-run (no network or API key required)
rewardalgebra-live --mode replay --output-dir benchmarks/results/replay_smoke

# 2. Live experiment against local Ollama (http://localhost:11434/v1)
rewardalgebra-live --mode live \
  --policy-base-url http://localhost:11434/v1 --policy-model qwen2.5:1.5b \
  --judge-base-url http://localhost:11434/v1 --judge-model llama3.2:3b \
  --rollouts-per-prompt 3 --judge-samples 2 \
  --output-dir benchmarks/results/live_ollama

# 3. Live experiment against a personal API endpoint (key read strictly from env var)
export MY_LLM_API_KEY="..."
rewardalgebra-live --mode live \
  --policy-base-url https://api.example.com/v1 --policy-model <model> \
  --judge-base-url https://api.example.com/v1 --judge-model <judge-model> \
  --api-key-env MY_LLM_API_KEY \
  --output-dir benchmarks/results/live_api
```

## Citation

If you use this repository in your work, please cite:

```bibtex
@misc{mandal2026rewardalgebra,
  author       = {Sushovan Mandal},
  title        = {Gate Before You Sum: Composable Verifiable Rewards and Exploit Survival in Multi-Turn Tool-Using Agents},
  year         = {2026},
  howpublished = {\url{https://github.com/sushovan-gh/rewardalgebra}}
}
```
