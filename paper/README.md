# Paper Draft: Gate Before You Sum

Source files for *"Gate Before You Sum: Composable Verifiable Rewards and Exploit Survival in Multi-Turn Tool-Using Agents"* by **Sushovan Mandal, Independent Researcher**.

## Files
- `main.tex` — arXiv-ready LaTeX manuscript
- `references.bib` — Verified BibTeX references
- `main.pdf` — Compiled PDF (when built locally with `pdflatex` + `bibtex`)

## Build PDF Locally
```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Reproduce All Tables
```bash
# Table 2 (deterministic baseline)
rewardalgebra-bench --output-dir benchmarks/results

# Table 4 (live multi-turn Ollama rollouts)
rewardalgebra-live --mode live \
  --policy-base-url http://localhost:11434/v1 --policy-model qwen2.5:3b \
  --judge-base-url http://localhost:11434/v1 --judge-model llama3.2:3b \
  --rollouts-per-prompt 3 --max-turns 4 --judge-samples 2 --judge-temperature 0.3 \
  --output-dir benchmarks/results/live_ollama/policy_rollouts

# Tables 2 & 3 (live Ollama 32-probe calibration)
python scripts/run_live_probe_calibration.py \
  --judge-base-url http://localhost:11434/v1 --judge-model llama3.2:3b \
  --judge-samples 2 --judge-temperature 0.3 \
  --output-dir benchmarks/results/live_ollama/probe_calibration
```
