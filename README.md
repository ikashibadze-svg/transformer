# CON-MiniGPT — E01

Research baseline: randomly initialized causal Transformer, 2 layers, 4 heads, width 64. Learn a hidden permuted cyclic group of order 16 from token sequences. All conditions share the same held-out 64 operand pairs and initialization per seed. Random-label control has fixed random training targets but structured test targets. Chance accuracy over valid answers is 1/16. Equal training steps and token exposures, not necessarily identical wall time.

## Codespaces

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -u experiment.py --steps 20 --seeds 1 --interval 10 --output smoke.jsonl
python -u experiment.py --steps 2000 --seeds 3 --threads 2 --output results.jsonl
```

The JSONL logs contain training and held-out accuracy, loss, token exposure, parameter count and elapsed time. This is a preliminary synthetic experiment, not a proof of intelligence emergence. Diversity and independent constraint count are not yet separately controlled. No model checkpoint saving in this version. Do not tune on held-out test results; use a separate validation split for future tuning.
