# E21 — Structural Independence (2026-12-15)

Source: [raw results](E21.jsonl), blob 13d3c123086b90300fd292efd7ee0667df6b32e8; [successful run](https://github.com/ikashibadze-svg/transformer/actions/runs/49579646229). 208 rows: 1 data, 12 reference, 192 reconstruction, 3 final test. Seeds 90–92; character-level Alice corpus (114501/14313/14313 train/validation/test), normalized-text SHA-256 7827346590738105ce9a3b14a0ba32ec7f4e6bd3290f2b2127e0de64abcd2644.

## Results
Mean validation NLL (nats) increase relative to uncompressed reference; positive is worse. Delta-SVD budgets are 49.52%, 20.36%, 10.66%, 1.93% of model scalar count, respectively.

| Step | Reference NLL | Mean matrix effective rank | Delta SVD 50% | 20% | 10% | 2% |
|---:|---:|---:|---:|---:|---:|---:|
|20|2.7283|11.87|0.0274|0.1269|0.2780|1.3606|
|100|2.3760|18.10|0.0455|0.2205|0.5052|1.7107|
|300|2.0671|23.09|0.1213|0.5671|0.9076|2.0223|
|1000|1.7341|28.82|0.4637|1.2101|1.7240|2.3507|

At step 1000 magnitude pruning of deltas at nominal 50% (actual 50.97%) gives +0.1614 NLL versus +0.4637 for delta SVD, +1.3331 for weight SVD, +1.0667 for random. At nominal 10%, magnitude (+1.5007, actual 11.73%) is also better than delta SVD (+1.7240), but neither preserves quality. Budgets are not exactly matched.

Predeclared 10% delta-SVD independent test, mean of 3 seeds:

| Metric | Full | Reconstruction |
|---|---:|---:|
| NLL | 1.747655 | 3.438754 |
| Perplexity (mean per seed) | 5.7413 | 31.3416 |
| Accuracy | 48.76% | 12.64% |

Test NLL worsened for every seed. Mean full training loop time 10.09 s; SVD reconstruction is additional work after training, not a training acceleration. The timing excludes initialization, evaluation and data preparation.

## Interpretation and limitations
Early updates are more compressible by per-matrix SVD than later updates; mean effective rank (unweighted across matrices) increases 11.87 to 28.82. This is evidence about this representation on this corpus, not the number of independent constraints or a proof of increasing information content. In this experiment the proposed strong 2–10% post-training reconstruction does not work. Even 50% is insufficient at the final checkpoint. Delta methods require original weights or a reproducible initialization plus its seed, algorithm/version and model specification; sparse methods also require indices. Reported scalar budgets are not full serialized byte costs; no fair 50x compression or training claim follows. No evidence here establishes acquisition directly from data. Character-level single-book benchmark, small model, three seeds. Validation comparisons are descriptive, only 10% delta-SVD was tested on held-out text. Preserve the full AdamW baseline. E21 test results are now known and must not be reused for adaptive test-driven tuning.

## Next hypothesis (E22)
Test prospective transfer of conditional relations between character contexts instead of compressing trained weights. Acquire conditional distributions from training only, mask whole context pairs and test their prediction using shared additive and relational interaction features. Compare suffix backoff, additive ridge and interaction ridge. Separately compile a train-only context teacher into an untrained Transformer head, compare random initialization, E20 compiler, and direct smoothed trigram compiler, with equal residual-training budgets and predeclared validation NLL thresholds. Use a different book and a contiguous held-out test split. This is a limited statistical test of relation transfer, not proof of universal CON closure. Count acquisition, compilation, optimization and validation costs; report negative outcomes and no speedup for missed targets.
