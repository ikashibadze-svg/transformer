# E27 — Cross-fit acquired prior
Source results/E27.jsonl blob b05eb8fb0feaa97d5cc7f85365e00e6cad454c5d, 592 records, 21 final tests, Actions 49619546183 success. BPE train 84/1342/1661, val 98, test 174, tokens 118075/16795/16309, vocab 769, seeds 600–602, 1000 updates, 2 CPU threads. Exact 16-token overlap zero observed, not proof of zero contamination.

| Mode | Final test NLL | Test acc | Mean steps to val 4.5 | Wall to 4.5 s | Test at hit | Full 1000-step wall s | Prior bytes (training) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 4.307949 | .13583 | 533.33 | 5.71264 | 4.47188 | 25.74110 | 0 |
| Zero head | 4.289729 | .13847 | 466.67 | 5.00418 | 4.48139 | 25.61138 | 0 |
| Unigram | 4.274047 | .13941 | 433.33 | 5.17874 | 4.47320 | 26.62829 | 3076 |
| Half | 4.051059 | .19350 | 0 | .56023 | 4.36757 | 31.37445 | 1954476 |
| Adaptive | 4.440359 | .20774 | 0 | .53562 | 4.36757 | 31.95596 | 1954476 |
| Cross half | 4.079073 | .19022 | 0 | 1.74408 | 4.36757 | 32.57074 | 8373380 |
| Cross adaptive | 3.956642 | .19814 | 0 | 1.73862 | 4.36757 | 33.38139 | 8373380 |

All reach val 4.5, none val 4.0. Half passes paired hit/final test noninferiority vs random and zero-head all seeds, 10.20x vs random (8.93x vs zero-head) before shared data+warmup 15.2422s, 1.326x (1.281x) incl shared cost. Cross adaptive also passes with 3.29x (2.88x) before shared data, 1.234x (1.192x) including shared data. Cross-adaptive final improves 8.15% over random, 10.89% vs same adaptive without cross-fit, and 2.33% vs half. Adaptive without cross-fit fails final quality. All fixed-budget approaches are slower than random. Mean final validation gate regular 0.89004, cross 0.38944, each seed confirms lower gate and improved final NLL. Cross-half loses slightly vs half; cross-fitting specifically helps learned gating. Causal evidence for train-prior mismatch in this setup; other mechanisms remain possible. Gate trained with fixed full-train tokenizer, so folds only exclude from prior counts, not tokenizer. Deployment prior 1954476 bytes, training crossfit tables 8373380 bytes, excluding temporary/optimizer memory. Same step-0 half logit prediction means fast threshold is mostly static predictor, not neural learning. Standalone raw unigram/bigram/trigram test 5.722/5.349/4.878 (untempered); no standalone tempered timing recorded. No 50x end-to-end or semantic capability evidence.

E28 tests cheap train-only cross-fold support-bin calibration of fixed prior strength rather than gradient gate, preserving half and cross-adaptive baselines. Each held fold supplies only calibration targets to a prior fitted on other folds; score predetermined strengths using bounded 1024 tokens per fold; deploy full-train prior plus five constants. Measure calibration cost/peak prior buffers, final held-author test and paired threshold times. Fresh held-out texts/seeds. Include standalone tempered prior. No test/val tuning.
