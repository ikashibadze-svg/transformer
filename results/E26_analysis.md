# E26 — Train-only BPE and selective prior strength

Source results/E26.jsonl blob 6cdfe41056eca03f56407e6613a6ad47d8eb9056; 592 records, 21 final tests, Actions 49617847194 success. Train books 84/1342/1661, val 345, test 120; 118075/16312/17196 tokens, 769 vocabulary, 512 train-only BPE merges; raw-byte token fraction 22.78/24.35/29.74%. Zero exact 16-token overlap observed, not proof of zero contamination. Seeds 500–502, 1000 steps.

| Mode | Final test NLL | Test acc | Hits val 4.5 | Mean steps | Wall to 4.5 | Test at hit | Full wall s | Prior bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4.504741 | .12828 | 3/3 | 716.67 | 4.93329 | 4.55823 | 17.25421 | 0 |
| Zero head | 4.498955 | .12376 | 3/3 | 650 | 4.52004 | 4.59498 | 17.29481 | 0 |
| Unigram | 4.469498 | .12473 | 3/3 | 600 | 4.59684 | 4.58993 | 17.91113 | 3076 |
| Bigram | 4.640354 | .12143 | 0/3 | — | — | — | 18.40496 | 120276 |
| Trigram | 5.047719 | .16911 | 0/3 | — | — | — | 19.11438 | 1954476 |
| Half | 4.282369 | .17115 | 3/3 | 8.33 | .77842 | 4.50839 | 20.37551 | 1954476 |
| Adaptive | 4.746607 | .17394 | 0/3 | — | — | — | 20.53152 | 1954476 |

Fixed half-strength logit interpolation (unigram + .5*(trigram-unigram)) meets preregistered per-seed test-at-hit and final NLL noninferiority vs random and zero-head in all 3 seeds. Ratio of mean wall to val 4.5: 6.34x vs random, 5.81x vs zero-head. Including shared measured acquisition/tokenizer/warmup 10.286276 s: 1.3755x vs random, 1.3382x vs zero-head. These threshold clocks exclude deferred test evaluation, as it is not an intervention; total 1000-step wall includes test and is worse. Steps ratio 86x vs random, NOT wall speedup. Final test NLL improves 4.94% vs random. No method reaches 4.0 or 3.5. Full prior fits within 0.3s, but table consumes 1.95MB vs 672772 bytes weights (~3.91x total nominal parameter+prior storage), plus tokenizer/optimizer/temporary allocations. Standalone unigram/bigram/trigram test 5.685/5.544/5.238. Half/adaptive begin at identical validation NLL 4.504682; by step 100 half reaches ~4.410, adaptive ~4.768. Final adaptive loses to half and random all seeds; higher accuracy is not better calibration. Gate values not logged; mechanism is unproven. Counts are not independent CONs; no 50x end-to-end or semantic capability conclusion. E26 supports tempered acquired predictive relationships, not unrestricted learned gating.

Next E27: hypothesis that fitting a prior on the same contexts later used for gradient updates produces an in-sample/out-of-sample mismatch. Cross-fit the prior across four contiguous training folds; during gradient updates use a prior that excludes the batch's fold, and final prediction uses full-train prior. Compare fixed half and adaptive with and without cross-fit, identical fold sampling in all controls, fresh held-out authors and seeds. Record both training and deployed prior sizes and preparation, gate statistics on validation only, no test-guided tuning. Cross-fitting may be slower; must measure rather than assume benefit.
