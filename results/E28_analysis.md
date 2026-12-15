# E28 — Bounded cross-fold support-bin calibration
Source results/E28.jsonl blob e00d927d928d78e0a8cd6261239cb46655595d33, 594 rows, 21 final tests; Actions 49621384310 success. Same train books, fresh val 1260 and test 2591; tokens 118075/16675/16263, vocab 769, seeds 700–702, 1000 updates. Shared measured data/tokenizer/warmup 9.645937s. Zero observed exact 16-token overlap, not proof of no contamination.

| Mode | Final test NLL | Accuracy | Val4.5 hits | Wall to 4.5 s | Test at hit | Full wall s | Training prior bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 4.415537 | .12131 | 1/3 | 6.59083 (1) | 4.40023 | 16.39024 | 0 |
| Zero head | 4.398845 | .12371 | 3/3 | 6.56447 | 4.39885 | 16.40553 | 0 |
| Unigram | 4.393981 | .12426 | 3/3 | 6.64719 | 4.42379 | 17.10662 | 3076 |
| Half | 4.318203 | .15418 | 3/3 | 2.08250 | 4.60083 | 19.79910 | 1954476 |
| Adaptive | 4.844522 | .15711 | 0/3 | — | — | 20.01517 | 1954476 |
| Cross adaptive | 4.185768 | .15877 | 3/3 | 2.42274 | 4.57892 | 20.93092 | 8373380 |
| Calibrated | 4.379975 | .15471 | 3/3 | 2.62194 | 4.59226 | 20.89101 | 1954496 |

Primary 4.5: random incomplete, all candidates fail paired test-at-hit noninferiority vs zero-head (half/cross/calibrated ~0.18–0.20 nats worse; unigram seed 701/702 > .02). No primary speed claim. None reaches val4.0. Diagnostic 5.0 half passes pairwise test-at-hit and final vs both baselines, 5.81x vs random and 4.80x vs zero-head before shared data; 1.16x/1.13x including shared preparation. Cross adaptive and calibrated pass at 5.0 but slower than fixed half. Full-budget runs slower. Cross-adaptive final improves 5.20% over random and 3.07% over half; confirms E27 quality advantage, not 50x training.
Calibrated coefficients [.5,.5,.75,.75,.5] from counts [4,3,85,1273,2731]; first two bins default .5 due to insufficient support. Calibration ~.749s; peak table buffers 3570552 bytes vs cross-adaptive retained 8373380, but no final quality gain over half and no reduction in full wall. Standalone half test 4.713343 vs calibrated 4.673785; final trained calibrated 4.379975 worse than half 4.318203. Frequency-only evidence bins insufficient in this test. No semantic or independent CON count claim.

Next E29: test whether relation recurrence across independent training folds (instead of high total count alone) yields a stable prior that selective gating can use without keeping separate fold priors during gradient learning. Matched per-context retained-row length and frequency-ranked controls; retain E28 half and cross-adaptive plus random/zero-head. Fresh held-out texts, report storage and acquisition/threshold/full wall, matched quality. No validation/test fitting.
