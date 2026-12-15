# E29 — Recurring relations vs matched frequency ranking
Source results/E29.jsonl blob 0f419622f8d5b9feb731f2ef6abb5ed68c2922dc; 595 rows, 21 final tests, Actions 49624118611 success. Train books unchanged; validation 768, test 2814; 118075/16895/16227 tokens, vocab 769, seeds 800–802, 1000 updates. Shared data/tokenizer/warmup 15.43422s. Zero exact 16-token overlap observed, not proof of zero contamination.

| Mode | Final test NLL | Acc | 4.5 hits | Mean steps | Wall to 4.5 s | Test at hit | Full wall s | Training prior bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4.477374 | .12050 | 2/3 | 1000 | 10.84721 | 4.45863 | 26.55652 | 0 |
| Zero head | 4.459242 | .12103 | 2/3 | 975 | 10.57803 | 4.44608 | 26.68346 | 0 |
| Half | 4.268198 | .16899 | 3/3 | 50 | 2.50134 | 4.46035 | 33.14474 | 1954476 |
| Adaptive | 4.696289 | .18222 | 0/3 | — | — | — | 33.50406 | 1954476 |
| Cross adaptive | 4.184353 | .17417 | 3/3 | 23.33 | 3.13429 | 4.46225 | 34.70436 | 8373380 |
| Stable adaptive | 4.336119 | .17760 | 3/3 | 250 | 5.80678 | 4.45575 | 33.49145 | 1201476 |
| Freq adaptive | 4.347164 | .17889 | 3/3 | 383.33 | 7.76478 | 4.42945 | 33.49450 | 1201476 |

Stable selection retains identical per-context cardinality and storage to frequency control: 6154 bigram pairs, 10824 trigram pairs, differing in 481/978 selections. 38.53% less deployment table storage vs full. Stable final improves vs frequency all seeds (~0.25% average), mean steps reduced 34.78%, ratio wall 1.337x, but paired test-at-hit noninferiority fails seed 801 (+.05097 nats). Thus no equal-quality primary speed claim for recurrence. Standalone tempered stable/frequency test 4.626806/4.633778, full half 4.515308. No all-paired 4.5 speed comparison vs random/zero-head; no mode reaches 4.0. At diagnostic 5.0 fixed half, stable, frequency, cross adaptive pass hit/final vs both random and zero-head; fixed half fastest: 5.31x vs random, 4.85x vs zero-head pre-shared data, 1.149x/1.133x with shared data. Fixed-budget wall slower than random. Cross-adaptive final better than all alternatives, 6.54% lower NLL vs random, 1.96% vs half. Ordinary adaptive gate ~.886 vs cross ~.431; recurrence gating ~.673, frequency ~.687. Stable relation recurrence is not independent CON count; folds not separate authors. No 50x claim.

Next E30: test whether useful acquired prior substitutes for neural capacity, yielding less expensive gradient updates, rather than refining statistical selection indefinitely. Compare full 64d/2-layer random, zero-head, half and cross-adaptive with 32d/1-layer versions on same train stream and fresh held-out texts/seeds. Measure parameter+prior bytes, acquisition, update time, validation threshold time and final test. Require paired test/final noninferiority; compare equal small architecture baseline and stronger full baseline. No test tuning; keep prior best methods.
