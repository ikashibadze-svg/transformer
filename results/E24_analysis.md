# E24 — Sparse higher-order closure
Source results/E24.jsonl blob 0987ce56025922e02b3f52c927e0f372d49336a0; 594 records, 21 final tests, Actions 49604468378 success. Gutenberg 35, contiguous 143401/17925/17926 characters, vocabulary 50, seeds 300–302, 75442 trainable parameters, 2 CPU threads.

| Mode | Final test NLL | Final acc | Prior bytes | Steps to val 1.9 | Wall to 1.9 s | Test at 1.9 | Steps to val 1.8 | Wall to 1.8 s | Full wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 1.830943 | .45677 | 0 | 566.67 | 3.92138 | 1.95528 | 833.33 | 5.55863 | 7.23171 |
| Zero head | 1.828637 | .45770 | 0 | 583.33 | 3.77224 | 1.94816 | 866.67 | 5.51430 | 6.98613 |
| Bigram | 1.790773 | .46553 | 10000 | 466.67 | 3.08585 | 1.94682 | 716.67 | 4.63787 | 7.06692 |
| Trigram | 1.786974 | .46339 | 510000 | 0 | .030478 | 1.93397 | 500 | 3.43449 | 7.27278 |
| Sparse4 | 1.666243 | .49708 | 1107168 | 0 | .036865 | 1.66591 | 0 | .036866 | 7.51754 |
| Sparse5 | 1.576315 | .53722 | 2503472 | 0 | .047180 | 1.57515 | 0 | .047181 | 7.65056 |
| Sparse5compact | 1.647658 | .50692 | 1248192 | 0 | .045183 | 1.64685 | 0 | .045184 | 7.64870 |

All 3 seeds reached both thresholds. At primary val 1.9 sparse5 vs random 83.12x excluding shared data and 7.50x including .549153s data prep (but slightly slower than trigram, already at step 0). At stringent val 1.8 sparse5 vs random 117.82x excluding data, 10.24x including data; vs trigram 72.79x excluding data and 6.68x including data. Candidate meets per-seed <= comparator+.02 tested quality and final quality at both thresholds. No full 1000-update speedup; all sparse variants are slower for fixed update count. Some first random timings include cold framework startup; do not generalize ratios.
Standalone sparse5 test NLL=1.575149, val=1.479491, fit=.012446s, val wall=.019266s, full wall=.575024s incl data and test. This is effectively identical to sparse5 residual after 1000 updates (slightly better in NLL); the main success is a strong non-neural predictor, not a faster gradient algorithm. Standalone sparse4=1.665908 test; compact sparse5=1.646848. Full sparse5 buffer 2.50MB vs 301768 bytes of neural weights (~8.30x extra); compact halves prior storage at worse NLL. No peak RSS or optimizer memory measurement. Sparse tables store observed context conditional probabilities, not automatically justified independent CONs. No evidence of semantic acquisition or general LLM 50x. Contiguous single-book splits are not document-disjoint; repeated passages may contribute. E25 will use whole-work/author-disjoint train/val/test and shared train-only reversible frequent-piece + byte fallback tokenization; compare strong random/zero-head, unigram, sparse bigram/trigram residual and standalone priors. Report OOV fallback share, full data/tokenization budget and quality on fresh authors. No validation/test fitting or test-driven selection.
