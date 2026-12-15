# E25 — Document-disjoint lexical transfer
Source: results/E25.jsonl blob 5ef7b937b2a464d9efe1117be5ff4a73ef5ece1d; 304 rows, 15 final tests, 3 standalone controls. Actions run 49609074003 succeeded. Train books 84/1342/1661, validation 74, test 2701; 170777/26676/28724 tokens, 769 vocabulary, 168193 trainable parameters, 600 updates, seeds 400–402. Train-only tokenizer; byte fallback fractions 71.28%, 76.72%, 80.71%; exact 16-token overlap val/test 0.01125%/0.03135%, not proof of zero contamination.

| Mode | Final test NLL | Accuracy | Wall to val 4.5 s | Steps | Wall to val 4.0 s | Full 600-step wall incl data/test s | Prior bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 3.194234 | 22.48% | .934714 | 20 | 1.245688 | 7.066298 | 0 |
| Zero head | 3.185804 | 22.33% | .420411 | 10 | .873721 | 6.671078 | 0 |
| Unigram | 3.162174 | 22.99% | .099519 | 0 | .693771 | 7.433807 | 3076 |
| Bigram | 3.181469 | 22.38% | .160780 | 0 | 1.332161 | 8.233552 | 120676 |
| Trigram | 3.717513 | 25.52% | .305083 | 0 | 2.278348 | 8.396181 | 1015276 |

All reach thresholds. At primary 4.5, unigram and bigram meet paired test-at-hit and final NLL <= both random and zero-head + .02 in all seeds. Ratios vs random 9.39x and 5.81x, vs zero-head 4.22x and 2.61x; including shared data/tokenization 1.71469s, unigram vs random 1.46x, vs zero-head 1.18x; bigram vs random 1.41x, vs zero-head 1.14x. First random run includes framework startup; seeds 401–402 alone random/unigram ratio ~5.69x before shared cost. Stronger 4.0: unigram fails per-seed test-at-hit noninferiority (seed 401 +.0695 vs random); bigram passes quality but is slower than both baselines. Trigram fails final noninferiority in every seed (+.52 nats on average, 16.38% worse vs random) despite higher top-1 accuracy; probabilities are poorly calibrated relative to baseline. Fixed trigram alone test NLL 3.979837, accuracy 26.13%; residual improves NLL but does not catch baseline. No speedup at final 600 steps. No 50x result. Model weights 672772 bytes FP32; trigram adds 1015276 bytes, ~2.51x total nominal storage excluding tokenizer/optimizer.

The initial predictive benefit transfers to unseen authors, but E24's dramatic character-level gains do not persist to this more demanding benchmark. Most tokens remain bytes, so this is not yet conventional subword modeling. Top-16 truncation and fixed logit prior may contribute to overconfidence, not established causally. N-gram counts are not independent CON counts.

Next E26: train-only byte-pair tokenizer with fresh held-out books, fixed unigram and trigram controls, fixed half-strength context prior and learned context gate (same initialization as half-strength). Test whether the neural network can selectively suppress non-transferable local relations, preserving transferable ones. All methods use identical tokenizer and training stream. Compare paired held-out NLL, wall including shared data, prior fitting, storage, fixed-budget results; no test tuning. Preserve E25 baseline and do not compare raw NLL between different tokenizations.
