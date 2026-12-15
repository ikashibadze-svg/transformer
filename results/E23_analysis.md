# E23 — Fixed acquired prior + residual learning

Source: results/E23.jsonl blob a5a8f0364b43248d0242cb7d3d66864a8995b5c4, 507 records, 18 final tests; Actions run 49603064842 completed successfully. Gutenberg 46, contiguous train/validation/test 126088/15761/15761 chars, vocab 43, seeds 200–202, 74539 trainable parameters, 1000 steps, CPU 2 threads.

| Mode | Final test NLL | Final test acc | Val 1.9 hits | Mean steps (hits) | Mean wall to val 1.9 s | Test NLL at 1.9 | Full 1000-step wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 1.764282 | 46.693% | 3/3 | 650 | 7.24074 | 1.858419 | 11.24625 |
| E20 | 1.889467 | 43.233% | 0/3 | — | — | — | 10.82154 |
| Direct | 1.910194 | 43.045% | 0/3 | — | — | — | 10.92353 |
| Zero head | 1.764202 | 46.716% | 3/3 | 683.33 | 7.20803 | 1.853636 | 10.93026 |
| Bigram residual | 1.753193 | 47.049% | 3/3 | 616.67 | 6.61372 | 1.850037 | 11.21887 |
| Trigram residual | 1.719518 | 47.732% | 3/3 | 266.67 | 3.19878 | 1.856970 | 11.41686 |

Primary NLL 1.90: trigram residual passes the preregistered paired test NLL <= random + 0.02 and final test <= random + 0.02 in all seeds. Wall ratio 2.264x (including acquisition, initialization, updates, validation, checkpointing/logging until threshold; excluding shared dataset fetching/processing 0.34813s and deferred test evaluation). Including shared data time per mode gives 2.140x. Per-seed wall ratios 2.95/1.81/2.15. Random first run includes cold framework initialization; even excluding seed 200 ratio of means is 1.958x. Full 1000-step run is not faster (11.417 vs 11.246 s); benefit is fewer updates to target. At val 1.8 random reaches 1/3 vs trigram 3/3; no all-pair speed ratio. Final test improves by 0.04476 nats (2.54%, PPL ratio exp(-0.04476)=0.9562).

Diagnostic 2.5: trigram and bigram at step 0; 0.04280 vs random 1.66374 s (38.87x excluding shared data; 5.15x including shared data). Not a 50x training claim. Fixed standalone trigram is already better on test (1.87976) than random at this early target (2.37725); it is not a full-quality trained LM (random final 1.76428). Standalone bigram test 2.35884. A simple explicit predictor is a necessary baseline.

Val NLL step 0 -> 1: random 4.08805 -> 3.83130; E20 2.51352 -> 3.09584; direct 2.72806 -> 3.77634; bigram residual 2.37565 -> 2.37596; trigram residual 1.91366 -> 1.91406. Fixed prior prevents destructive overwriting; residual can still perturb the combined distribution. Zero head alone does not explain the speedup.

Memory: trigram prior 325424 bytes vs 74539 float32 trainable parameters (298156 bytes), doubling combined nominal float storage (2.09x). Bigram prior 7396 bytes. No optimizer memory or peak RSS measurements, no GPU, no word/subword model, one small book, three seeds. It is ordinary empirical n-gram conditional information, not proven independent or minimal CON constraints. SVD does not measure independent CONs. No 50x equal-final-quality result and no generalization to large language model established.

Next hypothesis: variable-order, train-only sparse context closure can acquire additional predictive information beyond the trigram while limiting storage; compare fixed sparse order-4 and order-5 priors plus residual to direct trigram residual, random/zero-head and standalone priors on a fresh corpus. Count exact buffer size, fitting, lookup, validation and cold data time. No test-driven tuning.
