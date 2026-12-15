# E22 — Relation transfer (2026-12-15)

Source: results/E22.jsonl blob bc7ac432f29692eff579c91db56b3ab13ca18c96 (331 rows, 12 final tests, seeds 100–102); Actions push run 49593357698 and manual run 49602527061 succeeded. Gutenberg 12, contiguous train/val/test 129436/16180/16180 chars, vocab 58, 76474 parameters, 1000 updates, 2 CPU threads.

## Results (arithmetic mean across seeds)
| Method | Final test NLL | Final accuracy | Time to val NLL 2.5 (prep+train+val s) | Test NLL at 2.5 | Time to val NLL 1.9 (prep+train+val s) | Test NLL at 1.9 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1.77263 | 48.10% | 0.78685 | 2.38738 | 3.19522 (3/3) | 1.92833 |
| E20 | 1.95386 | 43.10% | 0.49279 | 2.42376 | 6.38804 (1/3 only) | 1.93560 |
| Direct | 1.90487 | 44.76% | 0.50883 | 2.43170 | 5.73871 (3/3) | 1.93574 |
| Relational | 1.90225 | 44.94% | 0.50466 | 2.43049 | 5.61077 (3/3) | 1.93632 |

Random reaches 2.5 at 100 steps, other modes at 50. Early elapsed ratio E20/random = 1.60x (random time / E20 time), but held-out test NLL is worse. At 1.9 relational takes 1.76x longer than random; direct 1.80x longer. E20 fails the higher quality threshold in two seeds. No equal-quality speedup established. Final compute (prep+train) 5.778/5.831/5.943/5.898 s. Shared data time 0.387 s; warmup, masked diagnostic fitting, logging and test evaluation not included in hit timers. Thus these are not strict cold end-to-end ratios.

Masked whole-context NLL (mean, lower is better): backoff/direct 2.71880, additive 2.95153, relational 2.88396, shuffled 3.31569. Relational improves over additive and shuffled in all 3 splits, but loses to the simple backoff in every split. This refutes the primary closure claim against the strongest control for this setup. Full-train direct trigram val/test NLL 1.86064/1.89650; relational 2.18572/2.21651; backoff 2.37184/2.37138. Those values alone do not imply neural training acceleration, and table storage/lookup must count. SVD coordinates are not counts of independent CONs.

Mean validation NLL step 0 -> 1: random 4.376 -> 4.087; E20 2.545 -> 4.468; direct 2.761 -> 3.571; relational 2.757 -> 3.564. The optimizer disrupts useful initialization, but this is observational, not proof of a specific mechanism.

## Decision
Test one change: retain a fixed train-only empirical conditional logit prior and optimize a zero-initialized residual Transformer, with matched no-prior zero-head, conventional random Transformer, direct compiler and bigram-prior controls. Use a separate corpus and fresh seeds. Include prior fitting, initialization, update and validation time; report prior storage, held-out test at predetermined validation thresholds and final test. Do not claim 50x or general language scaling on this character benchmark. Test whether a strong initial predictor can be preserved and improved instead of reconstructed. Keep original baselines and prior results unchanged.
