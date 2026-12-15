# E31 — Exact packed predictive relations

Source: results/E31.jsonl, blob 4992b4555cac2dae2e50ce2df5480619c8202da4. Actions run 49630811499 success. 678 rows, 24 final tests, seeds 1000–1002, CPU 2 threads, 1000 x 512 tokens. BPE 769, train books 84/1342/1661, val 1184, test 5200; 118075/17031/15441 tokens. Train-only tokenizer and prior; no observed exact 16-token overlap (not proof of no contamination). Shared cold preparation 12.524716 s.

| Mode | Params | Final test NLL | Mean steps to val 4.5 | Wall to 4.5 s | Full cold wall s | Deployment (weights + prior) bytes |
|---|---:|---:|---:|---:|---:|---:|
| random |168193|4.341455|783.33|5.3006|19.3715|672772|
| zero_head |168193|4.330161|733.33|4.9407|19.3154|672772|
| cross_adaptive |168258|4.045473|20|1.8279|23.6619|2627508|
| tiny_random |59553|4.584545|not reached|—|16.1671|238212|
| tiny_zero_head |59553|4.550115|not reached|—|16.1785|238212|
| tiny_half |59553|4.226629|66.67|1.2821|19.4201|2192688|
| tiny_cross_adaptive |59586|4.135916|33.33|1.7957|20.4496|2192820|
| tiny_packed_cross_adaptive |59586|4.135916|33.33|1.5432|20.4480|543120|

Exact packing: all five train-only prior representations pass exhaustive stored-count checks plus train/random window logit audit, max absolute difference 0. Dense deployment prior 1954476 -> 304776 bytes (6.413x); cross-fitted prior buffers 8373380 -> 1291392 (6.484x). Dense and packed final and hit test metrics identical for all seeds. Compact hybrid weights+prior 543120 vs 672772 full neural only (-19.27%, excluding common tokenizer and runtime/optimizer storage). 64.57% fewer trainable params. Compact hybrid final NLL 4.135916 vs 4.330161 full zero-head (all three seeds pass +.02 noninferiority), but worse than full cross-adaptive 4.045473 in every seed. Test accuracy .18914 vs .12926 for zero head. No full-run training speedup: 20.448s vs 19.315s (1.059x slower), dense vs packed full wall essentially unchanged. Packing prep .621 vs .949s; audit cost 1.819s separately measured (optional verification, not normal training).

Primary 4.5 validation threshold comparison packed tiny vs strongest non-prior full zero head: 22x fewer steps and 3.20x warm wall, 1.24x cold through validation only, but seed-paired hit test NLL differences +.0398,+.0762,-.0453; 1/3 pass +.02. Therefore no accepted equal-quality speedup at primary threshold. Full cross-adaptive also fails 2/3 primary paired comparisons. Earlier val 5.0 hit at step 0 packed tiny, ~.731s vs 1.618s zero head, cold 13.256 vs 14.143s (~1.067x), paired test passes all three; this is coarse quality and not evidence of 50x. Prior-only half test NLL 4.50226; unigram 5.72096, bigram 5.51226, trigram 5.10736. Hybrid gains beyond standalone prior.

Limitations: one validation and one test book, 3 seeds, small language modeling, no downstream semantic/general LLM evidence. Sparse n-gram empirical predictive relationships are not proof of independent CON or minimal generative relations. Deployment size is tensor bytes only, not peak memory. Full wall includes deferred tests; threshold wall includes acquisition and validation but not deferred test time. No claims of 50x.

Next hypothesis: replace the tiny neural residual attention stack with inexpensive causal local-context features (current, previous two tokens, and past mean), preserving packed cross-fit acquisition and comparable baselines. Test whether independent context processing costs can fall without sacrificing stronger-quality held-out NLL. Predeclare tighter quality thresholds and keep same compute accounting.
