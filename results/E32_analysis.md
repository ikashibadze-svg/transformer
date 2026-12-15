# E32 — Causal local residual, quality and total cost

Result blob 92103e77c2c60791e53e587ffbeeb5b1dbfd0cbb; Actions 49631867566 success; 678 rows, 24 final tests, 3 seeds 1100–1102. Train Gutenberg 84/1342/1661, validation 98, test 2701. 118075/16795/18788 tokens, train-only BPE vocab 769, zero observed exact 16-token overlap. Shared data/warmup 7.28094s. 1000 updates of 512 tokens, 2 CPU threads.

| Mode | Final test NLL | Update s | Full cold s | Deployment bytes |
|---|---:|---:|---:|---:|
| random |4.720454|4.2604|12.9227|672772|
| zero_head |4.734468|4.2462|12.8750|672772|
| cross_adaptive |4.471768|5.1994|17.5877|2627508|
| tiny_zero_head |4.903085|2.0788|9.9623|238212|
| tiny_packed_half |4.591384|2.8007|14.0310|542988|
| tiny_packed_cross_adaptive |4.544594|2.9309|14.5881|543120|
| local_random |4.838802|1.4057|9.4282|245636|
| local_packed_cross_adaptive |4.527456|2.2530|13.6544|550544|

Local packed vs tiny packed: full update time -23.1%, cold full -6.4%, final test NLL improves in the first two paired seeds; third local +.00231, within .02 margin. Full cross-adaptive remains best final quality; local not noninferior vs it in all seeds. Full 1000-step local packed still slower than full random/zero-head neural controls.

At common primary validation 4.5, local packed hits at step 0 but fails paired test noninferiority for one seed against full zero-head. At 4.4, fails all three. At 5.0, fixed packed half at step 0 passes paired test with controls and is ~5.26x faster warm vs zero-head, ~1.12x cold through validation, but prior-only half already yields this coarse quality (test NLL 4.842337); not evidence of high-quality acceleration.

Important exploratory comparison: prelisted validation target 4.2 reached by local packed at mean 266.67 updates, mean warm wall 2.38677s and cold through validation 9.66771s. Test NLL per seed 4.62640,4.65784,4.63883 (mean 4.64103), better than both full random and zero-head at 1000 updates in all three paired seeds. Against full zero-head 1000 wall through val 5.37144s, cold 12.65237s: 3.75x fewer updates, 2.25x warm wall, 1.31x cold wall (-23.6%). Against stronger full random 1000 wall 5.40599s, 12.68693s cold: 2.26x and 1.31x. This is exploratory cross-threshold comparison, NOT the predeclared same-threshold test; full baseline misses 4.2 (all seeds). Deferred test cost not isolated per checkpoint; full wall includes all tests. Cannot claim 50x. Standalone trigram test 5.59621; tempered half 4.84234.

Next and final experiment E33 should preregister quality matching against each full baseline final, fixed validation milestones and charge data, acquisition, run/validation and test. Optimize repeated prior computation by compiling conditional sparse additive logit corrections once, rather than repeatedly computing dense probability updates and logs. Preserve old controls and test numerical equivalence; no claim that statistical n-grams are independent CON. Limitations: tiny model, one held-out book per split, 3 seeds, tensor storage not peak memory, no downstream semantic tasks.
