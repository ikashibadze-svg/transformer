# E33 — Final bounded experiment: compiled predictive log corrections

Source results/E33.jsonl blob 59da1f7ec99487cc69bdb9f9475e86bbdd32be42; Actions 49636185346 success. 24 final models, seeds 1200–1202, 2 CPU threads, 1000 updates max, 512 tokens/update. Train Gutenberg 84/1342/1661 (118075 tokens), validation 11 (16418), test 174 (16309). Train-only BPE vocab 769. Shared measured data/warmup 12.638310s. No observed exact 16-token train/evaluation overlap; not proof of no contamination.

## Preregistered primary comparison
For each seed choose largest fixed validation threshold <= min(final validation NLL of random and zero_head) minus .10, without test data. Require candidate test NLL <= both full neural baselines + .02 on every seed. Compare candidate cold time through selected hit including individual deferred test vs fastest full neural baseline through its final test. Quality compared to the lower NLL of both baselines, even if other is faster.

| Seed | Target | Fastest baseline cold s | Best baseline test NLL | Compiled local cross steps | Candidate cold s | Candidate test NLL | Cold saving |
|---|---:|---:|---:|---:|---:|---:|---:|
|1200|4.3|20.709834|4.254730|900|18.899427|3.971579|8.74%|
|1201|4.4|20.710638|4.288599|400|16.141526|4.055982|22.06%|
|1202|4.3|20.564908|4.270416|1000|19.339555|3.978884|5.96%|
|mean|—|20.661793|4.271248|766.67|18.126836|4.002148|12.27%|

Primary verdict: PASS for local_log_packed_cross_adaptive: all three seeds beat both full neural controls in test NLL and cold elapsed time. Mean ratio 1.139846x cold; 1.46186x after excluding only common prep (8.023483 vs 5.488526s). Test NLL lower by 6.30%. 23.33% fewer sampled training tokens (392533 vs 512000), 63.47% fewer trainable parameters (61442 vs 168193). Deployment tensors 701390 vs 672772 bytes (+4.25%), so memory reduction not established; peak RAM, FLOPs and energy not measured. Cold timing includes validation and checkpointing and individual deferred test (including restore overhead for candidate). The complete research run includes additional tests, which are not required for deployment selection. Three seeds are not a population-wide statistical guarantee. Eight modes compared; a further independent replication would be required to rule out selection among variants. 

Uncompiled local cross hits the same thresholds and NLL but fails strictly faster cold time on seed 1202 versus fastest baseline (20.6151 vs 20.5649). Mean cold 19.131209s. Compiled version 5.25% faster at identical points; compilation audit maximum absolute logit difference 1.90735e-6 on five prior tables, all audited windows pass. Final mean test NLL 3.9708223 for compiled and uncompiled, identical mean accuracy .2027873. Compile increases prior deployment bytes 304776 -> 455622; exact integer packing before compilation remains an alternative. All other hybrid modes either miss at least one selected threshold or fail to be faster than both baseline times in all seeds. Full adaptive final NLL 3.941428 is better than local compiled, but cold final time 25.720506s. Thus quality leader among hybrids is not the speed baseline. No claim of 50x.

| Mode | Final test NLL | Mean full cold time through final test (excluding intermediate deferred tests) | Mean update-only time | Deployment tensor bytes |
|---|---:|---:|---:|---:|
| random |4.289282|20.6786|6.3678|672772|
| zero_head |4.271696|20.6849|6.3512|672772|
| cross_adaptive |3.941428|25.7205|7.5897|2627508|
| tiny_packed_half |4.092819|20.9435|4.2652|542988|
| tiny_packed_cross_adaptive |4.016776|21.8008|4.5277|543120|
| local_packed_cross_adaptive |3.970822|20.5624|3.4572|550544|
| local_log_packed_cross_adaptive |3.970822|19.3235|3.1772|701390|
| local_log_packed_half |4.049876|18.5502|2.9659|701258|

## Final series E21–E33
Twelve experiments after E21 (E22–E33) completed; stop new queue entries per instruction. E21 SVD compression did not establish independent CON or strong reconstructed quality. E22 direct head initialization did not yield robust equal-quality acceleration. E23 fixed predictive priors plus residual yielded paired threshold improvements on character text; E24 very large early threshold speedups largely explained by a standalone n-gram predictor; not evidence for neural training or general language scaling. E25/E26/E27 reproduced selected threshold improvements on real text/BPE with substantial acquisition/storage costs and deferred tests excluded from threshold clocks. E28/E29 failed primary speed/quality criteria; E30 capacity substitution succeeded at selected thresholds but increased storage, E31 exact integer packing fixed much of deployment overhead without primary matched-quality speed, E32 local residual promising exploratory comparison, E33 confirms modest end-to-end time reduction for a small language predictor under fixed protocol. Main finding: acquire conditional statistical relationships train-only, preserve them while fitting a smaller residual, compile reusable calculations, and stop at validation-selected quality. Not proof of automatically deriving independent CONs, direct general neural weight compiler, or semantic acquisition. No extrapolation to production LLMs. Final overall 50x target: NOT ACHIEVED. Keep all baselines and raw outcomes. No new experiment queued.
