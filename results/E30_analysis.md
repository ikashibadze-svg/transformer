# E30 — Capacity substitution with acquired predictive relations

Source: results/E30.jsonl, blob 7fefd0dc7d4379488c81d6ab002facb2674d1cf7; 677 rows, 24 final tests, GitHub Actions 49628451348 completed successfully. BPE vocabulary 769, training books 84/1342/1661, validation 514, test 55; 118075/17354/16116 tokens, seeds 900–902, 1000 updates, 2 CPU threads. Shared data/tokenizer/warmup 12.291847 s. No observed exact 16-token overlap; not proof of no contamination.

| Mode | Trainable params | Test NLL | Test acc | Val 4.5 hits | Mean steps to 4.5 | Wall to 4.5 s | Full wall s | Prior bytes deployment/training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 168193 | 4.365840 | .14339 | 3/3 | 800 | 5.33687 | 19.04699 | 0/0 |
| Zero head | 168193 | 4.371229 | .14018 | 3/3 | 700 | 4.66952 | 19.02486 | 0/0 |
| Half | 168193 | 4.195404 | .18031 | 3/3 | 250 | 3.25090 | 22.44800 | 1954476/1954476 |
| Cross adaptive | 168258 | 4.105053 | .18785 | 3/3 | 83.33 | 2.52236 | 23.40244 | 1954476/8373380 |
| Tiny random | 59553 | 4.599199 | .11533 | 0/3 | — | — | 15.94888 | 0/0 |
| Tiny zero head | 59553 | 4.575661 | .11516 | 0/3 | — | — | 15.91390 | 0/0 |
| Tiny half | 59553 | 4.238848 | .18025 | 3/3 | 383.33 | 3.14559 | 19.35071 | 1954476/1954476 |
| Tiny cross adaptive | 59586 | 4.163155 | .18752 | 3/3 | 133.33 | 2.47193 | 20.33850 | 1954476/8373380 |

All four prior-augmented methods pass paired test-at-hit and final NLL noninferiority (+.02 nats tolerance) against both full random and full zero-head on all seeds. Tiny cross adaptive: 64.57% fewer neural parameters vs full random, 83.33% fewer updates to val 4.5, 4.64% lower final test NLL, +4.41 percentage points test accuracy. Mean wall ratio 2.159x vs random, 1.889x vs zero-head before shared preparation; including it 1.194x/1.149x. Mean update-only time for 1000 updates 3.88828s vs random 5.08035s (1.307x faster) and full cross 6.37111s (1.639x). Full 1000-step wall remains 6.78% slower than full random. No matched threshold speed ratio vs tiny no-prior baselines because neither reaches 4.5; final NLL improves against both. Tiny cross adaptive fails final noninferiority vs full cross adaptive in all seeds (differences +.09144/.04796/.03491); full cross remains quality leader (5.97% lower NLL vs random). No model reaches val 4.0.

Standalone half prior test NLL 4.469579, val 4.636277. It does not meet primary threshold. All prior methods reach diagnostic 5.0 at step zero, so that diagnostic is not evidence of gradient acceleration. Tiny cross deployment nominal weights+prior = 2192820 bytes (3.259x full random); training weights+retained priors = 8611724 bytes (12.800x), not peak process memory. Additional memory, tokenizer, validation, inference and scaling costs matter. Three seeds, small literary corpus, short contexts; predictive statistics are not independent CONs (nor does SVD count them). No 50x end-to-end or semantic capability claim.

E31 hypothesis: the previous prior format pads each context to 16 entries with int64 IDs and float32 counts. Replace it with exactly equivalent packed sparse storage (int32 keys/offsets, int16 IDs and safe integer counts). Test whether cross-fitting remains useful while reducing table memory and avoiding extra acquisition cost; compare same tiny architecture dense/packed cross adaptive, retain full random, zero head, full cross adaptive, tiny random/zero head and tiny half. Train-only equivalence audit, fresh held-out works/seeds, unchanged 24 runs and step budget. Exact packing is engineering, not proof of structural independence.
