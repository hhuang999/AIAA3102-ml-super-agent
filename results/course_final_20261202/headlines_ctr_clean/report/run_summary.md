# SuperAgent run summary

## Overview

- Started: 2026-12-02T11:44:47+08:00; updated: 2026-12-02T16:38:32+08:00; elapsed: 17625.2 s
- Stop reason: no_deliverable_action
- Metric direction: higher is better (source: cli)
- Detected modalities: text; pretrained mode: catalog
- Nodes: 125 (81 ok, 44 failed) in 5 branches

## Best solution

- Node `f21f77ad71274e43` (refine, branch 5), score **0.8213**

Improvement path:

| # | node | kind | score | plan |
|---|---|---|---|---|
| 1 | `f56eae1a7ba64f4e` | synthesis | 0.7947 | Overview: The solution uses a shared-weight Siamese DeBERTa-v3 scorer with an additive Bradley-Terry interpretation: eac |
| 2 | `32d7e452cc5440b5` | promote | 0.7787 | Overview: The solution uses a shared-weight Siamese DeBERTa-v3 scorer with an additive Bradley-Terry interpretation: eac |
| 3 | `671090689784410d` | borrow | 0.8043 | Analysis: The current solution already employs the Siamese shared-scorer design that made Reference 1 strong, so archite |
| 4 | `2f2c18f60f574666` | retrospect | 0.8000 | Analysis: Every member's validation curve peaks at epoch 1-2 (0.782-0.800) and then decays while train loss keeps fallin |
| 5 | `a53eb07e531145f4` | retrospect | 0.8106 | Analysis: The branch has stalled because every member is the same additive Siamese scorer trained on the same data, so s |
| 6 | `6c46a0600ce0457b` | retrospect | 0.8191 | Analysis: The plateau at ~0.815 is a diversity ceiling, not a capacity or tuning problem: all six ensemble members share |
| 7 | `f21f77ad71274e43` | refine | 0.8213 | Analysis: The single-model validation accuracy (~0.80) is much lower than the 4-member ensemble (0.819), so variance red |

## Score timeline

| step | elapsed (s) | node | kind | branch | score |
|---|---|---|---|---|---|
| 2 | 583.7 | `5a0aaf88c953491d` | repair | 2 | 0.7149 |
| 3 | 584.9 | `1dda64558c43481d` | draft | 1 | 0.7819 |
| 9 | 1318.9 | `220bcdca38564118` | refine | 1 | 0.7894 |
| 15 | 1787.6 | `f56eae1a7ba64f4e` | synthesis | 5 | 0.7947 |
| 39 | 3278.0 | `bf0a185c03064f51` | retrospect | 1 | 0.8011 |
| 42 | 3453.5 | `61b04f0164264e4c` | refine | 6 | 0.8021 |
| 47 | 4051.7 | `a2ce02d95655470d` | retrospect | 5 | 0.8053 |
| 68 | 6933.1 | `a53eb07e531145f4` | retrospect | 5 | 0.8106 |
| 79 | 8093.6 | `da42f0b24aa34137` | refine | 5 | 0.8149 |
| 103 | 12183.0 | `6c46a0600ce0457b` | retrospect | 5 | 0.8191 |
| 109 | 13846.7 | `f21f77ad71274e43` | refine | 5 | 0.8213 |

## Branches

| branch | origin | nodes | ok | best score | origin plan |
|---|---|---|---|---|---|
| 1 | draft | 65 | 38 | 0.8085 | [data_prep] This step cleans and normalises both headline columns, builds three text views per row (headline A, headline |
| 2 | draft | 3 | 1 | 0.7149 | [data_prep] This step reads the provided train/val/test splits, normalizes and cleans both headlines while preserving ca |
| 3 | draft | 8 | 7 | 0.7596 | [data_prep] This step ingests the three CSVs, cleans the headline text (Unicode NFKC, control-char/whitespace normalizat |
| 5 | synthesis | 43 | 30 | 0.8213 | Overview: The solution uses a shared-weight Siamese DeBERTa-v3 scorer with an additive Bradley-Terry interpretation: eac |
| 6 | synthesis | 6 | 5 | 0.8021 | Overview: The new solution uses a shared-weight Siamese DeBERTa-v3 headline scorer with an additive Bradley–Terry formul |

## Operators

| operator | count | ok | ok rate | improved | mean gain |
|---|---|---|---|---|---|
| draft | 3 | 2 | 0.67 | 0 | - |
| refine | 23 | 15 | 0.65 | 6 | -0.0033 |
| repair | 31 | 26 | 0.84 | 0 | - |
| retrospect | 44 | 32 | 0.73 | 10 | -0.0081 |
| borrow | 3 | 2 | 0.67 | 1 | 0.0122 |
| synthesis | 2 | 2 | 1.00 | 0 | - |
| promote | 19 | 2 | 0.11 | 1 | -0.0064 |

## Key events

- [583.7 s] repair_succeeded (node 5a0aaf88c953491d): repaired node 032f143bafba4baa
- [583.7 s] new_global_best (node 5a0aaf88c953491d): score 0.714894
- [584.9 s] new_global_best (node 1dda64558c43481d): score 0.781915
- [888.0 s] repair_succeeded (node 25532e3a77fc4688): repaired node 8fe44a7ee35e494f
- [1318.9 s] new_global_best (node 220bcdca38564118): score 0.789362
- [1550.9 s] synthesis (node f56eae1a7ba64f4e): synthesis from branches [1, 3, 2]
- [1669.2 s] plateau_response (node 82baa0246e3d4ad0): retrospect on node 220bcdca38564118
- [1669.2 s] escalated_prompt (node 82baa0246e3d4ad0): escalated requirements for retrospect
- [1787.6 s] new_global_best (node f56eae1a7ba64f4e): score 0.794681
- [1892.2 s] plateau_response (node 566867a80f0846b1): retrospect on node cd344105ea6d4ecd
- [1892.2 s] escalated_prompt (node 566867a80f0846b1): escalated requirements for retrospect
- [1902.8 s] plateau_response (node 182488fbc4e64b36): retrospect on node 82baa0246e3d4ad0
- [1902.8 s] escalated_prompt (node 182488fbc4e64b36): escalated requirements for retrospect
- [2002.3 s] plateau_response (node 6bf99b0efdd543a1): retrospect on node 82baa0246e3d4ad0
- [2002.3 s] escalated_prompt (node 6bf99b0efdd543a1): escalated requirements for retrospect
- [2098.3 s] synthesis (node a12359bfb32f4c04): synthesis from branches [5, 1, 3, 2]
- [2347.0 s] plateau_response (node 353e0b487f0f489b): retrospect on node 6bf99b0efdd543a1
- [2347.0 s] escalated_prompt (node 353e0b487f0f489b): escalated requirements for retrospect
- [2647.0 s] plateau_response (node b652f25fccf94be4): retrospect on node cd344105ea6d4ecd
- [2647.0 s] escalated_prompt (node b652f25fccf94be4): escalated requirements for retrospect
- [2785.3 s] plateau_response (node 070024c7d1734a5a): retrospect on node 353e0b487f0f489b
- [2785.3 s] escalated_prompt (node 070024c7d1734a5a): escalated requirements for retrospect
- [2799.4 s] plateau_response (node 549dcce9858e4f3f): retrospect on node 82baa0246e3d4ad0
- [2799.4 s] escalated_prompt (node 549dcce9858e4f3f): escalated requirements for retrospect
- [2915.9 s] plateau_response (node bf0a185c03064f51): retrospect on node 6bf99b0efdd543a1
- [2915.9 s] escalated_prompt (node bf0a185c03064f51): escalated requirements for retrospect
- [3211.3 s] plateau_response (node 4851fb83ae224a40): retrospect on node 566867a80f0846b1
- [3211.3 s] escalated_prompt (node 4851fb83ae224a40): escalated requirements for retrospect
- [3232.6 s] plateau_response (node 0edf69be0b344828): retrospect on node b652f25fccf94be4
- [3232.6 s] escalated_prompt (node 0edf69be0b344828): escalated requirements for retrospect
- [3272.3 s] plateau_response (node a2ce02d95655470d): retrospect on node 32d7e452cc5440b5
- [3278.0 s] new_global_best (node bf0a185c03064f51): score 0.801064
- [3453.5 s] new_global_best (node 61b04f0164264e4c): score 0.802128
- [3484.2 s] plateau_response (node 671090689784410d): borrow on node 32d7e452cc5440b5
- [3487.8 s] repair_succeeded (node c2ac77ae8cfb4cdc): repaired node 546f4858e7764a9e
- [3664.2 s] repair_succeeded (node 428015c31f9b4f78): repaired node 0a06ff18a0644d6f
- [3737.3 s] repair_succeeded (node 144f5a9a065c45fb): repaired node c9671daedaef43cf
- [3804.8 s] plateau_response (node 7716cde6c1bd41d9): retrospect on node bf0a185c03064f51
- [3804.8 s] escalated_prompt (node 7716cde6c1bd41d9): escalated requirements for retrospect
- [4051.7 s] new_global_best (node a2ce02d95655470d): score 0.805319
- [4077.0 s] repair_succeeded (node 50bb64bf0cd74117): repaired node b55ca0d2445a4ce0
- [4108.7 s] plateau_response (node 9b32c508b4c84bcf): retrospect on node 428015c31f9b4f78
- [4108.7 s] escalated_prompt (node 9b32c508b4c84bcf): escalated requirements for retrospect
- [4233.9 s] plateau_response (node 3d46c950a49b4551): retrospect on node c2ac77ae8cfb4cdc
- [4233.9 s] escalated_prompt (node 3d46c950a49b4551): escalated requirements for retrospect
- [4721.4 s] plateau_response (node 9f7894a9980743f0): retrospect on node bf0a185c03064f51
- [4721.4 s] escalated_prompt (node 9f7894a9980743f0): escalated requirements for retrospect
- [5004.1 s] repair_succeeded (node 559fecc9f854441c): repaired node 93f29cda401f40b6
- [5140.2 s] escalated_prompt (node fe5f6b218bec458b): escalated requirements for refine
- [5284.3 s] plateau_response (node 12d5270dc09b41d5): retrospect on node a2ce02d95655470d
- [5284.3 s] escalated_prompt (node 12d5270dc09b41d5): escalated requirements for retrospect
- [5299.0 s] plateau_response (node 0d381c20b165435a): retrospect on node 7716cde6c1bd41d9
- [5299.0 s] escalated_prompt (node 0d381c20b165435a): escalated requirements for retrospect
- [5358.1 s] plateau_response (node bd262e5158684caf): retrospect on node 671090689784410d
- [5358.1 s] escalated_prompt (node bd262e5158684caf): escalated requirements for retrospect
- [5396.3 s] plateau_response (node 5eeb15feef8c49e2): retrospect on node c62114b56c5f490c
- [5396.3 s] escalated_prompt (node 5eeb15feef8c49e2): escalated requirements for retrospect
- [5439.6 s] plateau_response (node 2f2c18f60f574666): retrospect on node 671090689784410d
- [5439.6 s] escalated_prompt (node 2f2c18f60f574666): escalated requirements for retrospect
- [5491.3 s] plateau_response (node 310c56c6f8204fe0): retrospect on node a2ce02d95655470d
- [5491.3 s] escalated_prompt (node 310c56c6f8204fe0): escalated requirements for retrospect
- [5499.4 s] plateau_response (node f275e7a7ee2d47ea): retrospect on node 688ffaa273db414a
- [5499.4 s] escalated_prompt (node f275e7a7ee2d47ea): escalated requirements for retrospect
- [6046.4 s] plateau_response (node a53eb07e531145f4): retrospect on node 2f2c18f60f574666
- [6046.4 s] escalated_prompt (node a53eb07e531145f4): escalated requirements for retrospect
- [6127.0 s] repair_succeeded (node 2ce03e50e93f4bac): repaired node 182488fbc4e64b36
- [6210.1 s] plateau_response (node 7ced063164744558): retrospect on node 2ce03e50e93f4bac
- [6210.1 s] escalated_prompt (node 7ced063164744558): escalated requirements for retrospect
- [6260.9 s] plateau_response (node 53bd2782a8d945f0): retrospect on node 5eeb15feef8c49e2
- [6260.9 s] escalated_prompt (node 53bd2782a8d945f0): escalated requirements for retrospect
- [6844.5 s] plateau_response (node 626ebb84e3cf466e): retrospect on node c62114b56c5f490c
- [6844.5 s] escalated_prompt (node 626ebb84e3cf466e): escalated requirements for retrospect
- [6933.1 s] new_global_best (node a53eb07e531145f4): score 0.810638
- [6982.4 s] plateau_response (node b92a80555d1b4732): borrow on node 9f7894a9980743f0
- [7159.9 s] repair_succeeded (node f98ab8e1c26a415c): repaired node 2b6f8d24095948b2
- [7269.3 s] plateau_response (node ad33bd83aae241b6): retrospect on node 7ced063164744558
- [7269.3 s] escalated_prompt (node ad33bd83aae241b6): escalated requirements for retrospect
- [7318.3 s] repair_succeeded (node e92ad9ce751f4871): repaired node 6439b730c7a2408d
- [7318.3 s] chain_ended (node e92ad9ce751f4871): chain ended after repeated attempts without progress
- [7743.7 s] plateau_response (node 4ff068205b354f50): borrow on node 7ced063164744558
- [8093.6 s] new_global_best (node da42f0b24aa34137): score 0.814894
- [8190.4 s] repair_succeeded (node 40c1e0c6dc074b9c): repaired node 55264fa062f049dc
- [8360.2 s] plateau_response (node 7e27198b98424485): retrospect on node ad33bd83aae241b6
- [8360.2 s] escalated_prompt (node 7e27198b98424485): escalated requirements for retrospect
- [8704.9 s] repair_succeeded (node 0227707e662d4bae): repaired node c80dc1788042431d
- [8884.7 s] plateau_response (node 38f7ed306030435d): retrospect on node 50bb64bf0cd74117
- [8884.7 s] escalated_prompt (node 38f7ed306030435d): escalated requirements for retrospect
- [9027.7 s] plateau_response (node 745dda31dc624d22): retrospect on node 4ff068205b354f50
- [9027.7 s] escalated_prompt (node 745dda31dc624d22): escalated requirements for retrospect
- [9433.6 s] repair_succeeded (node 954fc7c7957c45b0): repaired node 000f183456144c4f
- [9802.4 s] repair_succeeded (node 8c0d47f6ad0a49d5): repaired node 4851fb83ae224a40
- [10160.9 s] repair_succeeded (node 6e13dcbd998040ba): repaired node e611fa1650064253
- [10369.1 s] repair_succeeded (node 39429a6d3bb84f24): repaired node ac36cc4cd2114d9e
- [10470.1 s] plateau_response (node 7b86954532da4069): retrospect on node 6e13dcbd998040ba
- [10470.1 s] escalated_prompt (node 7b86954532da4069): escalated requirements for retrospect
- [10537.4 s] repair_succeeded (node 37a05384e81f4ff1): repaired node 0edf69be0b344828
- [10560.8 s] plateau_response (node 7f0061d7b169483a): retrospect on node b8fab64b5f264bc8
- [10560.8 s] escalated_prompt (node 7f0061d7b169483a): escalated requirements for retrospect
- [10603.6 s] plateau_response (node 5fb381140c0b4cf4): retrospect on node da42f0b24aa34137
- [10603.6 s] escalated_prompt (node 5fb381140c0b4cf4): escalated requirements for retrospect
- [10727.2 s] plateau_response (node 388f72920b744453): retrospect on node da42f0b24aa34137
- [10727.2 s] escalated_prompt (node 388f72920b744453): escalated requirements for retrospect
- [10945.5 s] repair_succeeded (node 01d79f9afaf647cc): repaired node 9b32c508b4c84bcf
- [11005.9 s] plateau_response (node 348b3ee397504318): retrospect on node 626ebb84e3cf466e
- [11005.9 s] escalated_prompt (node 348b3ee397504318): escalated requirements for retrospect
- [11089.7 s] plateau_response (node 6c46a0600ce0457b): retrospect on node a53eb07e531145f4
- [11089.7 s] escalated_prompt (node 6c46a0600ce0457b): escalated requirements for retrospect
- [11399.5 s] repair_succeeded (node 35c1883adc4a4989): repaired node febfbc1244b747d3
- [11526.6 s] plateau_response (node 20e2388058f543b0): retrospect on node 53bd2782a8d945f0
- [11526.6 s] escalated_prompt (node 20e2388058f543b0): escalated requirements for retrospect
- [11979.5 s] repair_succeeded (node 217a34ab92b44132): repaired node 82b86640e2d64a06
- [12183.0 s] new_global_best (node 6c46a0600ce0457b): score 0.819149
- [12339.9 s] plateau_response (node 17130f3643f34082): retrospect on node 217a34ab92b44132
- [12339.9 s] escalated_prompt (node 17130f3643f34082): escalated requirements for retrospect
- [12801.5 s] repair_succeeded (node c050711f14204507): repaired node fe5f6b218bec458b
- [13235.0 s] plateau_response (node 5f03c3436b3644c9): retrospect on node 0227707e662d4bae
- [13235.0 s] escalated_prompt (node 5f03c3436b3644c9): escalated requirements for retrospect
- [13846.7 s] new_global_best (node f21f77ad71274e43): score 0.821277
- [14026.3 s] repair_succeeded (node ef3137d26adc46b0): repaired node 12d5270dc09b41d5
- [14436.2 s] repair_succeeded (node 2d3718d9da52467a): repaired node bd262e5158684caf
- [14639.1 s] plateau_response (node e4ce61ec36de4b87): retrospect on node d207b62858e8400c
- [14639.1 s] escalated_prompt (node e4ce61ec36de4b87): escalated requirements for retrospect
- [14828.1 s] repair_succeeded (node 73e61632c21c42ff): repaired node f275e7a7ee2d47ea
- [15239.9 s] plateau_response (node d3fcb1edfbce4517): retrospect on node e4ce61ec36de4b87
- [15239.9 s] escalated_prompt (node d3fcb1edfbce4517): escalated requirements for retrospect
- [15438.9 s] escalated_prompt (node df7b826251c54a7a): escalated requirements for refine
- [15593.6 s] repair_succeeded (node 954cb47af8834024): repaired node ea71536ba4314bb2
- [15959.9 s] repair_succeeded (node a0477673d2ff4886): repaired node b3b74c8c1e5b4fb7
- [16056.3 s] plateau_response (node d494fe7e69a1410a): retrospect on node f21f77ad71274e43
- [16056.3 s] escalated_prompt (node d494fe7e69a1410a): escalated requirements for retrospect
- [16084.3 s] plateau_response (node 1797de5eb04446fe): retrospect on node c11d64cb9d3a4c0e
- [16084.3 s] escalated_prompt (node 1797de5eb04446fe): escalated requirements for retrospect
- [16189.4 s] plateau_response (node d6918b7aaba94293): retrospect on node a0477673d2ff4886
- [16189.4 s] escalated_prompt (node d6918b7aaba94293): escalated requirements for retrospect
- [16377.5 s] plateau_response (node 52f21bf619774714): retrospect on node 6c46a0600ce0457b
- [16377.5 s] escalated_prompt (node 52f21bf619774714): escalated requirements for retrospect

## Top solutions

| rank | node | score | branch | kind | artifacts |
|---|---|---|---|---|---|
| 1 | `f21f77ad71274e43` | 0.8213 | 5 | refine | True |
| 2 | `c11d64cb9d3a4c0e` | 0.8202 | 5 | refine | True |
| 3 | `6c46a0600ce0457b` | 0.8191 | 5 | retrospect | True |
| 4 | `d494fe7e69a1410a` | 0.8170 | 5 | retrospect | True |
| 5 | `da42f0b24aa34137` | 0.8149 | 5 | refine | True |
| 6 | `17130f3643f34082` | 0.8085 | 1 | retrospect | True |
| 7 | `7ced063164744558` | 0.8064 | 1 | retrospect | False |
| 8 | `4ff068205b354f50` | 0.8053 | 1 | borrow | False |
| 9 | `61b04f0164264e4c` | 0.8021 | 6 | refine | False |
| 10 | `bf0a185c03064f51` | 0.8011 | 1 | retrospect | False |
| 11 | `9f7894a9980743f0` | 0.8000 | 1 | retrospect | False |
| 12 | `a12359bfb32f4c04` | 0.7936 | 6 | synthesis | False |
| 13 | `2b96a6c28e724651` | 0.7926 | 6 | refine | False |
| 14 | `d3fcb1edfbce4517` | 0.7596 | 3 | retrospect | False |
| 15 | `d207b62858e8400c` | 0.7543 | 3 | refine | False |
| 16 | `4f59f9834b5f40ac` | 0.7532 | 3 | draft | False |
| 17 | `e4ce61ec36de4b87` | 0.7511 | 3 | retrospect | False |
| 18 | `989a7304d92b42b2` | 0.7351 | 6 | refine | False |
| 19 | `0227707e662d4bae` | 0.7319 | 3 | repair | False |
| 20 | `5a0aaf88c953491d` | 0.7149 | 2 | repair | False |

## Ensemble

- Available: False; primary size: None; strategy: None

## Final result

- Kind: single; method: single; metric: accuracy
- Validation score: 0.8213 (single best: 0.8213; shared validation samples: 940)
- Reason: no ensemble beat the single best solution on both validation halves (the ensembles tied with it on the task metric; no second measure for this encoding)
  - rank 1 `f21f77ad71274e43` weight 1.0000

## Diagnostics

- Nodes per hour: 25.55; median step 406.0 s; median script 301.2 s; slot utilization 0.933
- Selection modes: {'initial': 3, 'adaptive': 150}; after the exploit phase began: {}
- Chain share: 0.0; chains left for an elite node: 0; for synthesis: 0
- Operators: {'draft': 3, 'refine': 23, 'repair': 31, 'retrospect': 44, 'borrow': 3, 'synthesis': 2, 'promote': 19}
- Effective branches (window 10): first half 2.262, second half 2.283
- Smoke runs: {'failed': 21, 'passed': 81, 'none': 19}; validation files: {'ok': 81}
- Not triggered (elite_pick): 0 steps started after the exploit phase began (progress >= 0.5); none drew elite_pick

## Control

- Controller: adaptive; rules: {'cost_cap': 'enforce'}
- Cost (cap currency CNY): 16.114757; limit 20.0; events: {}

## Failures

- reported_error: 34
- runtime_error: 6
- review_unresolved: 4

## Resource usage

- LLM HTTP attempts: 501 (46 failed); prompt tokens 7117497, completion tokens 2249315 (reasoning 1317771); known cost 16.114757 CNY; attempts without usage 26
- Embedding: 152 calls, 94015 tokens, cost 0.0 CNY
- Script runs: 121 (1 timeouts), total 51065.5 s

| agent | calls | prompt tokens | completion tokens | cost |
|---|---|---|---|---|
| desc_cleaner | 1 | 406 | 277 | 0.001514 |
| draft_integrator | 5 | 70518 | 66751 | 0.337522 |
| draft_writer.data_prep | 4 | 28685 | 48391 | 0.222249 |
| draft_writer.model_def | 6 | 42744 | 49198 | 0.239536 |
| draft_writer.train_eval | 4 | 52010 | 110570 | 0.49429 |
| patch_coder | 127 | 2064266 | 488556 | 4.01849 |
| planner.structured | 86 | 1478202 | 452548 | 3.288394 |
| repair_coder | 44 | 699550 | 24364 | 0.797006 |
| result_reader | 120 | 1306045 | 32212 | 1.434893 |
| reviewer | 83 | 1044394 | 436558 | 2.790626 |
| script_coder | 21 | 330677 | 539890 | 2.490237 |
