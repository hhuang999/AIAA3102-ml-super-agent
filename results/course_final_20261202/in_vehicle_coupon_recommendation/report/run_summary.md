# SuperAgent run summary

## Overview

- Started: 2026-12-02T16:24:10+08:00; updated: 2026-12-02T18:21:55+08:00; elapsed: 7064.9 s
- Stop reason: no_deliverable_action
- Metric direction: higher is better (source: cli)
- Detected modalities: tabular; pretrained mode: catalog
- Nodes: 84 (63 ok, 21 failed) in 5 branches

## Best solution

- Node `1797a7c4b7e04755` (refine, branch 7), score **0.7759**

Improvement path:

| # | node | kind | score | plan |
|---|---|---|---|---|
| 1 | `77b549871a8543fc` | draft | - | [data_prep] **Overview.** This step builds the feature substrate for a route that has not been tried in the three drafts |
| 2 | `212c70f0a9db4d86` | repair | 0.7227 | I'll look at the failure. The output is empty, which strongly suggests an early crash before any print. The most likely  |
| 3 | `99263c3d7e12416b` | refine | 0.7724 | Analysis: The NODE-style soft-tree network is a smoothed surrogate for decision trees and pays for it on this small (~8k |
| 4 | `1797a7c4b7e04755` | refine | 0.7759 | Analysis: The current solution's test-facing weakness is that the neural soft-tree branch (fold acc ~0.72) is clearly in |

## Score timeline

| step | elapsed (s) | node | kind | branch | score |
|---|---|---|---|---|---|
| 2 | 489.5 | `74ee330765b949cd` | repair | 1 | 0.7522 |
| 3 | 522.1 | `39a921cc8def4cf2` | draft | 3 | 0.7640 |
| 7 | 862.8 | `1ac9ee8d5f7942e5` | refine | 3 | 0.7660 |
| 8 | 868.4 | `67b4ca256d734f2d` | draft | 2 | 0.7665 |
| 16 | 1674.4 | `1be97c34900443ee` | refine | 2 | 0.7670 |
| 17 | 1726.4 | `c016cb0ba99448c1` | refine | 3 | 0.7714 |
| 43 | 4038.8 | `99263c3d7e12416b` | refine | 7 | 0.7724 |
| 46 | 4335.5 | `1797a7c4b7e04755` | refine | 7 | 0.7759 |

## Branches

| branch | origin | nodes | ok | best score | origin plan |
|---|---|---|---|---|---|
| 1 | draft | 17 | 10 | 0.7645 | [data_prep] This step reads the provided train/validation/test CSVs, canonicalises the raw categorical strings, and engi |
| 2 | draft | 35 | 28 | 0.7729 | [data_prep] This step reads the three CSVs, canonicalises column names, and converts the heterogeneous raw encodings (or |
| 3 | draft | 12 | 9 | 0.7714 | [data_prep] This step loads the three raw splits, robustly parses the many mixed string/ordinal columns into meaningful  |
| 6 | synthesis | 2 | 1 | 0.7581 | Overview: The new solution combines native-categorical gradient boosting (LightGBM and CatBoost) with repeated stratifie |
| 7 | draft | 18 | 15 | 0.7759 | [data_prep] **Overview.** This step builds the feature substrate for a route that has not been tried in the three drafts |

## Operators

| operator | count | ok | ok rate | improved | mean gain |
|---|---|---|---|---|---|
| draft | 4 | 2 | 0.50 | 0 | - |
| refine | 30 | 25 | 0.83 | 9 | 0.0008 |
| repair | 11 | 9 | 0.82 | 0 | - |
| retrospect | 33 | 27 | 0.82 | 7 | -0.0034 |
| borrow | 0 | 0 | - | 0 | - |
| synthesis | 1 | 0 | 0.00 | 0 | - |
| promote | 5 | 0 | 0.00 | 0 | - |

## Key events

- [489.5 s] repair_succeeded (node 74ee330765b949cd): repaired node 38ccbe32e45141a9
- [489.6 s] new_global_best (node 74ee330765b949cd): score 0.752217
- [522.1 s] new_global_best (node 39a921cc8def4cf2): score 0.764039
- [862.8 s] new_global_best (node 1ac9ee8d5f7942e5): score 0.76601
- [868.4 s] new_global_best (node 67b4ca256d734f2d): score 0.766502
- [935.5 s] plateau_response (node aa37d737892944d9): retrospect on node 74ee330765b949cd
- [1083.9 s] repair_succeeded (node bf7a47e44d6f4d3b): repaired node 037f58599ffc4cb7
- [1527.6 s] plateau_response (node aa8f6394953e48da): retrospect on node bf7a47e44d6f4d3b
- [1527.6 s] escalated_prompt (node aa8f6394953e48da): escalated requirements for retrospect
- [1674.4 s] new_global_best (node 1be97c34900443ee): score 0.766995
- [1726.4 s] new_global_best (node c016cb0ba99448c1): score 0.771429
- [1919.5 s] plateau_response (node b1ce9f8ffac24c94): retrospect on node bf7a47e44d6f4d3b
- [1919.5 s] escalated_prompt (node b1ce9f8ffac24c94): escalated requirements for retrospect
- [2355.2 s] synthesis (node b1f3c8c022894ca9): synthesis from branches [3, 2, 1]
- [2628.6 s] escalated_prompt (node 1d0d33ccc8624043): escalated requirements for refine
- [2762.0 s] plateau_response (node cc05de5a91bd42f2): retrospect on node bd2fc9edcfab4b6d
- [2762.0 s] escalated_prompt (node cc05de5a91bd42f2): escalated requirements for retrospect
- [2836.6 s] plateau_response (node d270c220571741b5): retrospect on node 1be97c34900443ee
- [2836.6 s] escalated_prompt (node d270c220571741b5): escalated requirements for retrospect
- [2931.5 s] plateau_response (node c75247923701458f): retrospect on node cc05de5a91bd42f2
- [2931.5 s] escalated_prompt (node c75247923701458f): escalated requirements for retrospect
- [3025.2 s] plateau_response (node 281d3defa4e04737): retrospect on node 8a9d880e99564993
- [3025.2 s] escalated_prompt (node 281d3defa4e04737): escalated requirements for retrospect
- [3209.4 s] plateau_response (node c6c2d06099b34431): retrospect on node c75247923701458f
- [3209.4 s] escalated_prompt (node c6c2d06099b34431): escalated requirements for retrospect
- [3226.7 s] plateau_response (node eda8f847bfb44c8a): retrospect on node bd2fc9edcfab4b6d
- [3226.7 s] escalated_prompt (node eda8f847bfb44c8a): escalated requirements for retrospect
- [3341.1 s] plateau_response (node 56d6b7c6fd204474): retrospect on node cc05de5a91bd42f2
- [3341.1 s] escalated_prompt (node 56d6b7c6fd204474): escalated requirements for retrospect
- [3410.5 s] plateau_response (node 08d1df9960694460): retrospect on node eda8f847bfb44c8a
- [3410.5 s] escalated_prompt (node 08d1df9960694460): escalated requirements for retrospect
- [3416.4 s] plateau_response (node e5d0f85892a5481e): retrospect on node d270c220571741b5
- [3416.4 s] escalated_prompt (node e5d0f85892a5481e): escalated requirements for retrospect
- [3746.9 s] escalated_prompt (node 458bb0caa90f435a): escalated requirements for refine
- [3776.4 s] repair_succeeded (node 212c70f0a9db4d86): repaired node 77b549871a8543fc
- [3950.6 s] chain_ended (node 458bb0caa90f435a): chain ended after repeated attempts without progress
- [4015.3 s] plateau_response (node ffeb5ef273da4766): retrospect on node 56d6b7c6fd204474
- [4015.3 s] escalated_prompt (node ffeb5ef273da4766): escalated requirements for retrospect
- [4038.8 s] new_global_best (node 99263c3d7e12416b): score 0.772414
- [4099.9 s] plateau_response (node 8a5dd1d5a7744057): retrospect on node c016cb0ba99448c1
- [4099.9 s] escalated_prompt (node 8a5dd1d5a7744057): escalated requirements for retrospect
- [4135.1 s] plateau_response (node f49918cad2fe42b4): retrospect on node 5b9afa82b8754c14
- [4135.1 s] escalated_prompt (node f49918cad2fe42b4): escalated requirements for retrospect
- [4311.0 s] plateau_response (node 53106e8682844bb3): retrospect on node 56d6b7c6fd204474
- [4311.0 s] escalated_prompt (node 53106e8682844bb3): escalated requirements for retrospect
- [4335.5 s] new_global_best (node 1797a7c4b7e04755): score 0.775862
- [4483.9 s] plateau_response (node 2b3687b1a62f4a85): retrospect on node c016cb0ba99448c1
- [4483.9 s] escalated_prompt (node 2b3687b1a62f4a85): escalated requirements for retrospect
- [4486.0 s] plateau_response (node e4ccd415597349a3): retrospect on node 25c0e138b95346e0
- [4486.0 s] escalated_prompt (node e4ccd415597349a3): escalated requirements for retrospect
- [4912.7 s] plateau_response (node 0157685b770b4607): retrospect on node 25c0e138b95346e0
- [4912.7 s] escalated_prompt (node 0157685b770b4607): escalated requirements for retrospect
- [5091.2 s] escalated_prompt (node cb1009f99fb34fc0): escalated requirements for refine
- [5172.9 s] escalated_prompt (node 902ad06b4b8a4dea): escalated requirements for refine
- [5338.2 s] escalated_prompt (node ff4b7294c5dc4c8e): escalated requirements for refine
- [5345.9 s] plateau_response (node c4d11ef0b9da43a3): retrospect on node 53106e8682844bb3
- [5345.9 s] escalated_prompt (node c4d11ef0b9da43a3): escalated requirements for retrospect
- [5495.9 s] plateau_response (node e7f51c69082e4931): retrospect on node 53106e8682844bb3
- [5495.9 s] escalated_prompt (node e7f51c69082e4931): escalated requirements for retrospect
- [5509.0 s] plateau_response (node c50b7c04a1824696): retrospect on node ff4b7294c5dc4c8e
- [5509.0 s] escalated_prompt (node c50b7c04a1824696): escalated requirements for retrospect
- [5548.9 s] plateau_response (node 33eba713fb3a4cce): retrospect on node 1797a7c4b7e04755
- [5548.9 s] escalated_prompt (node 33eba713fb3a4cce): escalated requirements for retrospect
- [5563.5 s] plateau_response (node 892537f366a34423): retrospect on node 02b415cee70f4464
- [5563.5 s] escalated_prompt (node 892537f366a34423): escalated requirements for retrospect
- [5719.6 s] plateau_response (node f000151ea1544625): retrospect on node a82e99d6a4724f77
- [5719.6 s] escalated_prompt (node f000151ea1544625): escalated requirements for retrospect
- [5765.7 s] plateau_response (node 16f103f3fde4422c): retrospect on node 1797a7c4b7e04755
- [5765.7 s] escalated_prompt (node 16f103f3fde4422c): escalated requirements for retrospect
- [5878.5 s] plateau_response (node 638174a96f5a47b7): retrospect on node 99263c3d7e12416b
- [5878.5 s] escalated_prompt (node 638174a96f5a47b7): escalated requirements for retrospect
- [6115.8 s] plateau_response (node 0b72dc8a54ed4d17): retrospect on node f000151ea1544625
- [6115.8 s] escalated_prompt (node 0b72dc8a54ed4d17): escalated requirements for retrospect
- [6155.0 s] plateau_response (node b8135221e3874014): retrospect on node 16f103f3fde4422c
- [6155.0 s] escalated_prompt (node b8135221e3874014): escalated requirements for retrospect
- [6156.2 s] plateau_response (node 53dcc7a84f9448ea): retrospect on node 99263c3d7e12416b
- [6156.2 s] escalated_prompt (node 53dcc7a84f9448ea): escalated requirements for retrospect
- [6189.0 s] plateau_response (node 3c5c7b547408495f): retrospect on node 33eba713fb3a4cce
- [6189.0 s] escalated_prompt (node 3c5c7b547408495f): escalated requirements for retrospect
- [6287.5 s] plateau_response (node cef876a0edbc43b8): retrospect on node a82e99d6a4724f77
- [6287.5 s] escalated_prompt (node cef876a0edbc43b8): escalated requirements for retrospect
- [6334.6 s] repair_succeeded (node 7b74775663f940bd): repaired node 62b096c240d64042
- [6370.8 s] chain_ended (node 0b72dc8a54ed4d17): chain ended after repeated attempts without progress
- [6405.2 s] plateau_response (node 1ded0de7ff7d4f9f): retrospect on node 638174a96f5a47b7
- [6405.2 s] escalated_prompt (node 1ded0de7ff7d4f9f): escalated requirements for retrospect
- [6483.1 s] repair_succeeded (node 5a28f8883f9a4ebe): repaired node 554480093cf246f1
- [6498.6 s] plateau_response (node 511bd1c75f7942ae): retrospect on node 53dcc7a84f9448ea
- [6498.6 s] escalated_prompt (node 511bd1c75f7942ae): escalated requirements for retrospect
- [6688.0 s] repair_succeeded (node 9f046ad33a614b33): repaired node 2e11609665504901
- [6717.2 s] plateau_response (node 2ea7f0ae291446a3): retrospect on node e4ccd415597349a3
- [6717.2 s] escalated_prompt (node 2ea7f0ae291446a3): escalated requirements for retrospect
- [6767.8 s] plateau_response (node 524cda3632a64a12): retrospect on node 1ded0de7ff7d4f9f
- [6767.8 s] escalated_prompt (node 524cda3632a64a12): escalated requirements for retrospect
- [6891.3 s] repair_succeeded (node 7f8d72bdc8444eba): repaired node 1198be2a2d2e48e8
- [6981.9 s] repair_succeeded (node e0e9727288ed42ab): repaired node 08d1df9960694460
- [7052.4 s] repair_succeeded (node dff8ef928ddf4704): repaired node b1f3c8c022894ca9

## Top solutions

| rank | node | score | branch | kind | artifacts |
|---|---|---|---|---|---|
| 1 | `1797a7c4b7e04755` | 0.7759 | 7 | refine | True |
| 2 | `511bd1c75f7942ae` | 0.7749 | 7 | retrospect | True |
| 3 | `892537f366a34423` | 0.7729 | 2 | retrospect | True |
| 4 | `99263c3d7e12416b` | 0.7724 | 7 | refine | True |
| 5 | `53dcc7a84f9448ea` | 0.7724 | 7 | retrospect | True |
| 6 | `53106e8682844bb3` | 0.7719 | 2 | retrospect | True |
| 7 | `c016cb0ba99448c1` | 0.7714 | 3 | refine | False |
| 8 | `02b415cee70f4464` | 0.7714 | 2 | refine | False |
| 9 | `a82e99d6a4724f77` | 0.7714 | 7 | refine | False |
| 10 | `ff4b7294c5dc4c8e` | 0.7714 | 2 | refine | False |
| 11 | `25c0e138b95346e0` | 0.7709 | 3 | refine | False |
| 12 | `56d6b7c6fd204474` | 0.7704 | 2 | retrospect | False |
| 13 | `2ea7f0ae291446a3` | 0.7675 | 3 | retrospect | False |
| 14 | `1ac9ee8d5f7942e5` | 0.7660 | 3 | refine | False |
| 15 | `e4ccd415597349a3` | 0.7660 | 3 | retrospect | False |
| 16 | `7b74775663f940bd` | 0.7645 | 1 | repair | False |
| 17 | `dff8ef928ddf4704` | 0.7581 | 6 | repair | False |
| 18 | `b1ce9f8ffac24c94` | 0.7542 | 1 | retrospect | False |
| 19 | `5a28f8883f9a4ebe` | 0.7527 | 1 | repair | False |
| 20 | `74ee330765b949cd` | 0.7522 | 1 | repair | False |

## Ensemble

- Available: False; primary size: None; strategy: None

## Final result

- Kind: single; method: single; metric: accuracy
- Validation score: 0.7759 (single best: 0.7759; shared validation samples: 2030)
- Reason: no ensemble beat the single best solution on both validation halves (the ensembles tied with it on the task metric; no second measure for this encoding)
  - rank 1 `1797a7c4b7e04755` weight 1.0000

## Diagnostics

- Nodes per hour: 42.87; median step 204.0 s; median script 85.0 s; slot utilization 0.771
- Selection modes: {'initial': 3, 'adaptive': 161}; after the exploit phase began: {}
- Chain share: 0.0; chains left for an elite node: 0; for synthesis: 0
- Operators: {'draft': 4, 'refine': 30, 'repair': 11, 'retrospect': 33, 'borrow': 0, 'synthesis': 1, 'promote': 5}
- Effective branches (window 10): first half 2.245, second half 2.657
- Smoke runs: {'failed': 11, 'passed': 63, 'none': 5, 'timed_out': 1}; validation files: {'ok': 63}
- Not triggered (elite_pick): 0 steps started after the exploit phase began (progress >= 0.5); none drew elite_pick

## Control

- Controller: adaptive; rules: {'cost_cap': 'enforce'}
- Cost (cap currency CNY): 17.400121; limit 20.0; events: {}

## Failures

- reported_error: 15
- runtime_error: 1
- review_unresolved: 4
- content_error: 1

## Resource usage

- LLM HTTP attempts: 402 (46 failed); prompt tokens 8115133, completion tokens 2321247 (reasoning 1345166); known cost 17.400121 CNY; attempts without usage 18
- Embedding: 87 calls, 62675 tokens, cost 0.0 CNY
- Script runs: 80 (0 timeouts), total 9878.4 s

| agent | calls | prompt tokens | completion tokens | cost |
|---|---|---|---|---|
| desc_cleaner | 1 | 480 | 347 | 0.001868 |
| draft_integrator | 4 | 69579 | 71231 | 0.354503 |
| draft_writer.data_prep | 4 | 24034 | 79495 | 0.342014 |
| draft_writer.model_def | 4 | 43873 | 34462 | 0.181721 |
| draft_writer.train_eval | 5 | 53159 | 83754 | 0.388175 |
| patch_coder | 109 | 2430445 | 480526 | 4.352549 |
| planner.structured | 81 | 1864145 | 398585 | 3.458485 |
| repair_coder | 14 | 259729 | 11420 | 0.305409 |
| result_reader | 72 | 1288049 | 21453 | 1.373861 |
| reviewer | 93 | 1706552 | 608004 | 4.138568 |
| script_coder | 15 | 375088 | 531970 | 2.502968 |
