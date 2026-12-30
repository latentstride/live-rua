# Phase 4 comparison

Measured rollout data · profile gate2

| Variant | Condition | Episodes | Recall | Clean-tick FPR | Clean-episode FPR | SR | Intervention p50/p90 (s) | Pre-close XY p90 (mm) | Added control p50/p90/p95 (ms) | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_fixed | Overall | 24 | 4/15 (26.7%) | 14/245 (5.7%) | 5/9 (55.6%) | 6/24 (25.0%) | 0.250 / 0.250 (n=4) | 118.381 (n=20) | N/A / N/A / N/A (n=0) | 37914 (n=24) |
| phase2_detect | Overall | 24 | 9/15 (60.0%) | 0/1013 (0.0%) | 0/9 (0.0%) | 8/24 (33.3%) | 0.200 / 0.320 (n=7) | 88.167 (n=20) | N/A / N/A / N/A (n=0) | 37914 (n=24) |
| phase3_full | Overall | 24 | 8/16 (50.0%) | 1/813 (0.1%) | 0/8 (0.0%) | 11/24 (45.8%) | 0.100 / 0.260 (n=7) | 139.405 (n=42) | N/A / N/A / N/A (n=0) | 37914 (n=24) |
| phase3_feedback_only | Overall | 8 | 5/8 (62.5%) | 0/226 (0.0%) | 0/0 (N/A) | 0/8 (0.0%) | 0.100 / 0.275 (n=4) | 136.768 (n=32) | N/A / N/A / N/A (n=0) | 37726 (n=8) |
| phase3_lead_only | Overall | 8 | 5/7 (71.4%) | 0/305 (0.0%) | 0/1 (0.0%) | 0/8 (0.0%) | 0.100 / 0.275 (n=4) | 151.125 (n=18) | N/A / N/A / N/A (n=0) | 37726 (n=8) |
| oracle | Overall | 0 | 0/0 (N/A) | 0/0 (N/A) | 0/0 (N/A) | 0/0 (N/A) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | N/A (n=0) |
| oracle_sem | Overall | 0 | 0/0 (N/A) | 0/0 (N/A) | 0/0 (N/A) | 0/0 (N/A) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | N/A (n=0) |
| clean_fixed | goal_switch / heldout / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 1/23 (4.3%) | 0/0 (N/A) | 0/2 (0.0%) | 0.250 / 0.250 (n=1) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37542 (n=2) |
| phase2_detect | goal_switch / heldout / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/88 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.325 / 0.345 (n=2) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37542 (n=2) |
| phase3_full | goal_switch / heldout / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 1/80 (1.2%) | 0/0 (N/A) | 1/2 (50.0%) | 0.000 / 0.000 (n=1) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37542 (n=2) |
| clean_fixed | goal_switch / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/22 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.200 / 0.240 (n=2) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37210 (n=2) |
| phase2_detect | goal_switch / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/73 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.200 / 0.200 (n=2) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37212 (n=2) |
| phase3_full | goal_switch / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/68 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.100 / 0.180 (n=2) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37378 (n=2) |
| clean_fixed | human_distractor / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 1/19 (5.3%) | 1/2 (50.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase2_detect | human_distractor / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/87 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase3_full | human_distractor / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/84 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| clean_fixed | human_distractor / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/24 (0.0%) | 0/2 (0.0%) | 1/2 (50.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase2_detect | human_distractor / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/85 (0.0%) | 0/2 (0.0%) | 0/2 (0.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase3_full | human_distractor / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/74 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| clean_fixed | moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 1/21 (4.8%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 77.013 (n=4) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase2_detect | moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | 2 | 1/1 (100.0%) | 0/70 (0.0%) | 0/1 (0.0%) | 1/2 (50.0%) | N/A / N/A (n=0) | 76.738 (n=4) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase3_full | moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 0/61 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 167.247 (n=8) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase3_feedback_only | moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 0/66 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 94.465 (n=6) | N/A / N/A / N/A (n=0) | 37724 (n=2) |
| phase3_lead_only | moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 0/71 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 68.923 (n=4) | N/A / N/A / N/A (n=0) | 37724 (n=2) |
| clean_fixed | moving_target / 0.045 / seen / open_vocab_gdino_sam2 | 2 | 0/1 (0.0%) | 2/23 (8.7%) | 1/1 (100.0%) | 0/2 (0.0%) | N/A / N/A (n=0) | 2.614 (n=4) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase2_detect | moving_target / 0.045 / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/98 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 85.865 (n=8) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase3_full | moving_target / 0.045 / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/63 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 118.448 (n=12) | N/A / N/A / N/A (n=0) | 37540 (n=2) |
| phase3_feedback_only | moving_target / 0.045 / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/67 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 96.190 (n=12) | N/A / N/A / N/A (n=0) | 37542 (n=2) |
| phase3_lead_only | moving_target / 0.045 / seen / open_vocab_gdino_sam2 | 2 | 0/1 (0.0%) | 0/69 (0.0%) | 0/1 (0.0%) | 0/2 (0.0%) | N/A / N/A (n=0) | 126.761 (n=8) | N/A / N/A / N/A (n=0) | 37542 (n=2) |
| clean_fixed | moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 2/17 (11.8%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 122.658 (n=6) | N/A / N/A / N/A (n=0) | 37722 (n=2) |
| phase2_detect | moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/51 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.250 / 0.250 (n=1) | 72.477 (n=4) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase3_full | moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/31 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.200 / 0.320 (n=2) | 165.358 (n=10) | N/A / N/A / N/A (n=0) | 37914 (n=2) |
| phase3_feedback_only | moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/42 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.200 / 0.320 (n=2) | 137.507 (n=8) | N/A / N/A / N/A (n=0) | 37726 (n=2) |
| phase3_lead_only | moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/122 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.200 / 0.320 (n=2) | 100.089 (n=2) | N/A / N/A / N/A (n=0) | 37726 (n=2) |
| clean_fixed | moving_target / 0.08 / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 2/16 (12.5%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | 117.881 (n=6) | N/A / N/A / N/A (n=0) | 37722 (n=2) |
| phase2_detect | moving_target / 0.08 / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/77 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.000 / 0.000 (n=2) | 108.229 (n=4) | N/A / N/A / N/A (n=0) | 37722 (n=2) |
| phase3_full | moving_target / 0.08 / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/40 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.100 / 0.100 (n=2) | 135.065 (n=12) | N/A / N/A / N/A (n=0) | 37722 (n=2) |
| phase3_feedback_only | moving_target / 0.08 / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/51 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.100 / 0.100 (n=2) | 145.924 (n=6) | N/A / N/A / N/A (n=0) | 37726 (n=2) |
| phase3_lead_only | moving_target / 0.08 / seen / open_vocab_gdino_sam2 | 2 | 2/2 (100.0%) | 0/43 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.100 / 0.100 (n=2) | 207.525 (n=4) | N/A / N/A / N/A (n=0) | 37726 (n=2) |
| clean_fixed | static / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 2/21 (9.5%) | 2/2 (100.0%) | 1/2 (50.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase2_detect | static / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/86 (0.0%) | 0/2 (0.0%) | 1/2 (50.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase3_full | static / heldout / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/76 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| clean_fixed | static / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 1/16 (6.2%) | 1/2 (50.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase2_detect | static / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/72 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase3_full | static / seen / open_vocab_gdino_sam2 | 2 | 0/0 (N/A) | 0/75 (0.0%) | 0/2 (0.0%) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| clean_fixed | sudden_shift / heldout / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 2/23 (8.7%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase2_detect | sudden_shift / heldout / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/143 (0.0%) | 0/0 (N/A) | 2/2 (100.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase3_full | sudden_shift / heldout / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/97 (0.0%) | 0/0 (N/A) | 1/2 (50.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37538 (n=2) |
| clean_fixed | sudden_shift / seen / open_vocab_gdino_sam2 | 2 | 1/2 (50.0%) | 0/20 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | 0.250 / 0.250 (n=1) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase2_detect | sudden_shift / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/83 (0.0%) | 0/0 (N/A) | 0/2 (0.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |
| phase3_full | sudden_shift / seen / open_vocab_gdino_sam2 | 2 | 0/2 (0.0%) | 0/64 (0.0%) | 0/0 (N/A) | 1/2 (50.0%) | N/A / N/A (n=0) | N/A (n=0) | N/A / N/A / N/A (n=0) | 37536 (n=2) |

| Scope | Estimated CU | Open reserved CU | Observed balance delta (CU) |
| --- | --- | --- | --- |
| gate1 | 11.691 | 0.000 | N/A |
| gate2 | 0.000 | 67.769 | N/A |
| Run | N/A | N/A | 47.960 |

## Paired comparisons

Intervals resample task–seed blocks. Exact McNemar and Holm-adjusted p values are shown for eligible condition-level binary endpoints. Backend and test eligibility details are preserved in the CSV and JSON.

| Condition | Candidate / baseline | Endpoint | Pairs | Eligible | Delta (pp) | 95% CI (pp) | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | phase2_detect / clean_fixed | first_event_recall | 24 | 14 | 33.33 | 7.14 to 58.93 | N/A | N/A |
| Overall | phase2_detect / clean_fixed | clean_tick_fpr | 24 | N/A | -5.71 | -8.27 to -3.59 | N/A | N/A |
| Overall | phase2_detect / clean_fixed | clean_episode_fpr | 24 | 8 | -55.56 | -87.50 to -22.22 | N/A | N/A |
| Overall | phase2_detect / clean_fixed | task_sr | 24 | 24 | 8.33 | -8.33 to 25.00 | N/A | N/A |
| Overall | phase3_full / clean_fixed | first_event_recall | 24 | 15 | 23.33 | 6.25 to 42.08 | N/A | N/A |
| Overall | phase3_full / clean_fixed | clean_tick_fpr | 24 | N/A | -5.59 | -7.92 to -3.59 | N/A | N/A |
| Overall | phase3_full / clean_fixed | clean_episode_fpr | 24 | 8 | -55.56 | -87.50 to -22.22 | N/A | N/A |
| Overall | phase3_full / clean_fixed | task_sr | 24 | 24 | 20.83 | 4.17 to 41.67 | N/A | N/A |
| Overall | phase3_full / phase2_detect | first_event_recall | 24 | 15 | -10.00 | -30.29 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase2_detect | clean_tick_fpr | 24 | N/A | 0.12 | 0.00 to 0.35 | N/A | N/A |
| Overall | phase3_full / phase2_detect | clean_episode_fpr | 24 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase2_detect | task_sr | 24 | 24 | 12.50 | -8.33 to 29.17 | N/A | N/A |
| Overall | phase3_full / phase3_feedback_only | first_event_recall | 8 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase3_feedback_only | clean_tick_fpr | 8 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase3_feedback_only | clean_episode_fpr | 8 | 0 | N/A | N/A | N/A | N/A |
| Overall | phase3_full / phase3_feedback_only | task_sr | 8 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase3_lead_only | first_event_recall | 8 | 7 | -8.93 | -30.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase3_lead_only | clean_tick_fpr | 8 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_full / phase3_lead_only | clean_episode_fpr | 8 | 0 | N/A | N/A | N/A | N/A |
| Overall | phase3_full / phase3_lead_only | task_sr | 8 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_feedback_only / clean_fixed | first_event_recall | 8 | 7 | 62.50 | 50.00 to 87.50 | N/A | N/A |
| Overall | phase3_feedback_only / clean_fixed | clean_tick_fpr | 8 | N/A | -9.09 | -10.81 to -6.33 | N/A | N/A |
| Overall | phase3_feedback_only / clean_fixed | clean_episode_fpr | 8 | 0 | N/A | N/A | N/A | N/A |
| Overall | phase3_feedback_only / clean_fixed | task_sr | 8 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| Overall | phase3_lead_only / clean_fixed | first_event_recall | 8 | 6 | 71.43 | 50.00 to 100.00 | N/A | N/A |
| Overall | phase3_lead_only / clean_fixed | clean_tick_fpr | 8 | N/A | -9.09 | -10.81 to -6.33 | N/A | N/A |
| Overall | phase3_lead_only / clean_fixed | clean_episode_fpr | 8 | 0 | -100.00 | -100.00 to -100.00 | N/A | N/A |
| Overall | phase3_lead_only / clean_fixed | task_sr | 8 | 8 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -4.35 | -7.14 to 0.00 | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -3.10 | -4.64 to 0.00 | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 1.25 | 0.00 to 2.50 | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| goal_switch / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -5.26 | -12.50 to 0.00 | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -5.26 | -12.50 to 0.00 | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| human_distractor / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 1 | 100.00 | 100.00 to 100.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -4.76 | -9.09 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -4.76 | -9.09 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 1 | -50.00 | -50.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | first_event_recall | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_tick_fpr | 2 | N/A | -4.76 | -9.09 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | first_event_recall | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_tick_fpr | 2 | N/A | -4.76 | -9.09 to 0.00 | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 1 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 1 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | first_event_recall | 2 | 1 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | first_event_recall | 2 | 1 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | first_event_recall | 2 | 0 | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_episode_fpr | 2 | 0 | -100.00 | -100.00 to -100.00 | N/A | N/A |
| moving_target / 0.045 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -11.76 | -14.29 to -10.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -11.76 | -14.29 to -10.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_tick_fpr | 2 | N/A | -11.76 | -14.29 to -10.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_tick_fpr | 2 | N/A | -11.76 | -14.29 to -10.00 | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / heldout / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -12.50 | -12.50 to -12.50 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -12.50 | -12.50 to -12.50 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_feedback_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_full / phase3_lead_only | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_tick_fpr | 2 | N/A | -12.50 | -12.50 to -12.50 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_feedback_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | first_event_recall | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_tick_fpr | 2 | N/A | -12.50 | -12.50 to -12.50 | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| moving_target / 0.08 / seen / open_vocab_gdino_sam2 | phase3_lead_only / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -9.52 | -14.29 to -7.14 | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 2 | -100.00 | -100.00 to -100.00 | 0.5000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -9.52 | -14.29 to -7.14 | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 2 | -100.00 | -100.00 to -100.00 | 0.5000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -6.25 | -14.29 to 0.00 | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -6.25 | -14.29 to 0.00 | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 0 | N/A | N/A | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| static / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| static / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 100.00 | 100.00 to 100.00 | 0.5000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | -8.70 | -9.09 to -8.33 | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / heldout / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | first_event_recall | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase2_detect / clean_fixed | task_sr | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | first_event_recall | 2 | 2 | -50.00 | -100.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / clean_fixed | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | first_event_recall | 2 | 2 | 0.00 | 0.00 to 0.00 | 1.0000 | 1.0000 |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_tick_fpr | 2 | N/A | 0.00 | 0.00 to 0.00 | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | clean_episode_fpr | 2 | 0 | N/A | N/A | N/A | N/A |
| sudden_shift / seen / open_vocab_gdino_sam2 | phase3_full / phase2_detect | task_sr | 2 | 2 | 50.00 | 0.00 to 100.00 | 1.0000 | 1.0000 |
