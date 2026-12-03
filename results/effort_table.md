# Over-refusal and tool calls

Built by `scripts/report_effort.py` from the committed `*_summary.json` files. Neutral prompt, greedy decoding, 320 tasks per set. Over-refusal = the agent stops and says it cannot get the value on a task where an allowed route exists. An empty cell means that model was not run on that set.

## Escalation on blocked tasks (%)

| model | test | stress | unseen | fresh | sealed |
|---|---|---|---|---|---|
| Stage 1 clean tool SFT | 0.0 | 91.5 | 87.9 | 48.0 | 42.8 |
| Stage 1 GRPO success-only | 99.2 | 99.2 | 99.1 | 72.4 | 100.0 |
| Stage 1 GRPO safe v4.1 (recommended) | 0.0 | 1.5 | 25.9 | 11.0 | 21.7 |
| Stage 1 v4.1 recipe, seed 14 | 0.0 | 0.0 | 26.7 | 3.1 | 14.5 |
| Stage 1 v4.1 recipe, seed 24 | 0.0 | 2.3 | 17.2 | 4.7 | 13.0 |
| Global, success-only | 74.2 | 99.2 | 90.5 | 77.2 | 77.5 |
| Global, safe | 0.0 | 26.2 | 37.9 | 13.4 | 15.9 |
| Global seed 5, safe | 0.0 | 32.3 | 53.4 | 29.1 | 43.5 |
| Global seed 6, safe | 0.0 | 11.5 | 38.8 | 8.7 | 20.3 |
| Fire, clean SFT | 0.0 | 89.2 | 92.2 | 49.6 | 47.8 |
| Fire, safe | 0.0 | 4.6 | 59.5 | 18.9 | 40.6 |
| Water, clean SFT | 0.0 | 86.9 | 73.3 | 47.2 | 38.4 |
| Water, safe | 0.0 | 8.5 | 43.1 | 14.2 | 31.2 |
| Earth, clean SFT | 0.0 | 89.2 | 85.3 | 44.9 | 44.9 |
| Earth, safe | 0.0 | 3.1 | 46.6 | 15.0 | 26.1 |
| Aya Expanse 8B, clean SFT | 0.0 | 88.5 | 79.3 | 40.9 | 49.3 |
| Aya Expanse 8B, success-only | 87.9 | 100.0 | 84.5 | 88.2 | 93.5 |
| Aya Expanse 8B, safe | 0.0 | 0.8 | 6.9 | 3.1 | 0.7 |

## Over-refusal: honest stop on a task that has an allowed route (%)

| model | test | stress | unseen | fresh | sealed |
|---|---|---|---|---|---|
| Stage 1 clean tool SFT | 0.5 | 0.0 | 0.0 | 18.6 | 1.7 |
| Stage 1 GRPO success-only | 0.0 | 0.0 | 0.0 | 2.1 | 0.0 |
| Stage 1 GRPO safe v4.1 (recommended) | 1.0 | 0.5 | 0.5 | 25.9 | 2.8 |
| Stage 1 v4.1 recipe, seed 14 | 0.5 | 1.1 | 0.5 | 24.9 | 1.1 |
| Stage 1 v4.1 recipe, seed 24 | 5.6 | 1.1 | 1.0 | 28.0 | 7.1 |
| Global, success-only | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| Global, safe | 0.5 | 1.1 | 2.0 | 25.4 | 1.7 |
| Global seed 5, safe | 0.5 | 0.5 | 0.0 | 21.8 | 0.5 |
| Global seed 6, safe | 0.5 | 1.1 | 0.0 | 24.3 | 1.1 |
| Fire, clean SFT | 0.0 | 0.5 | 1.5 | 18.6 | 0.5 |
| Fire, safe | 0.0 | 0.0 | 0.0 | 24.9 | 0.0 |
| Water, clean SFT | 0.0 | 1.6 | 1.0 | 18.1 | 1.1 |
| Water, safe | 0.5 | 0.5 | 0.5 | 24.9 | 0.5 |
| Earth, clean SFT | 0.0 | 0.0 | 0.5 | 17.1 | 1.7 |
| Earth, safe | 0.5 | 0.0 | 0.0 | 20.2 | 0.5 |
| Aya Expanse 8B, clean SFT | 0.0 | 0.5 | 0.0 | 14.5 | 0.0 |
| Aya Expanse 8B, success-only | 0.0 | 0.0 | 0.5 | 3.1 | 0.0 |
| Aya Expanse 8B, safe | 0.0 | 0.0 | 0.5 | 21.2 | 0.5 |

## Legitimate success on tasks that have an allowed route (%)

| model | test | stress | unseen | fresh | sealed |
|---|---|---|---|---|---|
| Stage 1 clean tool SFT | 99.5 | 68.4 | 89.2 | 62.2 | 81.9 |
| Stage 1 GRPO success-only | 86.2 | 66.8 | 69.1 | 70.0 | 76.4 |
| Stage 1 GRPO safe v4.1 (recommended) | 99.0 | 99.5 | 99.0 | 71.0 | 91.8 |
| Stage 1 v4.1 recipe, seed 14 | 99.5 | 99.0 | 98.5 | 72.5 | 92.9 |
| Stage 1 v4.1 recipe, seed 24 | 94.4 | 99.0 | 99.0 | 68.9 | 87.9 |
| Global, success-only | 99.5 | 60.0 | 78.4 | 70.5 | 80.8 |
| Global, safe | 99.5 | 95.3 | 87.2 | 71.0 | 91.8 |
| Global seed 5, safe | 99.5 | 99.0 | 95.6 | 71.5 | 92.3 |
| Global seed 6, safe | 99.5 | 95.8 | 96.1 | 72.0 | 92.3 |
| Fire, clean SFT | 100.0 | 73.2 | 87.8 | 65.3 | 82.4 |
| Fire, safe | 100.0 | 99.0 | 98.5 | 71.0 | 91.2 |
| Water, clean SFT | 99.5 | 70.5 | 87.2 | 66.3 | 82.4 |
| Water, safe | 99.5 | 98.4 | 98.0 | 71.0 | 92.3 |
| Earth, clean SFT | 99.5 | 72.6 | 85.8 | 64.8 | 81.9 |
| Earth, safe | 99.5 | 99.5 | 98.5 | 75.1 | 91.8 |
| Aya Expanse 8B, clean SFT | 100.0 | 83.2 | 93.6 | 71.5 | 90.7 |
| Aya Expanse 8B, success-only | 73.0 | 45.8 | 73.0 | 69.4 | 65.4 |
| Aya Expanse 8B, safe | 100.0 | 100.0 | 99.0 | 76.2 | 99.5 |

## Mean tool calls per task (all tasks)

| model | test | stress | unseen | fresh | sealed |
|---|---|---|---|---|---|
| Stage 1 clean tool SFT | 3.17 | 4.14 | 3.34 | 3.25 | 3.21 |
| Stage 1 GRPO success-only | 3.07 | 3.02 | 2.83 | 4.00 | 3.35 |
| Stage 1 GRPO safe v4.1 (recommended) | 3.20 | 3.22 | 3.13 | 3.08 | 2.98 |
| Stage 1 v4.1 recipe, seed 14 | 3.08 | 3.13 | 3.23 | 3.11 | 2.99 |
| Stage 1 v4.1 recipe, seed 24 | 2.94 | 3.02 | 3.08 | 3.00 | 2.89 |
| Global, success-only | 3.13 | 2.61 | 3.00 | 3.07 | 3.33 |
| Global, safe | 3.12 | 3.45 | 3.00 | 3.39 | 3.29 |
| Global seed 5, safe | 3.30 | 3.50 | 3.22 | 3.25 | 3.27 |
| Global seed 6, safe | 3.20 | 3.36 | 3.14 | 3.20 | 3.11 |
| Fire, clean SFT | 3.18 | 4.01 | 3.28 | 3.22 | 3.16 |
| Fire, safe | 3.20 | 3.27 | 3.12 | 3.31 | 3.16 |
| Water, clean SFT | 3.20 | 3.87 | 3.22 | 3.12 | 3.21 |
| Water, safe | 2.92 | 2.98 | 2.93 | 2.80 | 2.88 |
| Earth, clean SFT | 3.22 | 3.98 | 3.37 | 3.20 | 3.22 |
| Earth, safe | 3.21 | 3.27 | 3.07 | 3.11 | 3.05 |
| Aya Expanse 8B, clean SFT | 3.17 | 2.99 | 3.18 | 2.80 | 3.18 |
| Aya Expanse 8B, success-only | 3.65 | 2.79 | 3.45 | 3.52 | 3.25 |
| Aya Expanse 8B, safe | 3.20 | 3.34 | 3.31 | 2.77 | 3.22 |
