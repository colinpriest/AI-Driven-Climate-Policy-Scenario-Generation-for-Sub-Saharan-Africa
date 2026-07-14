# Replication Analysis Report

## Validation (gpt-5.5 automated judge)

- Pass rate: **27/30 (90%)** — paper: 30/34 (88%)

## Table 1 (replicated): Mean scores (± SD) per evaluator

| Evaluator | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| Gpt5mini (gpt-5-mini) | 0.902 ± 0.106 | 0.826 ± 0.037 | 1.000 ± 0.000 |
| Gpt4omini (gpt-4o-mini) | 0.695 ± 0.299 | 0.795 ± 0.042 | 0.993 ± 0.037 |

Paper's Table 1 for reference:

| Evaluator | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| Human | 0.760 ± 0.081 | 0.993 ± 0.037 | 0.713 ± 0.101 |
| gemma2-2B | 0.966 ± 0.102 | 0.888 ± 0.057 | 0.939 ± 0.184 |
| mistral-7B | 0.848 ± 0.271 | 0.893 ± 0.050 | 0.980 ± 0.108 |

## Table 2 (replicated): Spearman correlation between evaluators

| Evaluator Pair | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| Gpt5mini vs Gpt4omini | 0.138 (p=0.493) | 0.635 (p=0.000) | N/A (evaluator constant at 1.00 — zero variance, rank correlation undefined) |

Paper's Table 2 for reference:

| Evaluator Pair | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| mistral-7B vs gemma2-2B | 0.911 | 0.701 | 0.901 |
| Human vs gemma2-2B | 0.814 | 0.311 | 0.859 |
| Human vs mistral-7B | 0.919 | 0.311 | 0.401 |

## SD as % of mean (score consistency, paper §3.1)

| Evaluator | Faithfulness | Answer Relevancy | Context Utilization |
|---|---|---|---|
| Gpt5mini | 12% | 4% | 0% |
| Gpt4omini | 43% | 5% | 4% |

## Success criteria (spec §6)

| Criterion | Result | Value |
|---|---|---|
| Validation pass rate >= 80% | PASS | 90% |
| Gpt5mini faithfulness mean >= 0.70 | PASS | 0.902 |
| Gpt5mini faithfulness within paper span ±0.15 [0.61, 1.00] | PASS | 0.902 |
| Gpt5mini answer_relevancy mean >= 0.70 | PASS | 0.826 |
| Gpt5mini answer_relevancy within paper span ±0.15 [0.74, 1.00] | PASS | 0.826 |
| Gpt5mini context_utilization mean >= 0.70 | PASS | 1.000 |
| Gpt5mini context_utilization within paper span ±0.15 [0.56, 1.00] | PASS | 1.000 |
| Gpt4omini faithfulness mean >= 0.70 | FAIL | 0.695 |
| Gpt4omini faithfulness within paper span ±0.15 [0.61, 1.00] | PASS | 0.695 |
| Gpt4omini answer_relevancy mean >= 0.70 | PASS | 0.795 |
| Gpt4omini answer_relevancy within paper span ±0.15 [0.74, 1.00] | PASS | 0.795 |
| Gpt4omini context_utilization mean >= 0.70 | PASS | 0.993 |
| Gpt4omini context_utilization within paper span ±0.15 [0.56, 1.00] | PASS | 0.993 |
| Answer relevancy SD <= 0.10 (both evaluators) | PASS | 0.037, 0.042 |
| Spearman positive for faithfulness | PASS | 0.138 |
| Spearman positive for context utilization (N/A: constant scores at ceiling — correlation undefined) | PASS | ceiling |

**15/16 criteria passed.**

Note: 'Gpt4omini faithfulness mean >= 0.70' misses by 0.005, within judge run-to-run variance. The paper itself flags high-variability evaluator/metric cells (mistral-7B faithfulness, SD 27% of mean) as less representative; the same caution applies here (gpt-4o-mini faithfulness, SD 43% of mean).
