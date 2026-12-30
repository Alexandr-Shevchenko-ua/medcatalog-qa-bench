## Evaluation Comparison

| Run | Provider / Model | Cases | Block R@k | Match F1 | Abstain Acc | Conflict F1 | Clin Recall | Class Acc | ECE | Auto-Appr | AA Err | Risk/1k | p50/p95 ms | USD/1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deterministic_baseline | deterministic/rules+duckdb+rapidfuzz | 120 | 1.000 | 0.995 | 1.000 | 0.750 | 0.467 | 1.000 | 0.256 | 26.7% | 0.0% | 1266.7 | 6.6/10.4 | $0.000 |
| hybrid_claude_haiku | anthropic/claude-haiku-4-5-20251001 | 120 | 1.000 | 0.918 | 1.000 | 0.846 | 0.533 | 0.983 | 0.144 | 32.5% | 0.0% | 1141.7 | 2805.1/3713.5 | $1.947 |
| hybrid_gpt41_mini | openai/gpt-4.1-mini | 120 | 1.000 | 0.877 | 1.000 | 0.776 | 0.967 | 0.867 | 0.177 | 31.7% | 18.4% | 1100.0 | 2702.1/4576.6 | $0.538 |

## Failure Slices Breakdown

| Run | Slice | Count | Match Acc | Conflict Acc | Route Acc | Exact Acc |
| --- | --- | --- | --- | --- | --- | --- |
| deterministic_baseline | clean_match | 25 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | messy_alias_missing_cat | 20 | 0.950 | 1.000 | 0.350 | 0.350 |
| deterministic_baseline | narrative_latex_conflict | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| deterministic_baseline | narrative_single_use_conflict | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| deterministic_baseline | narrative_uom_conflict | 8 | 1.000 | 0.000 | 1.000 | 0.000 |
| deterministic_baseline | out_of_catalog_no_match | 15 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | specialty_mismatch | 18 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | structured_latex_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | structured_rx_otc_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | structured_single_use_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| deterministic_baseline | structured_uom_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_claude_haiku | clean_match | 25 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_claude_haiku | messy_alias_missing_cat | 20 | 1.000 | 1.000 | 0.700 | 0.700 |
| hybrid_claude_haiku | narrative_latex_conflict | 8 | 0.125 | 0.125 | 0.125 | 0.125 |
| hybrid_claude_haiku | narrative_single_use_conflict | 8 | 0.125 | 0.125 | 0.125 | 0.125 |
| hybrid_claude_haiku | narrative_uom_conflict | 8 | 0.750 | 0.750 | 1.000 | 0.750 |
| hybrid_claude_haiku | out_of_catalog_no_match | 15 | 1.000 | 1.000 | 1.000 | 0.933 |
| hybrid_claude_haiku | specialty_mismatch | 18 | 1.000 | 1.000 | 1.000 | 0.944 |
| hybrid_claude_haiku | structured_latex_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_claude_haiku | structured_rx_otc_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_claude_haiku | structured_single_use_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_claude_haiku | structured_uom_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | clean_match | 25 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | messy_alias_missing_cat | 20 | 0.600 | 1.000 | 0.300 | 0.300 |
| hybrid_gpt41_mini | narrative_latex_conflict | 8 | 1.000 | 0.875 | 0.875 | 0.875 |
| hybrid_gpt41_mini | narrative_single_use_conflict | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | narrative_uom_conflict | 8 | 1.000 | 0.250 | 0.250 | 0.250 |
| hybrid_gpt41_mini | out_of_catalog_no_match | 15 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | specialty_mismatch | 18 | 0.167 | 0.167 | 1.000 | 0.111 |
| hybrid_gpt41_mini | structured_latex_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | structured_rx_otc_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | structured_single_use_conflict | 5 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_gpt41_mini | structured_uom_conflict | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
