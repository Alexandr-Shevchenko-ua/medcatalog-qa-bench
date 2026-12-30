# Calibration & Auto-Approve Threshold Report (`deterministic_baseline`)

- **Cases evaluated:** `120`
- **ECE (10-bin):** `0.256` *(5-bin reliability ECE: `0.239`)*
- **Asymmetric risk weights:** `false_accept_clinical=20.0`, `false_accept_ops=5.0`, `missed_clinical_escalation=5.0`, `manual_review=1.0` (default `auto_approve_min_conf=0.88`)

## Auto-Approve Threshold Sweep

| threshold | auto_approve_rate | auto_approve_precision | auto_approve_error_rate | expected_risk_per_1k |
| ---: | ---: | ---: | ---: | ---: |
| 0.75 | 53.3% | 62.5% | 37.5% | 3466.7 |
| 0.80 | 33.3% | 100.0% | 0.0% | 1200.0 |
| 0.85 | 26.7% | 100.0% | 0.0% | 1266.7 |
| 0.88 | 26.7% | 100.0% | 0.0% | 1266.7 |
| 0.90 | 26.7% | 100.0% | 0.0% | 1266.7 |
| 0.92 | 26.7% | 100.0% | 0.0% | 1266.7 |
| 0.95 | 26.7% | 100.0% | 0.0% | 1266.7 |

_Lowest `expected_risk_per_1k` in grid: `1200.0` at `threshold=0.80` (`auto_approve_rate=33.3%`, `auto_approve_error_rate=0.0%`). Zero auto-approve error (`0.0%`) holds for all `threshold >= 0.80`._

## Reliability Bins (5 Equally Spaced Bins)

| bin | count | avg_confidence | empirical_accuracy | abs_gap |
| --- | ---: | ---: | ---: | ---: |
| [0.00, 0.20) | 0 | N/A | N/A | N/A |
| [0.20, 0.40) | 3 | 0.348 | 0.667 | 0.318 |
| [0.40, 0.60) | 12 | 0.518 | 1.000 | 0.482 |
| [0.60, 0.80) | 28 | 0.763 | 0.143 | 0.621 |
| [0.80, 1.00] | 77 | 0.941 | 1.000 | 0.059 |

_`calibrate_confidence` is a conservative pre-scaling risk-dampening heuristic (prior to Platt/temperature or isotonic scaling on production Content Ops labels). Finite-sample caveat (`n=120`): sparse bin(s) with `<10` samples ([0.20, 0.40)) have high variance._
