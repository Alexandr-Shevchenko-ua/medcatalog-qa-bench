# Calibration & Auto-Approve Threshold Report (`hybrid_claude_haiku`)

- **Cases evaluated:** `120`
- **ECE (10-bin):** `0.144` *(5-bin reliability ECE: `0.144`)*
- **Asymmetric risk weights:** `false_accept_clinical=20.0`, `false_accept_ops=5.0`, `missed_clinical_escalation=5.0`, `manual_review=1.0` (default `auto_approve_min_conf=0.88`)

## Auto-Approve Threshold Sweep

| threshold | auto_approve_rate | auto_approve_precision | auto_approve_error_rate | expected_risk_per_1k |
| ---: | ---: | ---: | ---: | ---: |
| 0.75 | 34.2% | 100.0% | 0.0% | 1125.0 |
| 0.80 | 34.2% | 100.0% | 0.0% | 1125.0 |
| 0.85 | 33.3% | 100.0% | 0.0% | 1133.3 |
| 0.88 | 32.5% | 100.0% | 0.0% | 1141.7 |
| 0.90 | 29.2% | 100.0% | 0.0% | 1175.0 |
| 0.92 | 25.8% | 100.0% | 0.0% | 1208.3 |
| 0.95 | 25.0% | 100.0% | 0.0% | 1216.7 |

_Lowest `expected_risk_per_1k` in grid: `1125.0` at `threshold=0.75` (`auto_approve_rate=34.2%`, `auto_approve_error_rate=0.0%`). Zero auto-approve error (`0.0%`) holds for all `threshold >= 0.75`._

## Reliability Bins (5 Equally Spaced Bins)

| bin | count | avg_confidence | empirical_accuracy | abs_gap |
| --- | ---: | ---: | ---: | ---: |
| [0.00, 0.20) | 27 | 0.114 | 0.481 | 0.367 |
| [0.20, 0.40) | 3 | 0.348 | 0.000 | 0.348 |
| [0.40, 0.60) | 0 | N/A | N/A | N/A |
| [0.60, 0.80) | 12 | 0.736 | 1.000 | 0.264 |
| [0.80, 1.00] | 78 | 0.947 | 0.987 | 0.041 |

_`calibrate_confidence` is a conservative pre-scaling risk-dampening heuristic (prior to Platt/temperature or isotonic scaling on production Content Ops labels). Finite-sample caveat (`n=120`): sparse bin(s) with `<10` samples ([0.20, 0.40)) have high variance._
