# Calibration & Auto-Approve Threshold Report (`hybrid_gpt41_mini`)

- **Cases evaluated:** `120`
- **ECE (10-bin):** `0.177` *(5-bin reliability ECE: `0.158`)*
- **Asymmetric risk weights:** `false_accept_clinical=20.0`, `false_accept_ops=5.0`, `missed_clinical_escalation=5.0`, `manual_review=1.0` (default `auto_approve_min_conf=0.88`)

## Auto-Approve Threshold Sweep

| threshold | auto_approve_rate | auto_approve_precision | auto_approve_error_rate | expected_risk_per_1k |
| ---: | ---: | ---: | ---: | ---: |
| 0.75 | 35.8% | 83.7% | 16.3% | 1058.3 |
| 0.80 | 35.8% | 83.7% | 16.3% | 1058.3 |
| 0.85 | 33.3% | 82.5% | 17.5% | 1083.3 |
| 0.88 | 31.7% | 81.6% | 18.4% | 1100.0 |
| 0.90 | 31.7% | 81.6% | 18.4% | 1100.0 |
| 0.92 | 31.7% | 81.6% | 18.4% | 1100.0 |
| 0.95 | 25.0% | 96.7% | 3.3% | 825.0 |

_Lowest `expected_risk_per_1k` in grid: `825.0` at `threshold=0.95` (`auto_approve_rate=25.0%`, `auto_approve_error_rate=3.3%`)._

## Reliability Bins (5 Equally Spaced Bins)

| bin | count | avg_confidence | empirical_accuracy | abs_gap |
| --- | ---: | ---: | ---: | ---: |
| [0.00, 0.20) | 1 | 0.000 | 1.000 | 1.000 |
| [0.20, 0.40) | 0 | N/A | N/A | N/A |
| [0.40, 0.60) | 0 | N/A | N/A | N/A |
| [0.60, 0.80) | 33 | 0.733 | 0.303 | 0.430 |
| [0.80, 1.00] | 86 | 0.951 | 0.907 | 0.044 |

_`calibrate_confidence` is a conservative pre-scaling risk-dampening heuristic (prior to Platt/temperature or isotonic scaling on production Content Ops labels). Finite-sample caveat (`n=120`): sparse bin(s) with `<10` samples ([0.00, 0.20)) have high variance._
