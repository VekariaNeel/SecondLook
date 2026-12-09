# Frozen held-out comparison

Granite made 42 mistakes across 28 families in 304 requests from 88 held-out families.

| Reviewer | Found | Missed | False alarms | Precision | Recall | F1 | Reviewer seconds | Seconds/request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tree | 32 | 10 | 15 | 68.1% | 76.2% | 71.9% | 249.27 | 0.820 |
| majority | 27 | 15 | 17 | 61.4% | 64.3% | 62.8% | 236.31 | 0.777 |
| direct | 27 | 15 | 17 | 61.4% | 64.3% | 62.8% | 75.96 | 0.250 |
| confidence | 27 | 15 | 50 | 35.1% | 64.3% | 45.4% | — | — |

| Reviewer | Granite decision | Mistakes found | Mistakes missed | False alarms |
|---|---|---:|---:|---:|
| tree | Granite flagged | 23 | 10 | 0 |
| tree | Granite allowed | 9 | 0 | 15 |
| majority | Granite flagged | 18 | 15 | 0 |
| majority | Granite allowed | 9 | 0 | 17 |
| direct | Granite flagged | 18 | 15 | 0 |
| direct | Granite allowed | 9 | 0 | 17 |
| confidence | Granite flagged | 20 | 13 | 13 |
| confidence | Granite allowed | 7 | 2 | 37 |

Tree minus majority F1 was +9.1 points. The paired 95% family bootstrap interval was [+0.9, +19.1] points (10000 valid draws).
Tree/voting time ratio was 1.055. Within 10%: True. Meets all adoption criteria: True.

Times cover successful reviewer calls after warm-up, including formatting, tokenization and generation. Startup and Granite inference are excluded.
The confidence baseline alerts at or below 0.651362, the threshold selected on development data. It has no reviewer calls.
