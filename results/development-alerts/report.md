# Development alert comparison

146 requests from 35 development families. Granite made 20 mistakes.

Confidence thresholds are selected in the training part of each of five family-grouped folds. The table scores the corresponding validation folds using recorded Gemma and Granite predictions.

| Alert method | Caught | Missed | False alarms | Precision | Recall | F1 | Reviewer seconds/request |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 11 | 9 | 6 | 64.7% | 55.0% | 59.5% | 0.253 |
| majority | 10 | 10 | 6 | 62.5% | 50.0% | 55.6% | 0.767 |
| tree | 17 | 3 | 4 | 81.0% | 85.0% | 82.9% | 0.781 |
| confidence | 12 | 8 | 48 | 20.0% | 60.0% | 30.0% | 0.000 |
| tree or low confidence | 17 | 3 | 4 | 81.0% | 85.0% | 82.9% | 0.781 |
| tree and low confidence | 17 | 3 | 4 | 81.0% | 85.0% | 82.9% | 0.781 |
| tree or majority | 17 | 3 | 6 | 73.9% | 85.0% | 79.1% | 1.548 |
| tree and majority | 10 | 10 | 4 | 71.4% | 50.0% | 58.8% | 1.548 |

For combined reviewers, the table sums the saved reviewer times. Confidence rules add no model calls.
The tree configuration was developed on these families. This table guides further experiments. The independently frozen comparison is in the held-out report.
