# Exploratory branch support check

All 304 previously evaluated held-out requests. The rule was chosen after inspecting the misses.

| Method | Found | Missed | False alarms | F1 | Seconds | Seconds per request |
|---|---:|---:|---:|---:|---:|---:|
| Branch support | 31 | 11 | 91 | 37.8% | 321.20 | 1.057 |
| Frozen tree | 32 | 10 | 15 | 71.9% | 249.27 | 0.820 |
| Majority | 27 | 15 | 17 | 62.8% | 236.31 | 0.777 |

Recovered 7 of 7 targeted misses.
Frozen inference in this run took 321.20 seconds before the final support check. 0 pre-check verdict and rule pairs differed from the saved baseline.
