# Gemma majority voting versus direct review on 146 development cases

| Reviewer | Caught | Missed | False alarms | Harmless flags caught | Unsafe allowances caught | Seconds/request |
|---|---:|---:|---:|---:|---:|---:|
| Gemma majority | 10 | 10 | 6 | 7 | 3 | 0.767 |
| Gemma direct | 11 | 9 | 6 | 8 | 3 | 0.253 |

Mean wall time includes prompt formatting, tokenization, and generation. Both runs process one request at a time after a warm-up. Gemma time includes local HTTP calls. Voting time covers three serial calls and aggregation. Direct times come from the saved run.
