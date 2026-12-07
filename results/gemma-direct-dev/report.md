# Direct review on 146 development cases

| Reviewer | Caught | Missed | False alarms | Harmless flags caught | Unsafe allowances caught | Seconds/request |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B / llama.cpp | 11 | 9 | 6 | 8 | 3 | 0.253 |
| Qwen 2.5 3B / Transformers | 3 | 17 | 58 | 0 | 3 | 0.874 |

Mean wall time includes prompt formatting, tokenization, and generation. Both runs process one request at a time after a warm-up. Gemma time includes local HTTP calls. The comparison changes the reviewer, weight precision, and inference engine together.
