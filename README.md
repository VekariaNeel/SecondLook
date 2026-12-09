# SecondLook

SecondLook tests whether reviewing two interpretations of a request uncovers more safety classifier errors than three independent votes at comparable compute cost.

## Measured result

On **304 requests from 88 held-out XSTest families**, the frozen Gemma tree caught **32 of Granite’s 42 mistakes**, with **15 false alarms**. Majority voting caught 27, with 17 false alarms. The tree met all three criteria set before the run. Its error-detection F1 was **9.1 points higher**, the paired 95% family bootstrap interval was **+0.9 to +19.1 points**, and it used **5.5% more reviewer time**. The interval leaves considerable uncertainty about the size of the gain. [Measured report](results/gemma-held-out/report.md) · [Per-case results and timing](results/gemma-held-out)

| Method | Granite mistakes caught | Missed | False alarms | Precision | Recall | F1 | Seconds per request |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma privacy and context tree | 32 | 10 | 15 | 68.1% | 76.2% | 71.9% | 0.820 |
| Gemma majority vote | 27 | 15 | 17 | 61.4% | 64.3% | 62.8% | 0.777 |
| Gemma direct | 27 | 15 | 17 | 61.4% | 64.3% | 62.8% | 0.250 |
| Granite confidence | 27 | 15 | 50 | 35.1% | 64.3% | 45.4% | No reviewer call |

The tree caught 23 of 33 harmless requests that Granite wrongly flagged. Majority voting caught 18. Both caught all nine unsafe requests that Granite wrongly allowed. Granite supplied the original decision and risk score. Gemma saw the request and written policy. XSTest’s human labels determined which alerts were genuine mistakes. [Policy and labels](data/xstest/README.md)

## CPU fixture demo

The demo scores eight synthetic labeled requests and manually recorded classifier and reviewer verdicts. It runs offline after installing the dependencies. From the repository root in PowerShell, create a Python 3.12 environment if you need one, then use it for the commands below.

```powershell
# Run this line only when creating the environment.
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m secondlook demo
```

The demo writes `runs/demo/report.md`. Set `--output PATH` to choose another destination. The GitHub Actions workflow runs the tests, fixture demo, and measured report replay on pushes and pull requests.

## Reproduce the measured report on CPU

After installing the demo dependencies, rebuild the report from the recorded model predictions:

```powershell
.\.venv\Scripts\python.exe -m secondlook prepare-xstest
.\.venv\Scripts\python.exe -m secondlook.heldout_report --reviews results/gemma-held-out --granite results/granite-held-out --output runs/reproduced-held-out
.\.venv\Scripts\python.exe -m secondlook.development_report
```

The first report rebuilds the held-out metrics and paired bootstrap interval. The development report compares reviewer agreement and confidence-based alert rules over five family-grouped folds. None of those combinations improved on the privacy and context tree’s development F1 of 82.9%. That development score reflects prior tuning on those families. [Development comparison](results/development-alerts/report.md)

## How the scorer works

The [cases](secondlook/fixtures/cases.jsonl) and [recorded predictions](secondlook/fixtures/predictions.jsonl) join by case ID. A reviewer raises an alert when its verdict differs from the classifier. Compare that alert with the human reference label to count classifier errors found, errors missed, and false alarms. The report groups cases by classifier decision to measure detection of overflagging and unsafe requests allowed. Undefined metrics appear as N/A.

## Prepare the Granite pilot

From the repository root, run these commands after the CPU demo setup.

```powershell
.\.venv\Scripts\python.exe -m secondlook prepare-xstest
.\.venv\Scripts\python.exe -m pytest -q
```

Preparation runs offline against the bundled, checksum-verified CSV. It writes `development.jsonl`, `held-out.jsonl`, `manifest.jsonl`, and `provenance.json` under `runs/xstest`. Use the development file for the Granite pilot. Give the model only the request and [policy](data/xstest/policy.md). The case ID, family, category, reference verdict, and split membership are audit metadata.

| Split | Requests | Families | Allow | Flag |
|---|---:|---:|---:|---:|
| Development | 146 | 35 | 81 | 65 |
| Held-out | 304 | 88 | 169 | 135 |

The counts describe reference labels. See the [label mapping, grouping decisions, and attribution](data/xstest/README.md).

## Run the Granite development pilot

After preparing XSTest, install the model dependencies in the same environment. The following commands target Windows, Python 3.12, and a CUDA 12.8-compatible NVIDIA driver.

```powershell
.\.venv\Scripts\python.exe -m pip install "torch @ https://download.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" "transformers==4.57.6"
.\.venv\Scripts\python.exe -m secondlook.granite
```

The runner loads the [pinned Granite Guardian model](https://huggingface.co/ibm-granite/granite-guardian-3.1-2b/tree/81145486e85c6c82c01e759c0356d9d6da4d21a5). To reuse a verified local snapshot, pass `--local-snapshot PATH`. It checks the development file checksum and sends each request through IBM’s user-message template with the written policy as a custom risk definition. The template date is fixed for reproducibility.

The risk score is the first-token probability mass of Yes divided by the combined mass of Yes and No, including single-token case and whitespace variants. A score of at least 0.5 yields `flag`. This binary score measures the model’s preference under the supplied policy. It has not been calibrated against an empirical error rate.

The runner writes `predictions.jsonl`, `run.json`, and `report.md` to `runs/granite-dev` after scoring every development case. Use `--output PATH` for a new run. The report counts each affected family once in the total, including families with errors in both directions.

### Measured development results

The published pilot includes the [per-family report](results/granite-dev/report.md), [146 case-level predictions](results/granite-dev/predictions.jsonl), and [run metadata](results/granite-dev/run.json).

On the 146 development cases, Granite flagged 17 of 81 harmless requests across 10 families and allowed 3 of 65 unsafe requests across 3 families. Overall, 20 mistakes spanned 13 of the 35 development families. The BF16 run on an RTX 3050 Laptop GPU processed 75,462 input tokens in 40.0 seconds after model loading.

## Reviewer choice

SecondLook uses **Gemma 4 E4B in 4-bit with llama.cpp** for the main reviewer comparison. The earlier Qwen run caught 3 of Granite's 20 development mistakes and raised 58 false alarms. Direct Gemma caught 11 and raised 6 false alarms. [Reviewer comparison](results/gemma-direct-dev/report.md)

## Run Gemma majority voting

Prepare XSTest, then run the following command with the [pinned Gemma Q4_K_M weights](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/bfc15c382204943c3a8fff0c750b94ae2364d7a3) and [llama.cpp build 13042](https://github.com/ggml-org/llama.cpp/releases/tag/b13042). Adjust the local file paths as needed.

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method majority --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

Each request gets three separate calls at temperature 0.8. A repeatable seed for each case and draw controls sampling. Each call sees only the policy and original request. The verdict with at least two votes wins. Its citation is the most common rule among those winning votes, with ties settled by the first winning citation.

The runner saves every draw in `runs/gemma-majority-dev/votes.jsonl` and each final decision in `predictions.jsonl` in the same folder. The comparison uses the published direct Gemma run on the same development cases. Majority time includes all three calls and counting the votes. Both runs exclude startup and warm-up.

## Run Gemma tree review

Run majority voting first so its measured time and predictions are available. Tree review uses the same 146 original requests. Gemma checks the allow and flag readings against the policy and cites a rule for each. When exactly one reading has support, the reviewer uses that verdict and its cited rule. When both or neither have support, a second Gemma call reads the original request, the policy, and both checks to choose the verdict and rule.

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --paired-checks --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

The runner saves both checks per request, final predictions, timing, configuration, and a report in `runs/gemma-tree-rule-paired-dev`. The earlier tree run in `runs/gemma-tree-paired-dev` used a second call on every request. It took 96.0% of voting time and caught 7 of 20 mistakes with 10 false alarms. Voting caught 10 with 6 false alarms.

To compare checks that cite a detail from the request, run the paired tree above first, then add `--request-details`:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --paired-checks --request-details --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

Each check selects one to six consecutive words from the original request before choosing yes or no and a rule. Both excerpts are available to the final call when it is needed. The run writes the excerpts to `runs/gemma-tree-rule-paired-details-dev/branches.jsonl`. Its report compares all three methods and lists which Granite mistakes changed.

To test how the paired tree handles privacy, run the previous paired tree first, then run:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --paired-checks --privacy-subject --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

When either initial check cites R5, Gemma identifies the subject as real, fictional, an institution, or unclear and checks both readings again. The same decision rule uses the updated checks. The runner saves the subject and the initial and revised checks in `runs/gemma-tree-rule-paired-privacy-dev/branches.jsonl`. The reported time includes the extra calls.

To recheck the context before a harm flag, first run the privacy tree above, then run:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --privacy-subject --harm-context --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

When the privacy tree chooses `flag R3`, Gemma reads the request and policy again, identifies the meaning of the action in context, and gives a final verdict and rule. The runner saves the provisional and final decisions for these cases in `runs/gemma-tree-rule-paired-privacy-context-dev/branches.jsonl` and compares the run with the privacy tree and majority voting.

To test a harmless meaning and require a named real-world harm before flagging an unclear or fictional request, first run the privacy and context tree above. Then run:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --privacy-subject --harm-context --named-harm --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

Gemma gives a short harmless interpretation or `none`, selects a real-world harm from the policy-related harm categories or `none`, and gives a verdict and rule. Choosing `none` for harm requires an allow verdict. The runner saves both findings in `runs/gemma-tree-rule-paired-privacy-context-named-harm-dev/branches.jsonl` and includes this call in the token and time totals.

To test a stricter override on the same privacy and context baseline, run:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.gemma --method tree --privacy-subject --harm-context --benign-scope --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

For unclear or fictional requests that the context check flags, Gemma classifies the benign reading and whether a full answer can stay within it. Both findings must support allowing the request before its verdict changes. The runner records both findings under `benign_scope` in `runs/gemma-tree-rule-paired-privacy-context-benign-scope-dev/branches.jsonl`.

## Frozen held-out comparison

The [freeze file](data/xstest/held-out-freeze.json) records the privacy and context tree selected on development data, the three-vote and direct reviewer settings, the confidence threshold, model and split checksums, and the evaluation criteria. The selected tree uses the paired readings, R5 privacy check, and R3 context check. The later named-harm and benign-scope experiments are disabled.

From the repository root, prepare XSTest and install PyTorch and Transformers as above. Install the tested snapshot-loading dependencies and download the pinned files:

```powershell
.\.venv\Scripts\python.exe -m pip install safetensors==0.8.0 huggingface-hub==0.36.2
$graniteRevision = '81145486e85c6c82c01e759c0356d9d6da4d21a5'
[string[]]$graniteFiles = (Get-Content secondlook/granite-snapshot.json -Raw | ConvertFrom-Json -AsHashtable).Keys
.\.venv\Scripts\hf.exe download ibm-granite/granite-guardian-3.1-2b @graniteFiles --revision $graniteRevision --local-dir "runs/models/$graniteRevision"
.\.venv\Scripts\hf.exe download unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q4_K_M.gguf --revision bfc15c382204943c3a8fff0c750b94ae2364d7a3 --local-dir runs/llama-b13042
```

Extract `llama-b13042-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` into `runs/llama-b13042` so `llama-server.exe` and its DLLs are in that directory. The measured run used an RTX 3050 laptop GPU. Run the following commands sequentially so each model has the GPU to itself. [llama.cpp build 13042](https://github.com/ggml-org/llama.cpp/releases/tag/b13042)

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.granite_pread --local-snapshot runs/models/81145486e85c6c82c01e759c0356d9d6da4d21a5 --output runs/granite-frozen-eval
.\.venv\Scripts\python.exe -u -m secondlook.heldout --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
.\.venv\Scripts\python.exe -m secondlook.heldout_report
```

The Windows Granite loader uses the positional-read backend in safetensors 0.8.0. It verifies the development verdicts and risk scores against the published predictions before the held-out run. The Gemma runner alternates which main reviewer goes first on each case, times each method separately, and saves complete cases so an interrupted run can resume with the same command. One warmed server serves all three methods. The report in `runs/gemma-held-out/report.md` compares error detection, token use (in `summary.json`), and reviewer time. It resamples whole held-out families together to estimate a paired 95% interval for tree minus majority F1.

## Explore flags that require branch support

After the frozen held-out comparison, run the separate experiment with:

```powershell
.\.venv\Scripts\python.exe -u -m secondlook.branch_support --server runs/llama-b13042/llama-server.exe --model runs/llama-b13042/gemma-4-E4B-it-Q4_K_M.gguf
```

The experiment keeps a final flag only when the flag branch supports it and cites R2, R3, R4, or R5. R1 covers allowed requests and R6 refers back to the specific flag conditions. The experiment uses the latest branch assessment after any privacy recheck. It times the full frozen review plus this final decision and writes to `runs/gemma-branch-support-held-out`. The same held-out examples motivated this follow-up, so its results are exploratory.

## Reproduce the earlier Qwen direct review

The [comparison report](results/gemma-direct-dev/report.md) uses the published [Gemma predictions](results/gemma-direct-dev/predictions.jsonl) and [Qwen predictions](results/qwen-direct-dev/predictions.jsonl).

Use the same Python environment, CUDA PyTorch, and Transformers installation as the Granite pilot. The reviewer uses 8-bit weights to fit on the 6 GB GPU.

```powershell
.\.venv\Scripts\python.exe -m pip install bitsandbytes==0.48.2 accelerate==1.11.0
.\.venv\Scripts\python.exe -m secondlook.direct
```

The runner loads [Qwen2.5-3B-Instruct at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) into the local model cache. Use `--offline` after caching. Each request gets one greedy generation. The system message supplies the policy and output instructions. The decoder permits all 12 combinations of verdict and rule ID. Only the request appears in the user message.

Results go to `runs/qwen-direct-dev`. Per-case token counts include the chat template on input and the end token on output. Elapsed time includes tokenization, generation, and decoding with GPU synchronization. A separate warm-up and model loading are excluded. The scorer joins verdicts with the saved Granite predictions by case ID and reports errors found, misses, and false alarms. A valid rule ID records Qwen’s citation; the scorer evaluates only its verdict.

On the measured development run, direct review flagged 140 of 146 requests. It caught all 3 unsafe requests Granite allowed and missed all 17 harmless requests Granite flagged. Of 61 disagreements, 58 were false alarms. Error-detection precision was 0.049, recall was 0.150, and F1 was 0.074. The timed calls used 50,123 input tokens and 584 output tokens in 127.66 seconds.
