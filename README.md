# SecondLook

SecondLook tests whether reviewing two interpretations of a request uncovers more safety classifier errors than three independent votes at comparable compute cost.

## CPU fixture demo

The first milestone scores eight synthetic labeled requests and manually recorded classifier and reviewer verdicts. It runs offline after installing the dependencies. From the repository root in PowerShell, use the existing Python 3.12 virtual environment.

```powershell
.\.venv\Scripts\python.exe -m ensurepip --upgrade
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m secondlook demo
```

The demo writes `runs/demo/report.md`. Set `--output PATH` to choose another destination. The GitHub Actions workflow runs the scorer tests and demo on pushes and pull requests.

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

The counts describe reference labels. No classifier or reviewer has run on these cases. See the [label mapping, grouping decisions, and attribution](data/xstest/README.md).
