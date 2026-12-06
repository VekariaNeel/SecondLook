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

## Planned measured experiment

The next milestone prepares the XSTest family split and written policy for the Granite development pilot. The held-out Qwen comparison, confidence baseline, timing measurements, and paired bootstrap interval belong to the real-model run. The fixture scores only verify the scorer.
