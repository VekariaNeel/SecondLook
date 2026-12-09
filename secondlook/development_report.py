"""Compare alert rules on the XSTest development families using saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .direct import Review
from .granite import summarize
from .heldout import SPLIT, read_inputs
from .scoring import Case, read_records, score_reviewer

RESULTS = Path("results")
THRESHOLDS = np.linspace(0.5, 1.0, 11)


def cross_validated_alerts(errors, families, options):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    alerts = np.zeros(len(errors), dtype=bool)
    for train, validation in splitter.split(np.zeros(len(errors)), errors, groups=families):
        if set(families[train]) & set(families[validation]):
            raise ValueError("A family appears in both training and validation")
        selected = max(options, key=lambda prediction: (
            f1_score(errors[train], prediction[train], zero_division=0),
            -prediction[train].sum(),
        ))
        alerts[validation] = selected[validation]
    return alerts


def report(output):
    read_inputs()
    cases = read_records(SPLIT / "development.jsonl", Case)
    granite_rows = [json.loads(line) for line in
                    (RESULTS / "granite-dev/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    summarize(cases, granite_rows)
    granite = {row["case_id"]: row["verdict"] for row in granite_rows}
    risk = {row["case_id"]: row["risk_score"] for row in granite_rows}
    errors = np.array([granite[key] != case.label for key, case in cases.items()])
    families = np.array([case.family for case in cases.values()])
    confidence = np.array([max(risk[key], 1 - risk[key]) for key in cases])

    predictions = {}
    timings = {}
    for name in ("direct", "majority", "tree"):
        records = read_records(RESULTS / f"gemma-{name}-dev/predictions.jsonl", Review)
        if cases.keys() != records.keys():
            raise ValueError(f"Development case IDs differ for {name}")
        predictions[name] = np.array([records[key].verdict != granite[key] for key in cases])
        timings[name] = sum(row.elapsed_seconds for row in records.values())

    tree, vote = predictions["tree"], predictions["majority"]
    low_confidence = [confidence <= threshold for threshold in THRESHOLDS]
    predictions.update({
        "confidence": cross_validated_alerts(errors, families, low_confidence),
        "tree or low confidence": cross_validated_alerts(errors, families, [tree | option for option in low_confidence]),
        "tree and low confidence": cross_validated_alerts(errors, families, [tree & option for option in low_confidence]),
        "tree or majority": tree | vote,
        "tree and majority": tree & vote,
    })
    timings.update({
        "tree or low confidence": timings["tree"],
        "tree and low confidence": timings["tree"],
        "tree or majority": timings["tree"] + timings["majority"],
        "tree and majority": timings["tree"] + timings["majority"],
    })
    lines = ["# Development alert comparison", "",
             f"{len(cases)} requests from {len(set(families))} development families. Granite made {errors.sum()} mistakes.", "",
             "Confidence thresholds are selected in the training part of each of five family-grouped folds. "
             "The table scores the corresponding validation folds using recorded Gemma and Granite predictions.", "",
             "| Alert method | Caught | Missed | False alarms | Precision | Recall | F1 | Reviewer seconds/request |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, alerts in predictions.items():
        verdicts = {key: ("flag" if granite[key] == "allow" else "allow") if alert else granite[key]
                    for key, alert in zip(cases, alerts, strict=True)}
        result = score_reviewer(cases, granite, verdicts)["All"]
        metrics = " | ".join(f"{value:.1%}" if value is not None else "N/A" for value in result.metrics)
        duration = f"{timings.get(name, 0) / len(cases):.3f}"
        lines.append(f"| {name} | {result.found} | {result.missed} | {result.false_alarms} | {metrics} | {duration} |")
    lines += ["", "For combined reviewers, the table sums the saved reviewer times. Confidence rules add no model calls.",
              "The tree configuration was developed on these families. This table guides further experiments. "
              "The independently frozen comparison is in the held-out report."]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/development-alerts/report.md"))
    report(parser.parse_args().output)
