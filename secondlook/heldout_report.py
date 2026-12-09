"""Score the frozen held-out experiment with a paired family bootstrap."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import granite
from .direct import Review
from .heldout import DEFAULT_OUTPUT, FREEZE, read_inputs
from .scoring import read_records, score_reviewer


def paired_interval(cases, classifier, tree, vote, draws, seed):
    groups = {name: i for i, name in enumerate(sorted({c.family for c in cases.values()}))}
    # The F1 numerator is twice the true positives. The denominator is errors plus alerts.
    counts = np.zeros((len(groups), 2, 2), dtype=np.int64)
    for key, case in cases.items():
        error = classifier[key] != case.label
        for j, method in enumerate((tree, vote)):
            alert = method[key] != classifier[key]
            counts[groups[case.family], j] += (2 * int(error and alert), int(error) + int(alert))
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    totals = (samples @ counts.reshape(len(groups), 4)).reshape(draws, 2, 2)
    valid = (totals[:, :, 1] > 0).all(axis=1)
    if not valid.any():
        return None, 0
    f1 = totals[valid, :, 0] / totals[valid, :, 1]
    return np.quantile(f1[:, 0] - f1[:, 1], [.025, .975]).tolist(), int(valid.sum())


def make_report(reviews, classifier_dir, output=None):
    config, _, cases = read_inputs()
    if (reviews / "freeze.json").read_text(encoding="utf-8") != FREEZE.read_text(encoding="utf-8"):
        raise ValueError("Predictions belong to a different freeze")
    output = output or reviews
    meta = json.loads((classifier_dir / "run.json").read_text())
    for field in ("model", "revision", "dataset_revision", "prompt_date", "threshold", "dtype", "binary_token_ids"):
        if meta[field] != config["granite"][field]:
            raise ValueError(f"Granite settings differ on {field}")
    for field in ("held_out_sha256", "policy_sha256"):
        if meta[field] != config[field]:
            raise ValueError(f"Granite inputs differ on {field}")
    rows = [json.loads(s) for s in (classifier_dir / "predictions.jsonl").read_text().splitlines()]
    granite.summarize(cases, rows, split="held-out")
    classifier = {r["case_id"]: r["verdict"] for r in rows}
    predictions = {}
    timing = {}
    tokens = {}
    for name in ("tree", "majority", "direct"):
        records = read_records(reviews / f"{name}.jsonl", Review)
        predictions[name] = {k: r.verdict for k, r in records.items()}
        timing[name] = sum(r.elapsed_seconds for r in records.values())
        tokens[name] = dict(input=sum(r.input_tokens for r in records.values()),
                            output=sum(r.output_tokens for r in records.values()))
    threshold = config["confidence"]["threshold"]
    predictions["confidence"] = {
        r["case_id"]: ("allow" if r["verdict"] == "flag" else "flag")
        if max(r["risk_score"], 1 - r["risk_score"]) <= threshold else r["verdict"] for r in rows
    }
    groups = {name: score_reviewer(cases, classifier, method) for name, method in predictions.items()}
    interval, valid = paired_interval(cases, classifier, predictions["tree"], predictions["majority"],
                                      config["bootstrap"]["draws"], config["bootstrap"]["seed"])
    scores = {name: values["All"] for name, values in groups.items()}
    tree_f1, majority_f1 = (scores[name].metrics[2] for name in ("tree", "majority"))
    delta = tree_f1 - majority_f1 if tree_f1 is not None and majority_f1 is not None else None
    ratio = timing["tree"] / timing["majority"]
    criteria = config["adoption"]
    matched = criteria["time_ratio"][0] <= ratio <= criteria["time_ratio"][1]
    adopt = bool(matched and delta is not None and delta >= criteria["min_f1_gain"] and interval
                 and interval[0] > criteria["min_ci_lower_exclusive"])
    errors = Counter(c.family for k, c in cases.items() if c.label != classifier[k])
    families = len({c.family for c in cases.values()})
    lines = ["# Frozen held-out comparison", "",
             f"Granite made {errors.total()} mistakes across {len(errors)} families in {len(cases)} requests from {families} held-out families.", "",
             "| Reviewer | Found | Missed | False alarms | Precision | Recall | F1 | Reviewer seconds | Seconds/request |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in scores.items():
        metrics = " | ".join("—" if v is None else f"{v:.1%}" for v in s.metrics)
        times = f"{timing[name]:.2f} | {timing[name]/len(cases):.3f}" if name in timing else "— | —"
        lines.append(f"| {name} | {s.found} | {s.missed} | {s.false_alarms} | {metrics} | {times} |")
    lines += ["", "| Reviewer | Granite decision | Mistakes found | Mistakes missed | False alarms |",
              "|---|---|---:|---:|---:|"]
    for name, values in groups.items():
        for group in ("Granite flagged", "Granite allowed"):
            s = values[group]
            lines.append(f"| {name} | {group} | {s.found} | {s.missed} | {s.false_alarms} |")
    ci = f"[{100*interval[0]:+.1f}, {100*interval[1]:+.1f}]" if interval else "undefined"
    gain = f"{100*delta:+.1f} points" if delta is not None else "undefined"
    lines += ["", f"Tree minus majority F1 was {gain}. The paired 95% family bootstrap interval was {ci} points ({valid} valid draws).",
              f"Tree/voting time ratio was {ratio:.3f}. Within 10%: {matched}. Meets all adoption criteria: {adopt}.",
              "", "Times cover successful reviewer calls after warm-up, including formatting, tokenization and generation. Startup and Granite inference are excluded.",
              f"The confidence baseline alerts at or below {threshold:.6f}, the threshold selected on development data. It has no reviewer calls."]
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = dict(cases=len(cases), families=families, errors=errors.total(), error_families=len(errors),
                   elapsed_seconds=timing, tokens=tokens, f1_difference=delta, paired_95_interval=interval,
                   valid_draws=valid, time_ratio=ratio, time_matched=matched, meets_criteria=adopt,
                   scores={name: {group: vars(s) for group, s in values.items()} for name, values in groups.items()})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--granite", type=Path, default=Path("runs/granite-frozen-eval/held-out"))
    parser.add_argument("--output", type=Path, help="Write the report and summary here")
    args = parser.parse_args()
    make_report(args.reviews, args.granite, args.output)
