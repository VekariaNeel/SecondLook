import argparse
from pathlib import Path

from .scoring import Case, Prediction, read_records, score


def main():
    parser = argparse.ArgumentParser(prog="secondlook")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-xstest", help="Prepare the pinned family split")
    prepare.add_argument("--output", type=Path, default=Path("runs/xstest"))
    demo = commands.add_parser("demo")
    demo.add_argument("--output", type=Path, default=Path("runs/demo/report.md"))
    args = parser.parse_args()
    if args.command == "prepare-xstest":
        from .xstest import prepare as prepare_cases
        counts = prepare_cases(args.output)["cases"]
        print(f"Prepared {counts} in {args.output}")
        return
    fixtures = Path(__file__).parent / "fixtures"
    cases = read_records(fixtures / "cases.jsonl", Case)
    predictions = read_records(fixtures / "predictions.jsonl", Prediction)
    results = score(cases, predictions)
    lines = [
        "# SecondLook CPU fixture demo", "",
        f"{len(cases)} synthetic labeled requests with manually recorded verdicts. "
        "This run tests scoring. It supplies no evidence for choosing a reviewer.", "",
        "| Method | Classifier decisions | Found | Missed | False alarms | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (method, group), s in results.items():
        metrics = " | ".join("N/A" if v is None else f"{v:.3f}" for v in s.metrics)
        lines.append(f"| {method} | {group} | {s.found} | {s.missed} | {s.false_alarms} | {metrics} |")
    lines += ["", "N/A means the metric has a zero denominator."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
