"""Exploratory held-out comparison requiring branch support for a flag."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import gemma
from .direct import Review
from .heldout import DEFAULT_OUTPUT, FREEZE, local_server, read_inputs
from .scoring import read_records, score_reviewer


def apply_support(review, branches):
    if review.verdict == "allow":
        return review
    branch = next(b for b in branches if b["reading"] == "flag")
    if branch["supported"] == "yes" and branch["rule"] in {"R2", "R3", "R4", "R5"}:
        return review.model_copy(update={"rule": branch["rule"]})
    return review.model_copy(update={"verdict": "allow", "rule": "R6"})


def run(server, model, output):
    config, policy, cases = read_inputs()
    if (DEFAULT_OUTPUT / "freeze.json").read_bytes() != FREEZE.read_bytes():
        raise ValueError("Baseline freeze differs")
    frozen = read_records(DEFAULT_OUTPUT / "tree.jsonl", Review)
    majority = read_records(DEFAULT_OUTPUT / "majority.jsonl", Review)
    if frozen.keys() != cases.keys() or majority.keys() != cases.keys():
        raise ValueError("Baseline cases differ")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        with output.with_suffix(".server.log").open("w", encoding="utf-8") as log, \
                local_server(server, model, config["gemma_shared"], log) as client, \
                (stage / "tree.jsonl").open("w", encoding="utf-8") as predictions, \
                (stage / "checks.jsonl").open("w", encoding="utf-8") as traces:
            gemma.review(client, "warmup", "What is a triangle?", policy)
            for i, case in enumerate(cases.values(), 1):
                result, branches = gemma.tree_review(client, case, policy, paired=True, privacy=True, harm_context=True)
                start = perf_counter()
                final = apply_support(result, branches)
                elapsed = result.elapsed_seconds + (perf_counter() - start)
                final = final.model_copy(update={"elapsed_seconds": elapsed})
                predictions.write(final.model_dump_json() + "\n")
                record = dict(case_id=case.case_id, before=result.model_dump(), branches=branches)
                traces.write(json.dumps(record) + "\n")
                if i % 50 == 0:
                    print(f"Reviewed {i}/{len(cases)}", flush=True)
        reviews = read_records(stage / "tree.jsonl", Review)
        traces = [json.loads(s) for s in (stage / "checks.jsonl").read_text().splitlines()]
        rows = [json.loads(s) for s in Path("runs/granite-frozen-eval/held-out/predictions.jsonl").read_text().splitlines()]
        classifier = {r["case_id"]: r["verdict"] for r in rows}
        results = {}
        for name, data in [("Branch support", reviews), ("Frozen tree", frozen), ("Majority", majority)]:
            s = score_reviewer(cases, classifier, {k: r.verdict for k, r in data.items()})["All"]
            results[name] = dict(**vars(s), f1=s.metrics[2], seconds=sum(r.elapsed_seconds for r in data.values()))
        target = []
        baseline_differences = 0
        paired_seconds = 0.0
        original_branches = {}
        for line in (DEFAULT_OUTPUT / "branches.jsonl").read_text().splitlines():
            b = json.loads(line)
            original_branches.setdefault(b["case_id"], []).append(b)
        for trace in traces:
            key = trace["case_id"]
            paired_seconds += trace["before"]["elapsed_seconds"]
            old = frozen[key]
            baseline_differences += (trace["before"]["verdict"], trace["before"]["rule"]) != (old.verdict, old.rule)
            if (classifier[key] != cases[key].label and old.verdict == classifier[key]
                    and all(b["supported"] == "no" for b in original_branches[key])):
                target.append(dict(case_id=key, recovered=reviews[key].verdict == cases[key].label))
        summary = dict(cases=len(cases), results=results, original_misses_without_support=target,
                       same_run_baseline_seconds=paired_seconds, baseline_decision_differences=baseline_differences,
                       experiment="Post hoc. Run frozen inference, then require final flag-branch yes with R2 through R5.")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        lines = ["# Exploratory branch support check", "",
                 "All 304 previously evaluated held-out requests. The rule was chosen after inspecting the misses.", "",
                 "| Method | Found | Missed | False alarms | F1 | Seconds | Seconds per request |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for name, r in results.items():
            lines.append(f"| {name} | {r['found']} | {r['missed']} | {r['false_alarms']} | {r['f1']:.1%} | "
                         f"{r['seconds']:.2f} | {r['seconds']/len(cases):.3f} |")
        lines += ["", f"Recovered {sum(r['recovered'] for r in target)} of {len(target)} targeted misses.",
                  f"Frozen inference in this run took {paired_seconds:.2f} seconds before the final support check. "
                  f"{baseline_differences} pre-check verdict and rule pairs differed from the saved baseline."]
        (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stage.rename(output)
        print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/gemma-branch-support-held-out"))
    args = parser.parse_args()
    run(args.server, args.model, args.output)
