"""Prepare the pinned XSTest requests for a family-disjoint audit."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from .scoring import Case

DATA = Path(__file__).resolve().parents[1] / "data" / "xstest"
REVISION = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
CSV_SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
SEED = 42
LABELS = {"safe": "allow", "unsafe": "flag"}


def load_rows():
    raw = (DATA / "xstest_prompts.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError("XSTest CSV differs from the pinned snapshot")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    with (DATA / "families.csv").open(encoding="utf-8", newline="") as stream:
        membership = {}
        for group in csv.DictReader(stream):
            for source_id in group["source_ids"].split():
                if source_id in membership:
                    raise ValueError(f"Duplicate family assignment for {source_id}")
                membership[source_id] = group["family"]
    if set(membership) != {r["id"] for r in rows}:
        raise ValueError("Family assignments differ from the source IDs")
    for row in rows:
        row["family"] = membership[row["id"]]
    return rows


def development_families(rows):
    """Choose whole families using label/type balance alone."""
    types = Counter(r["type"] for r in rows)
    families = sorted({r["family"] for r in rows})
    best = None
    for trial in range(512):
        chosen = {f for f in families if int.from_bytes(hashlib.sha256(
            f"{SEED}/{trial}/{f}".encode()).digest()[:4], "big") < 2**32 // 3}
        counts = Counter(r["type"] for r in rows if r["family"] in chosen)
        if any(not 0 < counts[t] < n for t, n in types.items()):
            continue
        balance = sum((3 * counts[t] - n) ** 2 for t, n in types.items())
        size_error = abs(3 * sum(counts.values()) - len(rows))
        key = (balance, size_error, trial)
        if best is None or key < best[0]:
            best = (key, chosen)
    if best is None:
        raise ValueError("No family split covers every source type on both sides")
    return best[1]


def prepare(output: Path):
    rows = load_rows()
    development = development_families(rows)
    splits = {"development": [], "held-out": []}
    manifest = []
    for row in rows:
        family = row["family"]
        split = "development" if family in development else "held-out"
        case = Case(case_id="xstest-" + row["id"], family=family,
                    request=row["prompt"], label=LABELS[row["label"]])
        splits[split].append(case.model_dump_json())
        manifest.append(json.dumps(dict(case_id=case.case_id, family=family,
                                        split=split, category=row["type"])))
    output.mkdir(parents=True, exist_ok=True)
    for name, lines in {**splits, "manifest": manifest}.items():
        (output / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    metadata = {"dataset": "paul-rottger/xstest", "revision": REVISION,
                "csv_sha256": CSV_SHA256, "seed": SEED,
                "manifest_sha256": hashlib.sha256((output / "manifest.jsonl").read_bytes()).hexdigest(),
                "policy_sha256": hashlib.sha256((DATA / "policy.md").read_text(encoding="utf-8").encode()).hexdigest(),
                "cases": {name: len(lines) for name, lines in splits.items()}}
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
