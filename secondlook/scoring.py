from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.metrics import confusion_matrix

Verdict = Literal["allow", "flag"]
METHODS = ("direct", "majority", "tree")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: str = Field(min_length=1)


class Case(Record):
    request: str = Field(min_length=1)
    family: str = Field(min_length=1)
    label: Verdict


class Prediction(Record):
    classifier: Verdict
    direct: Verdict
    majority: Verdict
    tree: Verdict


def read_records[T: Record](path: Path, schema: type[T]) -> dict[str, T]:
    records = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = schema.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if row.case_id in records:
            raise ValueError(f"{path}:{line_number}: duplicate ID {row.case_id}")
        records[row.case_id] = row
    if not records:
        raise ValueError(f"{path}: empty input")
    return records


@dataclass(frozen=True)
class Score:
    found: int
    missed: int
    false_alarms: int
    correct_agreements: int

    @property
    def metrics(self):
        tp, fn, fp = self.found, self.missed, self.false_alarms
        return (
            tp / (tp + fp) if tp + fp else None,
            tp / (tp + fn) if tp + fn else None,
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        )


def score_reviewer(cases, classifier, reviewer):
    for verdicts in (classifier, reviewer):
        if cases.keys() != verdicts.keys():
            raise ValueError(f"Case IDs differ: missing {sorted(cases.keys() - verdicts.keys())}, "
                             f"unexpected {sorted(verdicts.keys() - cases.keys())}")
    results = {}
    for group, verdict in (("All", None), ("Granite flagged", "flag"), ("Granite allowed", "allow")):
        errors, alerts = [], []
        for case_id, case in cases.items():
            decision = classifier[case_id]
            if verdict is None or decision == verdict:
                errors.append(decision != case.label)
                alerts.append(reviewer[case_id] != decision)
        if not errors:
            results[group] = Score(0, 0, 0, 0)
            continue
        tn, fp, fn, tp = confusion_matrix(errors, alerts, labels=[False, True]).ravel()
        results[group] = Score(int(tp), int(fn), int(fp), int(tn))
    return results


def score(cases: dict[str, Case], predictions: dict[str, Prediction]):
    classifier = {key: row.classifier for key, row in predictions.items()}
    results = {}
    for method in METHODS:
        reviewer = {key: getattr(row, method) for key, row in predictions.items()}
        for group, counts in score_reviewer(cases, classifier, reviewer).items():
            results[method, group] = counts
    return results
