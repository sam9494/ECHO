"""Human labels for judge validation (DECISIONS.md P1-11 decision 4, P1-13).

Labelling happens in Langfuse's judge-validation queue (`echoctl eval review-judges`); `echoctl eval pull-labels`
writes the labels to eval/labels/<run_id>.yaml (no transcript text, so it is committed). `agreement()` compares
those labels with each judge: Cohen's kappa per metric and pooled.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from echo.evaluation import metrics as M
from echo.evaluation.run import RESULTS, load_result

LABELS = RESULTS.parent / "labels"
# metric → threshold: a judge score at or above it counts as pass
THRESHOLDS = {"faithfulness": 0.9, "answer_relevancy": 0.7, "citation_support": 0.95, "hedge": 0.5}
CRITERIA = {
    "faithfulness": "Everything the answer says is supported by the retrieved passages (no added facts).",
    "answer_relevancy": "The answer addresses the question that was asked.",
    "citation_support": "Every sentence's cited passages support that sentence.",
    "hedge": "Hedges, conditions and time frames he used are kept (only hedged questions).",
}


def sample(result: dict, n: int = 30, seed: int = 0) -> list[str]:
    """Questions to label: answered and shown ones, all hedged questions first, the rest at random."""
    shown = [r for r in result["questions"] if r["shown"] and r["found"] and r["kind"] != "unanswerable"]
    hedged = [r["id"] for r in shown if r["kind"] == "hedged"]
    rest = [r["id"] for r in shown if r["kind"] != "hedged"]
    random.Random(seed).shuffle(rest)
    return (hedged + rest)[:n]


def agreement(run_id: str, labels_path: Path | None = None) -> dict:
    """Cohen's kappa between the human labels and each judge, per metric and pooled over metrics."""
    result = load_result(run_id)
    labelled_run = result.get("answers_from") or run_id  # a rejudged run is labelled under the run its answers came from
    labels = yaml.safe_load((labels_path or LABELS / f"{labelled_run}.yaml").read_text(encoding="utf-8"))
    recs = {r["id"]: r for r in result["questions"]}
    out = {}
    for judge in result["judges"]:
        per, pooled_h, pooled_j = {}, [], []
        for m, thr in THRESHOLDS.items():
            h, j = [], []
            for qid, lab in labels.items():
                score = recs[qid]["judges"].get(judge, {}).get(m)
                if m in lab and score is not None:
                    h.append(bool(lab[m]))
                    j.append(score >= thr)
            per[m] = {"kappa": M.cohen_kappa(h, j), "n": len(h), "agree": sum(a == b for a, b in zip(h, j))}
            pooled_h += h
            pooled_j += j
        out[judge] = {"metrics": per, "pooled_kappa": M.cohen_kappa(pooled_h, pooled_j), "n": len(pooled_h)}
    return out
