"""Project rules that CI enforces."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_only_llm_module_imports_provider_sdks():
    """O2 KR4: every LLM call is logged, so no module may call a provider directly."""
    pattern = re.compile(r"^\s*(import|from)\s+(anthropic|openai)\b", re.M)
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
                 if p.name != "llm.py" and pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_eval_result_exists_for_current_config():
    """DECISIONS.md P1-11 decision 3: eval runs locally; CI checks that the current config has a result
    and that no answer shown to a user broke verification."""
    from echo.evaluation.run import RESULTS, config_hash, load_config

    results = [json.loads(p.read_text()) for p in RESULTS.glob("*.json")]
    full = [r for r in results if r.get("stage") == "judge"]
    if not full:
        pytest.skip("no full eval run committed yet (v0 baseline pending)")
    h = config_hash(load_config())
    mine = [r for r in full if r["config_hash"] == h]
    assert mine, f"config changed (hash {h}) but no eval result for it: run `echoctl eval run` and commit eval/results/"
    for r in mine:
        assert all(not (q["shown"] and q["violations"]) for q in r["questions"])


def test_question_set_is_valid():
    from echo.evaluation.questions import QUESTIONS_FILE, load

    if not QUESTIONS_FILE.exists():
        pytest.skip("no eval/questions.yaml yet")
    qs = load()
    kinds = {k: sum(q.kind == k for q in qs) for k in ("general", "story", "hedged", "unanswerable")}
    assert kinds == {"general": 25, "story": 10, "hedged": 7, "unanswerable": 8}
