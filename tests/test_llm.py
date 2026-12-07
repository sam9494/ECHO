import pytest
from pydantic import BaseModel

from echo.llm import LLM, LLMError, Reply

PRICES = {"fake:m": {"input": 1.0, "output": 10.0}}


class Out(BaseModel):
    x: int


class FakeBackend:
    def __init__(self, fail=False):
        self.fail = fail

    def call(self, model, system, messages, schema, max_tokens, effort):
        if self.fail:
            raise TimeoutError("slow")
        return Reply(output=schema(x=1) if schema else "hi", input_tokens=1000, output_tokens=100)


def test_every_call_is_logged_and_priced():
    rows = []
    llm = LLM(sink=rows.append, backends={"fake": FakeBackend()}, prices=PRICES)
    out = llm.complete(purpose="answer", model="fake:m", prompt_version="v1", messages=[{"role": "user", "content": "q"}], schema=Out, run_id="r")
    assert out == Out(x=1)
    [row] = rows
    assert row["output"] == {"x": 1} and row["input_tokens"] == 1000 and row["run_id"] == "r"
    assert row["cost_usd"] == pytest.approx(0.002) and llm.spent_usd == pytest.approx(0.002)
    assert row["error"] is None and row["latency_ms"] >= 0


def test_failed_calls_are_logged_too():
    rows = []
    llm = LLM(sink=rows.append, backends={"fake": FakeBackend(fail=True)}, prices=PRICES)
    with pytest.raises(TimeoutError):
        llm.complete(purpose="answer", model="fake:m", prompt_version="v1", messages=[])
    assert rows[0]["error"].startswith("TimeoutError") and rows[0]["output"] is None


def test_models_without_a_price_are_refused():
    llm = LLM(sink=lambda r: None, backends={"fake": FakeBackend()}, prices=PRICES)
    with pytest.raises(LLMError):
        llm.complete(purpose="answer", model="fake:other", prompt_version="v1", messages=[])


def test_price_file_lists_the_v0_models():
    from echo.evaluation.run import load_config
    from echo.llm import load_prices

    cfg, prices = load_config(), load_prices()
    for m in [cfg.generator, cfg.judge, *cfg.other_judges]:
        assert m in prices, f"{m} has no price"


class Obs:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def update(self, **kw):
        self.log.append(kw)


def test_observer_gets_each_call_with_usage_and_cost():
    seen, updates = [], []

    def observe(**kw):
        seen.append(kw)
        return Obs(updates)

    llm = LLM(sink=lambda r: None, backends={"fake": FakeBackend()}, prices=PRICES, observe=observe)
    llm.complete(purpose="judge:faithfulness", model="fake:m", prompt_version="v1", messages=[], effort="low")
    assert seen[0]["purpose"] == "judge:faithfulness" and seen[0]["model"] == "fake:m" and seen[0]["params"]["effort"] == "low"
    assert updates == [{"output": "hi", "usage_details": {"input": 1000, "output": 100}, "cost_details": {"total": pytest.approx(0.002)}}]


def test_observer_marks_failed_calls():
    updates = []
    llm = LLM(sink=lambda r: None, backends={"fake": FakeBackend(fail=True)}, prices=PRICES, observe=lambda **kw: Obs(updates))
    with pytest.raises(TimeoutError):
        llm.complete(purpose="answer", model="fake:m", prompt_version="v1", messages=[])
    assert updates[0]["level"] == "ERROR" and "TimeoutError" in updates[0]["status_message"]
