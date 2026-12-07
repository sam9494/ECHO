"""LLM judges, built on DeepEval (DECISIONS.md P1-07).

Standard metrics come from DeepEval: faithfulness, answer relevancy, contextual recall and precision.
Custom ones:
- citation_support (O3 KR2): for each answer sentence, do the passages it cites support it? Scored
  sentence by sentence, because a GEval score for the whole answer cannot say which citation is wrong.
- hedge (O3 KR4): GEval with the words the answer must keep.
Every judge call goes through echo.llm, so it is logged and priced like any other call.
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # DeepEval sends usage data unless told not to

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from echo.llm import LLM  # noqa: E402

JUDGE_PROMPT_VERSION = "deepeval-4.3.7+headers"  # +headers: passages carry the generator's headers (DEBT D-018)


class JudgeModel(DeepEvalBaseLLM):
    """Lets DeepEval call a model through echo.llm."""

    def __init__(self, llm: LLM, model: str, run_id: str | None = None, purpose: str = "judge") -> None:
        self.llm, self.model_id, self.run_id, self.purpose = llm, model, run_id, purpose
        super().__init__(model)

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return self.model_id

    def _kw(self, prompt: str, schema):
        return dict(purpose=self.purpose, model=self.model_id, prompt_version=JUDGE_PROMPT_VERSION,
                    messages=[{"role": "user", "content": prompt}], schema=schema, max_tokens=8000, run_id=self.run_id)

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **_):
        return self.llm.complete(**self._kw(prompt, schema))

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_):
        return await self.llm.acomplete(**self._kw(prompt, schema))

    def supports_structured_outputs(self) -> bool:
        return True


class SentenceVerdict(BaseModel):
    supported: bool
    reason: str


SUPPORT_PROMPT = """Below is one sentence from an answer and the transcript passages it cites.
Decide if the passages support the sentence: everything the sentence claims Jensen Huang said or meant
must be stated or clearly implied in the passages. A sentence that overstates certainty (drops a
"probably", a condition or a time frame) is not supported.

Sentence: {sentence}

Cited passages:
{passages}"""


class CitationSupport(BaseMetric):
    """Share of answer sentences whose cited passages support them (O3 KR2)."""

    def __init__(self, model: JudgeModel, threshold: float = 0.95) -> None:
        self.model, self.threshold = model, threshold
        self.async_mode, self.include_reason, self.strict_mode, self.verbose_mode = True, False, False, False
        self.evaluation_model = model.get_model_name()

    def measure(self, test_case: LLMTestCase, *a, **k) -> float:
        raise NotImplementedError("use a_measure")

    async def a_measure(self, test_case: LLMTestCase, *a, **k) -> float:
        sentences = test_case.metadata["sentences"]  # [(text, [cited passage texts])]
        ok = []
        for text, cited in sentences:
            if not cited:
                ok.append(False)
                continue
            v = await self.model.a_generate(SUPPORT_PROMPT.format(sentence=text, passages="\n---\n".join(cited)), schema=SentenceVerdict)
            ok.append(v.supported)
        self.score = sum(ok) / len(ok) if ok else 0.0
        self.success = self.score >= self.threshold
        self.score_breakdown = {"sentences": ok}
        return self.score

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "citation_support"


HEDGE_STEPS = [
    "The expected output lists hedges, conditions and time frames the speaker used.",
    "Check that the actual output keeps each of them, in the same or equivalent words.",
    "Fail the output if it states as certain something the speaker hedged, drops a condition, or changes a time frame or range.",
    "Do not penalise the output for being short or for leaving out unrelated details.",
]


_STANDARD = {
    "faithfulness": (FaithfulnessMetric, 0.9),
    "answer_relevancy": (AnswerRelevancyMetric, 0.7),
    "contextual_recall": (ContextualRecallMetric, 0.7),
    "contextual_precision": (ContextualPrecisionMetric, 0.7),
}
METRIC_NAMES = [*_STANDARD, "citation_support", "hedge"]


def make(name: str, llm: LLM, model: str, run_id: str | None) -> BaseMetric:
    """A fresh metric object: DeepEval metrics keep their score on the object, so never share one between questions."""
    judge = JudgeModel(llm, model, run_id, purpose=f"judge:{name}")
    if name in _STANDARD:
        cls, threshold = _STANDARD[name]
        return cls(threshold=threshold, model=judge, include_reason=False, async_mode=True, eval_mode="llm")
    if name == "citation_support":
        return CitationSupport(judge)
    if name == "hedge":
        return GEval(name="hedge", evaluation_steps=HEDGE_STEPS, model=judge, threshold=0.5, async_mode=True,
                     evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT])
    raise KeyError(name)
