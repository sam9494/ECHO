"""Look up one answer of an eval run: judge scores, judge reasons, the answer sentences.
Usage (from ECHO/, .env loaded): .venv/bin/python scripts/lookup_answer.py "<part of the question or its id>"
"""
import json, sys
from echo.evaluation import langfuse_sync as LF, questions as Q
RUN = "v0-20261206T070116Z"
needle = sys.argv[1].lower()
r = json.load(open(f"eval/results/{RUN}.json"))
raw = {d["id"]: d for d in map(json.loads, open(f"eval/results/raw/{RUN}.jsonl"))}
qid = next(k for k, v in raw.items() if needle in v["question"].lower() or needle == k)
q = next(x for x in r["questions"] if x["id"] == qid)
qq = {x.id: x for x in Q.load()}[qid]
print(qid, "| recall", q["retrieval"], "| violations", q["violations"])
print("REF:", qq.reference_answer, "| must_keep:", qq.must_keep)
for j, s in q["judges"].items():
    print(j, {k: round(v, 2) for k, v in s.items() if k in ("faithfulness", "answer_relevancy", "citation_support", "hedge")})
for i, s in enumerate(raw[qid]["answer"]["sentences"]):
    print(i, s["citations"], s["text"])
lf = LF.client()
for o in lf.api.observations.get_many(trace_id=q["trace_id"], fields="core,basic,io", limit=100).data:
    n = (o.name or "")
    out = str(o.output)
    if n in ("judge:citation_support", "judge:hedge") or (n == "judge:faithfulness" and '"verdicts"' in out) or (n == "judge:answer_relevancy" and '"verdicts"' in out):
        if n == "judge:citation_support":
            if '"supported": true' in out: continue
        elif n != "judge:hedge" and '"no"' not in out and 'borderline' not in out:
            continue
        print("==", n, out[:450])
print("human:", LF.annotations(lf, LF.JUDGE_QUEUE).get(q["trace_id"]))
