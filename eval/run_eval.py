from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import warnings
from collections import defaultdict
from pathlib import Path

from eval.stats import bootstrap_ci, wilson_ci

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore")

EVAL_DIR = Path(__file__).parent
QUESTIONS = EVAL_DIR / "questions.jsonl"

DECLINE_MARKERS = [
    "not specified", "not stated", "not mentioned", "does not", "do not",
    "not contain", "no relevant", "not provide", "not include", "not found",
    "unable to", "cannot", "no information", "not present", "not appear",
    "not addressed", "no reference", "isn't specified", "is not specified",
]


def _normalise(text):
    """Collapse whitespace so PDF line wrapping does not break substring matching."""
    return re.sub(r"\s+", " ", (text or "")).lower()


def retrieval_rank(hits, gold_contains, k):
    if not gold_contains:
        return None
    needle = _normalise(gold_contains)
    for i, h in enumerate(hits[:k], 1):
        if needle in _normalise(h.get("document") or h.get("text")):
            return i
    return 0


def answer_is_correct(answer, q):
    a = (answer or "").lower()
    if q["type"] == "negative":
        return any(m in a for m in DECLINE_MARKERS)
    return any(str(s).lower() in a for s in q["answer_any"])


def judge_with_llm(rag, question, expected, answer):
    prompt = (
        "You are grading a question-answering system. Reply with exactly one word: "
        "YES or NO.\n\n"
        f"Question: {question}\n"
        f"Reference answer: {expected}\n"
        f"System answer: {answer}\n\n"
        "Does the system answer convey the same key fact as the reference answer? "
        "Answer YES or NO."
    )
    try:
        return rag.llm.complete(prompt).strip().lower().startswith("y")
    except Exception:
        return False


def load_questions(path=None):
    p = Path(path) if path else QUESTIONS
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def summarise_retrieval(rows, backend, k):
    """Hit-rate and MRR over the questions that carry a gold label."""
    hits = sum(r["hit"] for r in rows)
    hit_ci = wilson_ci(hits, len(rows))
    mrr_ci = bootstrap_ci([(1 / r["rank"]) if r["rank"] else 0.0 for r in rows])
    return {
        "backend": backend, "top_k": k, "n": len(rows), "retrieval_only": True,
        "hit_rate": hit_ci.point, "mrr": mrr_ci.point,
        "hit_rate_ci": [hit_ci.low, hit_ci.high], "mrr_ci": [mrr_ci.low, mrr_ci.high],
        "rows": rows,
    }


def report_retrieval(rows, backend, k, label):
    summary = summarise_retrieval(rows, backend, k)
    out = EVAL_DIR / f"results_{label}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    hits = sum(r["hit"] for r in rows)
    print(f"  Retrieval hit-rate@{k} : {wilson_ci(hits, len(rows))}  ({hits}/{len(rows)})")
    print(f"  Retrieval MRR        : {summary['mrr']:.3f}")
    print(f"  Wrote {out.name}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--questions", default=None)
    ap.add_argument("--retrieval-only", action="store_true",
                    help="score retrieval without calling an LLM")
    args = ap.parse_args()

    from legal_rag.retrieval.retriever import LegalRAG

    rag = LegalRAG()
    if args.backend:
        rag.cfg.setdefault("retrieval", {})["backend"] = args.backend
    backend = rag.cfg.get("retrieval", {}).get("backend", "palace")
    k = args.top_k or rag.cfg.get("retrieval", {}).get("top_k", 5)
    label = args.label or backend

    questions = load_questions(args.questions)
    print(f"\nRunning {len(questions)} questions | backend={backend} | top_k={k} | judge={args.judge}\n")

    rows = []
    for q in questions:
        t0 = time.time()
        hits = rag.palace.search(q["question"], top_k=k, matter=q["matter"])
        rank = retrieval_rank(hits, q["gold_contains"], k)
        if args.retrieval_only:
            if rank is not None:  # traps have no gold label, so nothing to score
                rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                             "rank": rank, "hit": rank != 0})
            continue
        res = rag.query(q["question"], matter=q["matter"])
        answer = res.get("answer", "")
        latency = time.time() - t0

        correct = answer_is_correct(answer, q)
        judged = False
        if not correct and args.judge and q["type"] != "negative":
            judged = judge_with_llm(rag, q["question"], q["expected"], answer)

        rows.append({
            "id": q["id"], "matter": q["matter"], "type": q["type"],
            "question": q["question"], "expected": q["expected"],
            "rank": rank, "hit": (rank not in (0, None)),
            "correct": correct or judged, "substr_correct": correct, "judged": judged,
            "latency_s": round(latency, 2), "answer": answer,
        })

        mark = "OK " if (correct or judged) else "XX "
        rank_str = "-" if rank is None else ("miss" if rank == 0 else f"#{rank}")
        print(f"  {mark}[{q['id']:<18}] retr={rank_str:<5} {q['question'][:52]}")

    if args.retrieval_only:
        report_retrieval(rows, backend, k, label)
        return

    extractive = [r for r in rows if r["type"] == "extractive"]
    negatives = [r for r in rows if r["type"] == "negative"]
    gold = [r for r in extractive if r["rank"] is not None]

    hit_rate = sum(r["hit"] for r in gold) / len(gold) if gold else 0
    mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in gold) / len(gold) if gold else 0
    acc = sum(r["correct"] for r in extractive) / len(extractive) if extractive else 0
    halluc = sum(r["correct"] for r in negatives) / len(negatives) if negatives else 0
    avg_lat = sum(r["latency_s"] for r in rows) / len(rows) if rows else 0
    # Latency is wall-clock, so a machine suspending mid-run skews the mean badly.
    med_lat = statistics.median(r["latency_s"] for r in rows) if rows else 0

    print("\n" + "=" * 56)
    print(f"RESULTS  (backend={backend}, top_k={k}, label={label})")
    print("=" * 56)
    hit_ci = wilson_ci(sum(r["hit"] for r in gold), len(gold))
    acc_ci = wilson_ci(sum(r["correct"] for r in extractive), len(extractive))
    halluc_ci = wilson_ci(sum(r["correct"] for r in negatives), len(negatives))
    mrr_ci = bootstrap_ci([(1 / r["rank"]) if r["rank"] else 0.0 for r in gold])

    print(f"  Retrieval hit-rate@{k}      : {hit_ci}  ({sum(r['hit'] for r in gold)}/{len(gold)})")
    print(f"  Retrieval MRR             : {mrr:.3f} [{mrr_ci.low:.3f}, {mrr_ci.high:.3f}]")
    print(f"  Answer accuracy           : {acc_ci}  ({sum(r['correct'] for r in extractive)}/{len(extractive)})")
    print(f"  Hallucination avoidance   : {halluc_ci}  ({sum(r['correct'] for r in negatives)}/{len(negatives)})")
    print(f"  Median latency / question : {med_lat:.2f}s")
    print(f"  Mean latency / question   : {avg_lat:.2f}s")

    per = defaultdict(lambda: [0, 0])
    for r in extractive:
        per[r["matter"]][1] += 1
        per[r["matter"]][0] += int(r["correct"])
    print("\n  Accuracy by contract:")
    for m, (c, n) in sorted(per.items()):
        print(f"    {m:<18} {c}/{n}  ({c / n:.0%})")

    out = EVAL_DIR / f"results_{label}.json"
    out.write_text(json.dumps({
        "backend": backend, "top_k": k, "n": len(rows),
        "hit_rate": hit_rate, "mrr": mrr, "accuracy": acc,
        "hallucination_avoidance": halluc,
        "hit_rate_ci": [hit_ci.low, hit_ci.high],
        "mrr_ci": [mrr_ci.low, mrr_ci.high],
        "accuracy_ci": [acc_ci.low, acc_ci.high],
        "hallucination_avoidance_ci": [halluc_ci.low, halluc_ci.high],
        "avg_latency_s": avg_lat, "median_latency_s": med_lat,
        "rows": rows,
    }, indent=2))

    fails = [r for r in rows if not r["correct"] or (r["rank"] == 0)]
    flog = EVAL_DIR / f"failures_{label}.txt"
    with flog.open("w") as f:
        f.write(f"FAILURES - backend={backend}, top_k={k}  ({len(fails)} of {len(rows)})\n\n")
        for r in fails:
            reason = []
            if r["rank"] == 0:
                reason.append("RETRIEVAL MISS")
            if not r["correct"]:
                reason.append("WRONG ANSWER")
            f.write(f"[{r['id']}] {r['question']}\n")
            f.write(f"  expected: {r['expected']}\n")
            f.write(f"  reason:   {', '.join(reason)}\n")
            f.write(f"  answer:   {r['answer'][:240].strip()}\n\n")

    print(f"\n  Wrote {out.name} and {flog.name} ({len(fails)} failures logged).\n")


if __name__ == "__main__":
    main()
