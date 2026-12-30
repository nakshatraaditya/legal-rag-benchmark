from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.stats import mcnemar_exact, paired_diff_ci, required_sample_size

EVAL_DIR = Path(__file__).parent

METRICS = [
    ("hit_rate", "Retrieval hit-rate", "%"),
    ("mrr", "Retrieval MRR", "f"),
    ("accuracy", "Answer accuracy", "%"),
    ("hallucination_avoidance", "Hallucination avoidance", "%"),
    ("median_latency_s", "Median latency (s)", "s"),
]


def fmt(val, kind):
    if kind == "%":
        return f"{val:.1%}"
    if kind == "s":
        return f"{val:.2f}s"
    return f"{val:.3f}"


def delta(a, b, kind):
    d = b - a
    if kind == "%":
        return f"{d * 100:+.1f} pts"
    if kind == "s":
        return f"{d:+.2f}s"
    return f"{d:+.3f}"


def load(label):
    p = EVAL_DIR / f"results_{label}.json"
    if not p.exists():
        raise SystemExit(f"missing {p.name} - run: python eval/run_eval.py --label {label}")
    data = json.loads(p.read_text())
    if "median_latency_s" not in data and not data.get("retrieval_only"):
        data["median_latency_s"] = statistics.median(r["latency_s"] for r in data["rows"])
    return data


def by_question(rows):
    """Key rows by (id, occurrence).

    CUAD ids are not unique: one contract can have several labelled spans for
    the same clause category. Keying by id alone silently drops the repeats.
    """
    seen, keyed = Counter(), {}
    for r in rows:
        keyed[(r["id"], seen[r["id"]])] = r
        seen[r["id"]] += 1
    return keyed


def diff_rows(a, b):
    a_by, b_by = by_question(a["rows"]), by_question(b["rows"])
    changed = []
    for qid in a_by:
        ra, rb = a_by[qid], b_by.get(qid)
        if not rb:
            continue
        if ra.get("correct") != rb.get("correct") or ra["rank"] != rb["rank"]:
            changed.append((qid[0], ra, rb))
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="flat")
    ap.add_argument("--b", default="palace")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)

    print(f"\n{'metric':<26}{args.a:<12}{args.b:<12}delta")
    print("-" * 62)
    lines = []
    for key, name, kind in METRICS:
        if key not in a or key not in b:
            continue  # retrieval-only runs have no answer metrics
        va, vb = a[key], b[key]
        row = f"{name:<26}{fmt(va, kind):<12}{fmt(vb, kind):<12}{delta(va, vb, kind)}"
        print(row)
        lines.append((name, fmt(va, kind), fmt(vb, kind), delta(va, vb, kind)))

    ha = a["hit_rate"] or 1e-9
    rel = (b["hit_rate"] - a["hit_rate"]) / ha * 100
    print(f"\nRelative retrieval hit-rate change ({args.b} vs {args.a}): {rel:+.1f}%")

    # Both backends answered the same questions, so the comparison is paired.
    a_by, b_by = by_question(a["rows"]), by_question(b["rows"])
    order = sorted(a_by.keys() & b_by.keys())
    # Retrieval-only runs are compared on hits, full runs on answers.
    retrieval_only = a.get("retrieval_only") or b.get("retrieval_only")
    outcome, metric, what = (
        ("hit", "hit_rate", "retrieval hits") if retrieval_only
        else ("correct", "accuracy", "answer accuracy")
    )
    a_correct = [a_by[i][outcome] for i in order]
    b_correct = [b_by[i][outcome] for i in order]

    mc = mcnemar_exact(a_correct, b_correct)
    diff = paired_diff_ci(a_correct, b_correct)
    verdict = "significant" if mc["significant_at_05"] else "NOT significant"
    print(f"\nPaired test on {what} ({len(order)} shared questions)")
    print(f"  {args.a} only correct : {mc['a_only']}")
    print(f"  {args.b} only correct : {mc['b_only']}")
    print(f"  McNemar exact p      : {mc['p_value']:.4f}  ({verdict} at 0.05)")
    print(f"  difference           : {diff.point:+.1%} [{diff.low:+.1%}, {diff.high:+.1%}]")
    if not mc["significant_at_05"] and a[metric] != b[metric]:
        need = required_sample_size(a[metric], b[metric])
        print(f"  a gap this size needs ~{need:,} questions to detect; this set has {len(order)}")

    changed = diff_rows(a, b)
    print(f"\nPer-question changes: {len(changed)}")
    for qid, ra, rb in changed:
        print(f"  {qid:<18} {outcome} {ra[outcome]}->{rb[outcome]}  rank {ra['rank']}->{rb['rank']}")

    md = EVAL_DIR / "COMPARISON.md"
    with md.open("w") as f:
        f.write(f"# Retrieval evaluation: {args.a} vs {args.b}\n\n")
        f.write(f"Dataset: {a['n']} labelled questions. top_k={a['top_k']}.\n\n")
        f.write(f"| Metric | {args.a} | {args.b} | Delta |\n|---|---|---|---|\n")
        for name, va, vb, d in lines:
            f.write(f"| {name} | {va} | {vb} | {d} |\n")
        f.write(f"\n**Relative hit-rate change ({args.b} vs {args.a}): {rel:+.1f}%**\n\n")
        f.write(f"Paired McNemar on {what}: p = {mc['p_value']:.4f} "
                f"({verdict} at 0.05), difference {diff.point:+.1%} "
                f"[{diff.low:+.1%}, {diff.high:+.1%}] over {len(order)} shared questions.\n\n")
        f.write(f"## Where the backends differed ({len(changed)} questions)\n\n")
        if not changed:
            f.write("No per-question differences.\n")
        for qid, ra, rb in changed:
            f.write(f"- `{qid}` — {ra['question']}\n")
            f.write(f"  - {args.a}: {outcome}={ra[outcome]}, rank={ra['rank']}\n")
            f.write(f"  - {args.b}: {outcome}={rb[outcome]}, rank={rb['rank']}\n")
    print(f"\nWrote {md.name}\n")


if __name__ == "__main__":
    main()
