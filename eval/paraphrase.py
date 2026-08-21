"""Generate paraphrases of eval questions to measure phrasing sensitivity.

A retrieval score is only meaningful if it is a property of the system rather
than of how the questions happen to be worded. A hand-written pilot moved
individual clauses by up to 18 rank positions on rewording alone, so this
generates alternative phrasings at scale to quantify that.

The model sees **only the question** — never the gold span. Paraphrasing from
the answer text would manufacture lexical overlap with the passage being
retrieved and inflate every score, which is the opposite of what is being
measured.

Usage:
    python -m eval.paraphrase --questions eval/questions_cuad.jsonl --variants 2
    python -m eval.paraphrase --report eval/questions_cuad_paraphrased.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent
sys.path.insert(0, str(EVAL_DIR.parent))

PROMPT = """You are rewording questions that a lawyer would ask about a contract.

Original question: {question}

Write {n} alternative ways to ask for exactly the same information.

Rules:
- Keep the contract name "{contract}" in every rewording, so it stays clear which document is meant.
- Ask for the same fact. Do not make the question broader, narrower, or about something else.
- Vary the sentence structure and word choice — do not just reorder the original.
- Write natural questions a practising lawyer would type.
- Output exactly {n} lines, one question per line, with no numbering, quotes, or commentary."""


def clean_line(line: str) -> str:
    """Strip numbering, bullets, and quotes the model adds despite instructions."""
    line = line.strip()
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
    return line.strip().strip('"').strip()


def is_usable(candidate: str, original: str, contract: str) -> bool:
    """Reject paraphrases that are degenerate, off-format, or unanswerable."""
    if len(candidate) < 15 or len(candidate) > 300:
        return False
    if not candidate.endswith("?"):
        return False
    if candidate.strip().lower() == original.strip().lower():
        return False
    # Must still identify the document, or it cannot be answered in a shared corpus.
    head = contract.split()[0].lower() if contract else ""
    return bool(head) and head in candidate.lower()


def generate(questions: list[dict], variants: int, rag) -> list[dict]:
    out = []
    for i, q in enumerate(questions, 1):
        out.append({**q, "phrasing": "original", "variant_of": q["id"]})
        try:
            raw = rag.llm.complete(
                PROMPT.format(question=q["question"], n=variants, contract=q.get("contract", ""))
            )
        except Exception as exc:  # a single failure must not lose the run
            print(f"  [{i}] generation failed: {exc}", file=sys.stderr)
            continue

        kept = 0
        for line in raw.splitlines():
            if kept >= variants:
                break
            candidate = clean_line(line)
            if not is_usable(candidate, q["question"], q.get("contract", "")):
                continue
            kept += 1
            out.append({
                **q,
                "id": f"{q['id']}_p{kept}",
                "question": candidate,
                "phrasing": f"paraphrase{kept}",
                "variant_of": q["id"],
            })
        if i % 25 == 0:
            print(f"  {i}/{len(questions)} questions processed", flush=True)
    return out


def report(path: Path) -> None:
    """Summarise coverage without needing the model."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["variant_of"], []).append(row)
    sizes = [len(v) for v in groups.values()]
    print(f"source questions : {len(groups)}")
    print(f"total rows       : {len(rows)}")
    print(f"phrasings each   : min={min(sizes)} median={sorted(sizes)[len(sizes) // 2]} max={max(sizes)}")
    full = sum(1 for s in sizes if s >= 3)
    print(f"with 3+ phrasings: {full} ({full / len(groups):.1%})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=EVAL_DIR / "questions_cuad.jsonl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--variants", type=int, default=2, help="paraphrases per question")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N questions")
    ap.add_argument("--extractive-only", action="store_true", default=True)
    ap.add_argument("--report", type=Path, default=None, help="summarise an existing file and exit")
    args = ap.parse_args(argv)

    if args.report:
        report(args.report)
        return

    rows = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    if args.extractive_only:
        rows = [r for r in rows if r.get("gold_contains")]
    if args.limit:
        rows = rows[: args.limit]

    from legal_rag.retrieval.retriever import LegalRAG

    out = args.out or args.questions.with_name(args.questions.stem + "_paraphrased.jsonl")
    print(f"paraphrasing {len(rows)} questions x{args.variants} -> {out}\n")
    expanded = generate(rows, args.variants, LegalRAG())
    out.write_text("\n".join(json.dumps(r) for r in expanded) + "\n", encoding="utf-8")
    print(f"\nwrote {len(expanded)} rows to {out}")
    report(out)


if __name__ == "__main__":
    main()
