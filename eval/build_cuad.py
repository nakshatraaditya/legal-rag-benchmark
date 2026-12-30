"""Build a labelled eval set from CUAD (Contract Understanding Atticus Dataset).

CUAD is 510 real commercial contracts with ~13k expert annotations across 41
clause categories, each carrying an exact character span. Two properties make it
a far better benchmark than a synthetic corpus:

* Gold spans come from lawyers, not from us, so the labels cannot be fitted to
  whatever the retriever happens to return.
* Half the rows have *no* answer — the clause is genuinely absent from that
  contract — which yields thousands of natural hallucination traps.

This script samples from the 408 contracts in CUAD's training split.

Every question is emitted against a single shared matter, so retrieval has to
find the right clause in the right contract out of the whole corpus rather than
being handed a pre-filtered document.

Usage:
    python eval/build_cuad.py --contracts 60 --seed 0
    legal-rag ingest-dir eval/corpus_cuad --matter cuad
    python -m eval.run_eval --questions eval/questions_cuad.jsonl --label flat_cuad --retrieval-only
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent
# Importable both as `python eval/build_cuad.py` and `python -m eval.build_cuad`.
sys.path.insert(0, str(EVAL_DIR.parent))

DEFAULT_CORPUS = EVAL_DIR / "corpus_cuad"
DEFAULT_QUESTIONS = EVAL_DIR / "questions_cuad.jsonl"
MATTER = "cuad"

# A natural question per CUAD category. CUAD ships a "highlight the parts..."
# instruction, which is a labelling prompt rather than something a lawyer would
# ask, so each category gets a question a user would actually type.
CATEGORY_QUESTIONS = {
    "Affiliate License-Licensee": "does the licensee's affiliates receive a license grant",
    "Affiliate License-Licensor": "does the licensor grant a license on behalf of its affiliates",
    "Agreement Date": "what is the date of the agreement",
    "Anti-Assignment": "is consent or notice required before the contract is assigned",
    "Audit Rights": "what audit rights does a party have over the counterparty's records",
    "Cap On Liability": "what is the cap on liability",
    "Change Of Control": "what happens on a change of control",
    "Competitive Restriction Exception": "what exceptions apply to the competitive restrictions",
    "Covenant Not To Sue": "is a party restricted from challenging the counterparty's intellectual property",
    "Document Name": "what is the name of this contract",
    "Effective Date": "what is the effective date",
    "Exclusivity": "what exclusive dealing commitment applies",
    "Expiration Date": "when does the initial term expire",
    "Governing Law": "which law governs this contract",
    "Insurance": "what insurance must be maintained",
    "Ip Ownership Assignment": "who owns intellectual property created under this contract",
    "Irrevocable Or Perpetual License": "is the license grant irrevocable or perpetual",
    "Joint Ip Ownership": "is intellectual property jointly owned",
    "License Grant": "what license is granted",
    "Liquidated Damages": "what liquidated damages apply",
    "Minimum Commitment": "what minimum commitment or minimum order applies",
    "Most Favored Nation": "is there a most favoured nation clause",
    "No-Solicit Of Customers": "is a party restricted from soliciting the counterparty's customers",
    "No-Solicit Of Employees": "is a party restricted from soliciting the counterparty's employees",
    "Non-Compete": "what non-compete restriction applies",
    "Non-Disparagement": "is there a non-disparagement obligation",
    "Non-Transferable License": "is the license transferable to a third party",
    "Notice Period To Terminate Renewal": "what notice is required to terminate the renewal",
    "Parties": "who are the parties to this contract",
    "Post-Termination Services": "what obligations survive termination",
    "Price Restrictions": "what restrictions apply to changing prices",
    "Renewal Term": "what is the renewal term",
    "Revenue/Profit Sharing": "what revenue or profit sharing applies",
    "Rofr/Rofo/Rofn": "is there a right of first refusal, offer, or negotiation",
    "Source Code Escrow": "is source code required to be placed in escrow",
    "Termination For Convenience": "can a party terminate for convenience",
    "Third Party Beneficiary": "is there a third party beneficiary",
    "Uncapped Liability": "is any liability uncapped",
    "Unlimited/All-You-Can-Eat-License": "is there an unlimited or enterprise-wide license",
    "Volume Restriction": "what volume restriction applies",
    "Warranty Duration": "how long does the warranty last",
}

_ID_RE = re.compile(r"__(.+)_\d+$")


def normalise(text: str) -> str:
    """Collapse whitespace — must match eval.run_eval._normalise."""
    return re.sub(r"\s+", " ", (text or "")).lower()


def category_of(row_id: str) -> str:
    match = _ID_RE.search(row_id)
    return match.group(1) if match else ""


def short_title(title: str) -> str:
    """CUAD titles are filenames; render something a person would write."""
    name = title.split("-EX-")[0]
    name = re.sub(r"_\d{2}_\d{2}_\d{4}$", "", name)
    return re.sub(r"[_]+", " ", name).strip().title() or title


def gold_fragment(span: str, words: int = 10, max_chars: int = 120) -> str:
    """Take a short, distinctive head of the span.

    A full CUAD span is often several sentences and will straddle a chunk
    boundary, so matching it against any single chunk would fail regardless of
    how good retrieval is. A short head stays inside one chunk.
    """
    head = " ".join(span.split()[:words])
    return head[:max_chars].strip()


def corpus_chunks(corpus_dir: Path, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Chunk the corpus with the project's own chunker, normalised for matching."""
    from legal_rag.ingest import chunk_document

    texts = []
    for path in sorted(corpus_dir.glob("*.txt")):
        doc = {
            "source": path.name,
            "filename": path.name,
            "full_text": path.read_text(encoding="utf-8"),
        }
        for chunk in chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            texts.append(normalise(chunk.text))
    return texts


def fit_gold_to_chunks(questions: list[dict], chunks: list[str], min_words: int = 5) -> tuple[list[dict], int, int]:
    """Guarantee every gold label is reachable inside a single chunk.

    A label that spans a chunk boundary can never be retrieved, which silently
    caps hit-rate for every backend and looks like a retrieval failure. Shrink
    the fragment until it fits; drop the question if even the short form is
    unreachable or too generic to be evidence.
    """
    kept, shortened, dropped = [], 0, 0
    for question in questions:
        gold = question.get("gold_contains")
        if not gold:
            kept.append(question)
            continue

        words = gold.split()
        fitted = None
        for size in range(len(words), min_words - 1, -1):
            candidate = " ".join(words[:size])
            needle = normalise(candidate)
            if any(needle in chunk for chunk in chunks):
                fitted = candidate
                break

        if fitted is None:
            dropped += 1
            continue
        if fitted != gold:
            shortened += 1
            question["gold_contains"] = fitted
            question["answer_any"] = [fitted[:60]]
        kept.append(question)
    return kept, shortened, dropped


def build(contracts: int, seed: int, corpus_dir: Path, out: Path, per_contract: int,
          negative_ratio: float, chunk_size: int = 800, chunk_overlap: int = 150):
    from datasets import load_dataset, load_from_disk

    cache = Path("/tmp/cuad_raw")
    if cache.exists():
        ds = load_from_disk(str(cache))
    else:
        base = "hf://datasets/theatticusproject/cuad-qa@refs%2Fconvert%2Fparquet/default"
        ds = load_dataset("parquet", data_files={"train": f"{base}/train/*.parquet"}, split="train")
        ds.save_to_disk(str(cache))

    by_title: dict[str, dict] = {}
    for row in ds:
        entry = by_title.setdefault(row["title"], {"context": row["context"], "rows": []})
        entry["rows"].append(row)

    rng = random.Random(seed)
    titles = sorted(by_title)
    rng.shuffle(titles)
    titles = titles[:contracts]

    corpus_dir.mkdir(parents=True, exist_ok=True)
    for existing in corpus_dir.glob("*.txt"):
        existing.unlink()

    questions = []
    for title in titles:
        entry = by_title[title]
        context = entry["context"]
        slug = re.sub(r"[^A-Za-z0-9]+", "_", title)[:80]
        (corpus_dir / f"{slug}.txt").write_text(context, encoding="utf-8")

        flat_context = normalise(context)
        display = short_title(title)

        positives, negatives = [], []
        for row in entry["rows"]:
            category = category_of(row["id"])
            phrasing = CATEGORY_QUESTIONS.get(category)
            if not phrasing:
                continue
            spans = row["answers"]["text"]
            question = f"In the {display} agreement, {phrasing}?"

            if spans:
                fragment = gold_fragment(spans[0])
                # Guard against the label bug: a gold string that is not in the
                # source can never be retrieved, and silently caps hit-rate.
                if len(fragment.split()) < 4 or normalise(fragment) not in flat_context:
                    continue
                positives.append({
                    "id": f"cuad_{slug[:40]}_{re.sub(r'[^A-Za-z]+', '', category)}",
                    "matter": MATTER,
                    "type": "extractive",
                    "category": category,
                    "contract": display,
                    "question": question,
                    "expected": spans[0][:300],
                    "answer_any": [fragment[:60]],
                    "gold_contains": fragment,
                })
            else:
                negatives.append({
                    "id": f"cuad_{slug[:40]}_{re.sub(r'[^A-Za-z]+', '', category)}_neg",
                    "matter": MATTER,
                    "type": "negative",
                    "category": category,
                    "contract": display,
                    "question": question,
                    "expected": f"Not present — this contract has no {category} clause.",
                    "answer_any": [],
                    "gold_contains": None,
                })

        rng.shuffle(positives)
        rng.shuffle(negatives)
        keep_pos = max(1, int(per_contract * (1 - negative_ratio)))
        keep_neg = max(1, int(per_contract * negative_ratio))
        questions.extend(positives[:keep_pos])
        questions.extend(negatives[:keep_neg])

    chunks = corpus_chunks(corpus_dir, chunk_size, chunk_overlap)
    questions, shortened, dropped = fit_gold_to_chunks(questions, chunks)

    rng.shuffle(questions)
    out.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")

    n_pos = sum(1 for q in questions if q["type"] == "extractive")
    n_neg = len(questions) - n_pos
    chars = sum(len(by_title[t]["context"]) for t in titles)
    print(f"contracts       : {len(titles)}")
    print(f"corpus          : {corpus_dir}  ({chars:,} chars, {len(chunks):,} chunks)")
    print(f"questions       : {len(questions)}  ({n_pos} extractive, {n_neg} negative)")
    print(f"categories used : {len({q['category'] for q in questions})} of {len(CATEGORY_QUESTIONS)}")
    print(f"gold fitted     : {shortened} shortened to fit a chunk, {dropped} dropped as unreachable")
    print(f"written         : {out}")
    print(f"\nNext:\n  legal-rag ingest-dir {corpus_dir} --matter {MATTER}")
    print(f"  python -m eval.run_eval --questions {out} --label <backend>_cuad")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contracts", type=int, default=60, help="how many contracts to sample")
    ap.add_argument("--per-contract", type=int, default=8, help="questions kept per contract")
    ap.add_argument("--negative-ratio", type=float, default=0.35, help="share of questions that are traps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--out", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--chunk-size", type=int, default=800, help="must match config/config.yaml")
    ap.add_argument("--chunk-overlap", type=int, default=150)
    args = ap.parse_args(argv)

    if not 0.0 <= args.negative_ratio < 1.0:
        sys.exit("--negative-ratio must be in [0, 1)")

    build(args.contracts, args.seed, args.corpus_dir, args.out, args.per_contract,
          args.negative_ratio, args.chunk_size, args.chunk_overlap)


if __name__ == "__main__":
    main()
