from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore")

EVAL_DIR = Path(__file__).parent
QUESTIONS = EVAL_DIR / "questions.jsonl"


def load_questions():
    return [json.loads(ln) for ln in QUESTIONS.read_text().splitlines() if ln.strip()]


def build_samples(rag, k):
    samples = []
    for q in load_questions():
        if q["type"] == "negative":
            continue
        hits = rag.palace.search(q["question"], top_k=k, matter=q["matter"])
        contexts = [(h.get("document") or h.get("text") or "") for h in hits]
        res = rag.query(q["question"], matter=q["matter"])
        samples.append({
            "user_input": q["question"],
            "response": res.get("answer", ""),
            "retrieved_contexts": contexts,
            "reference": q["expected"],
        })
    return samples


def main():
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    from legal_rag.retrieval.retriever import LegalRAG

    rag = LegalRAG()
    k = rag.cfg.get("retrieval", {}).get("top_k", 7)

    llm = LangchainLLMWrapper(ChatOllama(model="llama3", temperature=0))
    emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model="nomic-embed-text"))

    samples = build_samples(rag, k)
    dataset = EvaluationDataset.from_list(samples)

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=emb),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=emb)
    print("\nRagas scores:\n")
    print(result)

    out = EVAL_DIR / "ragas_results.json"
    try:
        out.write_text(json.dumps(result.to_pandas().mean(numeric_only=True).to_dict(), indent=2))
        print(f"\nWrote {out.name}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
