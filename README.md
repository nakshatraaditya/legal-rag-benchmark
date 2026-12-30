# Legal RAG — Offline Document Assistant

**Fully offline. Nothing leaves your machine.**

Ask questions about confidential legal documents (NDAs, contracts, agreements) without uploading them to any cloud service. Retrieval runs on a swappable backend and any local LLM of your choice.

The more interesting half of this project is the evaluation: retrieval backends compared on 60 real, lawyer-annotated contracts (7,023 chunks, 262 scored questions) from the CUAD dataset, with confidence intervals and paired significance tests. Most of the headline results are **negative**, and they are reported as such.

---

## Retrieval backends

Legal documents are hard for RAG because near-identical clauses repeat within a contract and across a corpus. Retrieving *a* liability cap is easy; retrieving *the right one* is the problem.

Set `retrieval.backend` in `config/config.yaml`:

| Backend | Approach |
|---|---|
| `flat` | Dense vector search (ChromaDB + all-MiniLM-L6-v2) — **default** |
| `hybrid` | Dense + BM25 fused with Reciprocal Rank Fusion |
| `rerank` | Dense shortlist rescored by a cross-encoder |
| `langchain` | LangChain's `Chroma` vector store with `HuggingFaceEmbeddings`, out of the box |
| `palace` | [MemPalace](https://github.com/MemPalace/mempalace) topic rooms + knowledge graph |

Every backend returns the same hit shape and reports **cosine similarity** as `score`, so one `min_score` threshold and one eval harness work across all five. `tests/test_retriever_contract.py` runs every backend through the same parametrized suite, so a backend that returns a raw distance, or forgets to scope by matter, fails immediately.

Each backend writes to its own ChromaDB collection, so **re-ingest after switching backends**.

---

## Benchmark: CUAD

[CUAD](https://www.atticusprojectai.org/cuad) is 510 real commercial contracts with ~13k clause annotations from lawyers, each carrying an exact character span. `eval/build_cuad.py` samples 60 contracts from its 408-contract training split, writes a natural question per clause category, and takes gold labels straight from the expert spans — so labels cannot be fitted to whatever the retriever happens to return. Half of CUAD's rows have *no* answer because the clause is genuinely absent, supplying hundreds of real hallucination traps.

```bash
pip install -e ".[eval]"
python eval/build_cuad.py --contracts 60 --seed 0
legal-rag ingest-dir eval/corpus_cuad --matter cuad
python -m eval.run_eval --questions eval/questions_cuad.jsonl --label flat_cuad --retrieval-only
```

Default build: 60 contracts, 7,023 chunks, 382 questions (262 extractive, 120 traps) across all 41 categories. Every question targets one shared matter, so retrieval must find the right clause in the right contract out of the whole corpus.

### Retrieval results

262 gold labels over 236 distinct questions (a contract can have several labelled spans for one clause type), `top_k=7`, 95% Wilson intervals. Comparisons use exact McNemar, since every backend answers the same questions.

| Configuration | hit@7 | MRR@7 |
|---|---|---|
| **flat (MiniLM)** | **31.7%** [26.3%, 37.5%] | 0.146 |
| langchain | 31.7% [26.3%, 37.5%] | 0.146 |
| BGE-base + bge-reranker | 31.3% [26.0%, 37.1%] | **0.188** |
| two-stage document routing | 30.9% [25.6%, 36.8%] | — |
| rerank (ms-marco cross-encoder) | 27.9% [22.8%, 33.6%] | 0.150 |
| BGE-base embeddings | 27.9% [22.8%, 33.6%] | 0.135 |
| hybrid (RRF) | 26.7% [21.7%, 32.4%] | 0.134 |

Per-question results for `flat`, `langchain` and `hybrid` are saved in `eval/results_*_cuad.json`, and `tests/test_retrieval_only.py` checks them against this table. They come from a December 2026 re-run that used the ONNX build of the same MiniLM model and matched the original figures. The BGE, cross-encoder and document-routing rows are from the original run only: their per-question results were not saved, and the document-routing code is not in this repo.

`palace` has not been measured on CUAD, only on the synthetic corpus below.

### What this measured

**Four alternatives to plain dense search failed to beat it.** RRF hybrid is worse (p=0.029, not corrected for making several comparisons, so treat it as suggestive). MS-MARCO reranking is worse. BGE with its matched reranker ties at ~200× the query latency. Two-stage document routing ties. On this corpus, retrieval architecture is not the lever — every variation redistributes the same similarity signal.

**LangChain's stock retriever is identical to the hand-built dense backend.** Not similar — paired McNemar found **zero discordant questions out of 262**. The custom dense code buys nothing over the framework default.

**The ceiling is recall, not ranking.** flat reaches 31.7% @7, 40.1% @20, 50.0% @50; BGE reaches 56.5% @50 (significantly better at depth, p=0.040). Roughly half the time the correct clause is not in a 50-candidate shortlist at all, and no reranker can recover what retrieval never surfaced.

**The eval set is underpowered for small differences.** Detecting a 2.5-point gap at this baseline needs ~5,500 questions; 5 points needs ~1,400; 10 points needs ~364. There are 262. `eval/compare_backends.py` prints the required sample size whenever a comparison fails significance.

### Label integrity

Gold spans are validated against the **chunked** corpus, not the raw text. A label that straddles a chunk boundary can never be retrieved and silently caps hit-rate for every backend — indistinguishable from a retrieval failure. The builder shortens such labels until they fit inside one chunk, drops the rest, and reports both counts, leaving a provable 100% ceiling. Enforced by `tests/test_build_cuad.py`.

### Known limitations

- **Absolute numbers are phrasing-dependent.** All 262 questions come from 41 fixed templates. A 16-question pilot with hand-written phrasings moved individual clauses by up to 18 rank positions and scored +12.5 points overall — directionally interesting but far too small to conclude (p=0.73). Read 31.7% as "answers a third of *these templated* questions", not as a general capability. Backend comparisons are unaffected, being paired on identical questions.
- **Answer accuracy on CUAD is unmeasured.** Only retrieval has been evaluated on real contracts.
- **`hybrid` keeps its BM25 index in memory.** The index for each matter is built on the first query and reused until chunks are added or removed (previously it was rebuilt on every query, O(corpus) per search). Memory grows with the corpus; a very large deployment would want a persistent sparse index instead.

---

## Synthetic corpus results (superseded)

Measured on five generated contracts with `chunk_size: 800`, **before** the chunking fix below. Kept only as the project's end-to-end answer-accuracy evidence; not comparable to the CUAD numbers. The corpus turned out too easy to separate the backends — every one scores at ceiling on the MSA set.

| Backend | contracts acc. (42q) | MSA acc. (17q) | traps |
|---|---|---|---|
| flat | 95.0% | 100% | 100% |
| hybrid | 97.5% | 100% | 100% |
| langchain | 95.0% | 100% | 100% |
| palace | 92.5% | 100% | 100% |

`palace` uses a patched wrapper storing original chunk text alongside the AAAK-compressed form, so it reflects MemPalace's rooms and knowledge graph but bypasses its context compression — not stock MemPalace.

---

## Chunking

The embedding model's real token limit governs chunk size. `all-MiniLM-L6-v2` encodes **256 tokens**; an earlier version of this project targeted 800 "tokens" estimated as `len(text) // 4`, which meant **40% of every corpus was silently truncated** — stored in ChromaDB, never embedded, therefore unretrievable. Fixing it improved `flat` on CUAD from 26.3% to 31.7%.

Chunk sizes are now measured with the embedder's own tokenizer (`legal_rag/ingest/tokens.py`), capped at the model's `max_seq_length`, and oversized paragraphs split by sentence then by word so no clause can exceed the limit.

## Sample documents

`samples/` holds five synthetic contracts (NDA, MSA, lease, SaaS and employment agreements) used for the synthetic-corpus results and for trying the app:

```bash
legal-rag ingest-dir samples --matter demo
legal-rag query "What is the liability cap for Module A?" --matter demo
```

## Web UI safety

`legal-rag serve` binds to `127.0.0.1` by default. Uploads are capped (`LEGAL_RAG_MAX_UPLOAD_MB`, default 50) and stripped of any directory components; ingest errors are logged locally instead of echoed to the browser; `top_k` is validated (1-50); wiping every matter requires an explicit `{"all": true}`; and state-changing requests carrying another site's `Origin` header are refused, so a web page open in the same browser cannot upload to or clear your local store. Every request must also carry a trusted `Host` (`localhost`, `127.0.0.1`, `[::1]`, the `--host` you bind, or names in `LEGAL_RAG_ALLOWED_HOSTS`, comma-separated), which blocks DNS-rebinding pages. If you bind `0.0.0.0` to reach the UI from another machine, list the name you will browse to in `LEGAL_RAG_ALLOWED_HOSTS`.

## Grounding

Retrieval alone cannot tell "no such clause" from "a similar clause elsewhere". Asking for a provision the contract does not contain still retrieves near-identical clauses from elsewhere, all above `min_score`. The prompt requires the model to confirm the excerpts cover the exact module, schedule, or party asked about, and to name what they do cover instead of substituting. On the synthetic traps this took the then-default backend from 1/4 to 4/4.

---

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Tests use a hashing embedder, so they need no model download and no network. `tests/` covers the shared retriever contract, the eval scorer, the CUAD label builder, and the statistics module — the last because it decides every published number, and is checked against textbook values (z(0.975)=1.959964, Wilson 50/100 = (0.4038, 0.5962), a hand-computed McNemar p of 0.03857).

> **Known environment issue:** in some virtualenvs `import chromadb` takes several minutes on first call, which makes the first ChromaDB-touching test appear to hang. Every subsequent one costs ~0.01s. This is an import-time problem in the dependency, not in the test suite.

---

## Quick Start

### 1. Install

```bash
bash setup.sh
source .venv/bin/activate
```

### 2. Configure your LLM

Edit `config/config.yaml`. Pick one:

**Ollama (recommended)**
```bash
# Install Ollama from https://ollama.com, then:
ollama pull llama3
# config.yaml: backend: "ollama"
```

**LM Studio / Jan (OpenAI-compatible)**
```bash
# Start LM Studio or Jan, load any model
# config.yaml: backend: "openai_compat", base_url: "http://localhost:1234/v1"
```

**LlamaCpp (direct GGUF)**
```bash
pip install llama-cpp-python
# Download a .gguf model, set model_path in config.yaml
# config.yaml: backend: "llamacpp"
```

### 3. Ingest documents

```bash
# Single file
legal-rag ingest contract.pdf --matter acme_nda

# Whole folder
legal-rag ingest-dir ./contracts/ --matter merger_2026

# Supported formats: .pdf .docx .txt
```

### 4. Ask questions

```bash
legal-rag query "What are the termination conditions?"
legal-rag query "Who are the parties?" --matter acme_nda
```

### 5. Web UI

```bash
legal-rag serve
# Open: http://localhost:8000
```

Drag-and-drop upload, streaming responses, per-matter filtering.

---

## CLI Reference

```
legal-rag init              Check dependencies and print setup guide
legal-rag ingest <file>     Ingest a PDF, DOCX, or TXT file
legal-rag ingest-dir <dir>  Ingest all files in a directory
legal-rag query "<question>"  Ask a question (supports streaming)
legal-rag summarise <file>  Summarise a document without storing it
legal-rag status            Show index stats and LLM connectivity
legal-rag serve             Start the web UI
```

Options for `ingest` / `query`: `--matter <name>`, `--config <path>`

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                         Legal RAG                              │
│                                                                │
│  ┌─────────────┐    ┌───────────────────────────────────────┐  │
│  │  File Input  │    │       Retrieval backend                │  │
│  │  PDF / DOCX  │──▶│  flat | hybrid | rerank |              │  │
│  │  TXT         │    │  langchain | palace                   │  │
│  └─────────────┘    │  ChromaDB (vector) + SQLite (KG)      │  │
│         │           └──────────────┬────────────────────────┘  │
│  ┌──────▼──────┐                   │ top-k chunks, scored by    │
│  │   Chunker   │                   │ cosine similarity and      │
│  │ legal-aware │                   │ filtered by min_score      │
│  └─────────────┘                   │                            │
│                                    ▼                            │
│                        ┌──────────────────────┐                │
│                        │   LLM Abstraction     │                │
│                        │  Ollama / LlamaCpp /  │                │
│                        │  OpenAI-compat        │                │
│                        └──────────┬───────────┘                │
│                                   │                             │
│                    ┌──────────────▼──────────┐                 │
│                    │   Answer + Citations     │                 │
│                    │  CLI  |  Web UI          │                 │
│                    └─────────────────────────┘                 │
└────────────────────────────────────────────────────────────────┘
```

**Key properties:**
- Embeddings, retrieval, and generation all run locally; document text is never uploaded. Hugging Face libraries may still check for model updates at start-up, so set `HF_HUB_OFFLINE=1` after the first run for no network calls at all
- Retrieval scoped to the queried matter, swappable between five benchmarked backends
- Citations in every answer (file + section)
- Confidentiality by design: no API keys, no telemetry, no cloud

---

## Requirements

- Python 3.10+
- One of: Ollama, LM Studio, Jan, LlamaCpp (for LLM inference)
- ~500MB disk for the sentence-transformers model (downloaded once, then offline)
- No GPU required

---

## Privacy

- `config/config.yaml` — LLM and index settings (no secrets by default)
- `~/.legal_rag/palace/` — all ingested document chunks (local only)
- Web UI binds to `127.0.0.1` by default — not reachable from other machines

---

## License

MIT
