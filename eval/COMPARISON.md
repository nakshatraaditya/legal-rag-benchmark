# Retrieval evaluation: langchain vs meta

Dataset: 42 labelled questions over 4 contracts (40 extractive + 2 hallucination traps). top_k=7.

| Metric | langchain | meta | Delta |
|---|---|---|---|
| Retrieval hit-rate | 95.0% | 97.5% | +2.5 pts |
| Retrieval MRR | 0.876 | 0.895 | +0.019 |
| Answer accuracy | 95.0% | 97.5% | +2.5 pts |
| Hallucination avoidance | 100.0% | 100.0% | +0.0 pts |
| Median latency (s) | 5.69s | 7.85s | +2.16s |

**Relative hit-rate change (meta vs langchain): +2.6%**

Paired McNemar on answer accuracy: p = 1.0000 (NOT significant at 0.05), difference +2.4% [+0.0%, +7.1%] over 42 shared questions.

## Where the backends differed (7 questions)

- `employment_test_01` — Who is the employer?
  - langchain: correct=True, rank=1
  - meta: correct=True, rank=3
- `employment_test_04` — When does the employment start?
  - langchain: correct=True, rank=1
  - meta: correct=True, rank=2
- `lease_test_01` — Who is the landlord?
  - langchain: correct=True, rank=2
  - meta: correct=True, rank=1
- `lease_test_02` — Who is the tenant?
  - langchain: correct=True, rank=3
  - meta: correct=True, rank=1
- `lease_test_03` — What is the address of the premises?
  - langchain: correct=True, rank=2
  - meta: correct=True, rank=1
- `lease_test_04` — When does the lease commence?
  - langchain: correct=True, rank=5
  - meta: correct=True, rank=4
- `lease_test_05` — What is the term of the lease?
  - langchain: correct=False, rank=0
  - meta: correct=True, rank=5
