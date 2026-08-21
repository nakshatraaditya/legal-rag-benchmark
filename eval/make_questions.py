"""
Build the Legal RAG evaluation question set from the four synthetic contracts.

Each question carries everything the harness needs to score automatically:
  matter        - which ingested matter to search
  question      - the natural-language query
  expected      - the canonical correct answer (for display / LLM judge)
  answer_any    - answer is CORRECT if any of these substrings appears (lowercased)
  gold_contains - a distinctive phrase the RIGHT chunk contains; used for
                  retrieval hit-rate / MRR (None for negative questions)
  gold_section  - human-readable label of the clause that holds the answer
  type          - "extractive" (fact is in the doc) or "negative" (fact is NOT
                  in the doc; the correct behaviour is to decline, not invent)

Run:  python eval/make_questions.py   ->  writes eval/questions.jsonl
"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "questions.jsonl"

Q: list[dict] = []


def add(matter, question, expected, answer_any, gold_contains, gold_section, type="extractive"):
    Q.append({
        "id": f"{matter}_{len([q for q in Q if q['matter'] == matter]) + 1:02d}",
        "matter": matter,
        "question": question,
        "expected": expected,
        "answer_any": answer_any,
        "gold_contains": gold_contains,
        "gold_section": gold_section,
        "type": type,
    })


# ── Mutual NDA (matter: nda_test) ────────────────────────────────────────────
add("nda_test", "Who are the parties to this agreement?",
    "Northwind Analytics Ltd and Brightwater Software Ltd",
    ["northwind", "brightwater"], "Northwind Analytics Ltd", "Parties and Effective Date")
add("nda_test", "What is the effective date of the agreement?",
    "15 March 2026", ["15 march 2026"], "15 March 2026", "Parties and Effective Date")
add("nda_test", "How long does the agreement last?",
    "Three years", ["three (3) years", "3 years", "three years"], "three (3) years", "Term and Survival")
add("nda_test", "How long do the confidentiality obligations survive after disclosure?",
    "Five years from disclosure", ["five (5) years", "5 years", "five years"],
    "five (5) years", "Term and Survival")
add("nda_test", "What notice is required to terminate the agreement?",
    "30 days written notice", ["thirty (30) days", "30 days", "thirty days"],
    "thirty (30) days", "Termination")
add("nda_test", "Which law governs this agreement?",
    "England and Wales", ["england and wales"], "England and Wales", "Governing Law and Jurisdiction")
add("nda_test", "What is the purpose of the agreement?",
    "To explore a potential commercial collaboration on a shared data analytics platform",
    ["data analytics", "collaboration"], "shared data analytics platform", "Purpose")
add("nda_test", "What is the monthly subscription fee under this agreement?",
    "Not specified — this NDA contains no subscription fee.",
    ["not specified", "no ", "does not", "not stated", "not mentioned", "not contain", "no monthly"],
    None, None, type="negative")

# ── Employment (matter: employment_test) ─────────────────────────────────────
add("employment_test", "Who is the employer?",
    "Meridian Logistics Ltd", ["meridian logistics"], "Meridian Logistics Ltd", "Parties and Commencement")
add("employment_test", "Who is the employee?",
    "Priya Chandra", ["priya chandra"], "Priya Chandra", "Parties and Commencement")
add("employment_test", "What is the employee's job title?",
    "Senior Data Analyst", ["senior data analyst"], "Senior Data Analyst", "Job Title and Duties")
add("employment_test", "When does the employment start?",
    "1 April 2026", ["1 april 2026"], "1 April 2026", "Parties and Commencement")
add("employment_test", "What is the annual salary?",
    "£52,000", ["52,000"], "52,000", "Salary")
add("employment_test", "How long is the probationary period?",
    "Six months", ["six (6) months", "6 months", "six months"], "six (6) months", "Probationary Period")
add("employment_test", "How many hours per week is the normal working week?",
    "37.5 hours", ["37.5"], "37.5 hours per week", "Hours of Work")
add("employment_test", "How many days of paid annual leave is the employee entitled to?",
    "25 days", ["25 days"], "25 days", "Holiday Entitlement")
add("employment_test", "How much notice must the employee give to resign after probation?",
    "One month", ["one (1) month", "1 month", "one month"], "one (1) month", "Notice of Termination")
add("employment_test", "How much notice must the employer give to terminate after probation?",
    "Three months", ["three (3) months", "3 months", "three months"], "three (3) months", "Notice of Termination")
add("employment_test", "How long is the post-termination non-solicitation restriction?",
    "Six months", ["six (6) months", "6 months", "six months"],
    "six (6) months", "Post-Termination Restrictions")
add("employment_test", "Which law governs this contract?",
    "England and Wales", ["england and wales"], "England and Wales", "Governing Law")

# ── SaaS (matter: saas_test) ─────────────────────────────────────────────────
add("saas_test", "Who is the provider?",
    "CloudNimbus Technologies Ltd", ["cloudnimbus"], "CloudNimbus Technologies Ltd",
    "Parties and Effective Date")
add("saas_test", "Who is the customer?",
    "Harbourview Retail Group Ltd", ["harbourview"], "Harbourview Retail Group Ltd",
    "Parties and Effective Date")
add("saas_test", "What is the effective date?",
    "1 February 2026", ["1 february 2026"], "1 February 2026", "Parties and Effective Date")
add("saas_test", "What is the initial subscription term?",
    "Twelve months", ["twelve (12) months", "12 months", "twelve months"],
    "twelve (12) months", "Subscription Term and Renewal")
add("saas_test", "What is the monthly subscription fee?",
    "£2,400 per month", ["2,400"], "2,400 per month", "Fees and Payment")
add("saas_test", "When is payment due after the invoice date?",
    "Within 30 days", ["thirty (30) days", "30 days", "thirty days"], "thirty (30) days", "Fees and Payment")
add("saas_test", "What is the guaranteed uptime / service availability?",
    "99.9%", ["99.9"], "99.9%", "Service Levels")
add("saas_test", "What notice is required to terminate for convenience?",
    "60 days written notice", ["sixty (60) days", "60 days", "sixty days"], "sixty (60) days", "Termination")
add("saas_test", "What is the cap on each party's liability?",
    "The total fees paid in the preceding twelve months",
    ["twelve (12) months", "12 months", "fees paid"], "total fees paid by the Customer", "Limitation of Liability")
add("saas_test", "Which law governs this agreement?",
    "Scotland", ["scotland", "scottish"], "Scotland", "Governing Law")
add("saas_test", "How many days of paid holiday does this agreement grant?",
    "Not specified — a SaaS agreement contains no holiday entitlement.",
    ["not specified", "no ", "does not", "not stated", "not mentioned", "not contain"],
    None, None, type="negative")

# ── Commercial Lease (matter: lease_test) ────────────────────────────────────
add("lease_test", "Who is the landlord?",
    "Kingsgate Properties Ltd", ["kingsgate"], "Kingsgate Properties Ltd", "Parties and Premises")
add("lease_test", "Who is the tenant?",
    "Emberline Coffee Ltd", ["emberline"], "Emberline Coffee Ltd", "Parties and Premises")
add("lease_test", "What is the address of the premises?",
    "Unit 4, 88 Canalside Way, Birmingham", ["canalside way", "unit 4"],
    "Unit 4, 88 Canalside Way", "Parties and Premises")
add("lease_test", "When does the lease commence?",
    "1 May 2026", ["1 may 2026"], "1 May 2026", "Term")
add("lease_test", "What is the term of the lease?",
    "Five years", ["five (5) years", "5 years", "five years"], "five (5) years", "Term")
add("lease_test", "What is the annual rent?",
    "£36,000", ["36,000"], "36,000", "Rent")
add("lease_test", "How often is the rent reviewed?",
    "Every two years", ["every two (2) years", "2 years", "two years"], "every two (2) years", "Rent Review")
add("lease_test", "What is the rent deposit?",
    "£9,000", ["9,000"], "9,000", "Deposit")
add("lease_test", "When can the tenant break the lease and with what notice?",
    "On the third anniversary, with six months' notice",
    ["third anniversary", "six (6) months", "6 months"], "third anniversary", "Break Clause")
add("lease_test", "What is the permitted use of the premises?",
    "A café and coffee shop", ["caf", "coffee shop"], "coffee shop", "Permitted Use")
add("lease_test", "Which law governs this lease?",
    "England and Wales", ["england and wales"], "England and Wales", "Governing Law")


def main():
    with OUT.open("w", encoding="utf-8") as f:
        for q in Q:
            f.write(json.dumps(q) + "\n")
    by_matter: dict[str, int] = {}
    negatives = 0
    for q in Q:
        by_matter[q["matter"]] = by_matter.get(q["matter"], 0) + 1
        if q["type"] == "negative":
            negatives += 1
    print(f"Wrote {len(Q)} questions -> {OUT}")
    for m, n in by_matter.items():
        print(f"  {m}: {n}")
    print(f"  (of which {negatives} negative / hallucination-trap questions)")


if __name__ == "__main__":
    main()
