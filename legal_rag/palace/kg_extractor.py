from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class LegalEntity:
    name: str
    entity_type: str          # "party" | "date" | "defined_term" | "amount" | "obligation"
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class LegalTriple:
    subject: str
    predicate: str
    obj: str
    valid_from: str | None = None
    source_file: str = ""


# ── Regex patterns ─────────────────────────────────────────────────────────────

# Named companies: "Acme Corp", "XYZ Ltd.", "Acme Corporation", etc.
# Use [ &,.] not \s to avoid matching across newlines.
_COMPANY_RE = re.compile(
    r'\b([A-Z][A-Za-z0-9 &\.]{1,50}'
    r'(?:Incorporated|Corporation|Inc\.?|LLC\.?|Corp\.?|Ltd\.?|LLP\.?|LP\.?|PLC\.?|GmbH|AG|SA|BV|NV|Pty\.?\s*Ltd\.?))'
    r'\b',
    re.MULTILINE,
)

# Defined roles: "the Company", "the Contractor", etc.
_ROLE_RE = re.compile(
    r'\b((?:the\s+)?(?:Client|Contractor|Licensor|Licensee|Company|Vendor|Supplier|'
    r'Employee|Employer|Buyer|Seller|Service\s+Provider|Customer|Partner|Consultant|'
    r'Borrower|Lender|Landlord|Tenant|Franchisor|Franchisee|Disclosing\s+Party|'
    r'Receiving\s+Party|Developer|Publisher|Assignor|Assignee))\b',
    re.I,
)

# "Party A" / "Party B" / "First Party" / "Second Party"
_PARTY_LABEL_RE = re.compile(
    r'\b(Party\s+[A-Z]|First\s+Party|Second\s+Party|Third\s+Party)\b'
)

# Effective date — "effective as of January 1, 2024"
_EFFECTIVE_DATE_RE = re.compile(
    r'(?:effective|entered\s+into|dated?|as\s+of|commenc(?:ing|es?)\s+on?)\s+'
    r'(?:as\s+of\s+)?'
    r'('
    r'\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}'
    r'|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}'
    r'|\d{4}-\d{2}-\d{2}'
    r'|\d{1,2}/\d{1,2}/\d{2,4}'
    r')',
    re.I,
)

# Termination date — "expires on", "terminates on", "shall terminate on"
_TERMINATION_DATE_RE = re.compile(
    r'(?:expir(?:es?|ing)|terminat(?:es?|ing)|end(?:s|ing)?)\s+(?:on\s+)?'
    r'('
    r'\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}'
    r'|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}'
    r'|\d{4}-\d{2}-\d{2}'
    r')',
    re.I,
)

# Defined terms: "Agreement" means ..., "Services" shall mean ...
_DEFINED_TERM_RE = re.compile(
    r'"([^"]{2,60})"\s+(?:means?|shall\s+mean|refers?\s+to|is\s+defined\s+as)\s+'
    r'([^\.;]{10,300})',
    re.I,
)

# Monetary amounts: $10,000, USD 5 million, etc.
_MONEY_RE = re.compile(
    r'\$\s*[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|thousand))?'
    r'|\b[\d,]+(?:\.\d{2})?\s*(?:USD|EUR|GBP|AUD|CAD)\b'
    r'|\b[\d,]+(?:\.\d{2})?\s*(?:dollars?|euros?|pounds?)\b',
    re.I,
)

# Obligations: "<Subject> shall/must <verb phrase>"
_OBLIGATION_RE = re.compile(
    r'((?:the\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+'
    r'(?:shall|must|will|agrees?\s+to|is\s+required\s+to)\s+'
    r'([^\.;]{10,150})',
    re.I,
)


# ── Main extractor ─────────────────────────────────────────────────────────────

def extract_entities(
    text: str,
    filename: str = "",
    matter: str = "",
) -> tuple[list[LegalEntity], list[LegalTriple]]:
    """
    Extract legal entities and relationships from a single text chunk.

    Returns (entities, triples).
    Entities go to KnowledgeGraph.add_entity().
    Triples go to KnowledgeGraph.add_triple().
    """
    entities: list[LegalEntity] = []
    triples: list[LegalTriple] = []
    seen: set[str] = set()

    def _add_entity(name: str, etype: str, attrs: dict | None = None) -> bool:
        key = f"{etype}::{name.lower()}"
        if key in seen or len(name) < 3:
            return False
        seen.add(key)
        entities.append(LegalEntity(name=name, entity_type=etype, attributes=attrs or {}))
        return True

    # ── Parties ───────────────────────────────────────────────────────────────

    for m in _COMPANY_RE.finditer(text):
        name = m.group(1).strip().rstrip(",")
        if _add_entity(name, "party") and matter:
            triples.append(LegalTriple(
                subject=name, predicate="party_to",
                obj=matter, source_file=filename,
            ))

    for m in _ROLE_RE.finditer(text):
        name = m.group(1).strip()
        if _add_entity(name, "party") and matter:
            triples.append(LegalTriple(
                subject=name, predicate="party_to",
                obj=matter, source_file=filename,
            ))

    for m in _PARTY_LABEL_RE.finditer(text):
        name = m.group(1).strip()
        if _add_entity(name, "party") and matter:
            triples.append(LegalTriple(
                subject=name, predicate="party_to",
                obj=matter, source_file=filename,
            ))

    # ── Effective date ────────────────────────────────────────────────────────

    m = _EFFECTIVE_DATE_RE.search(text)
    if m:
        date_str = m.group(1).strip()
        _add_entity(date_str, "date", {"date_type": "effective"})
        if matter:
            triples.append(LegalTriple(
                subject=matter, predicate="effective_from",
                obj=date_str, valid_from=date_str, source_file=filename,
            ))

    # ── Termination date ──────────────────────────────────────────────────────

    m = _TERMINATION_DATE_RE.search(text)
    if m:
        date_str = m.group(1).strip()
        _add_entity(date_str, "date", {"date_type": "termination"})
        if matter:
            triples.append(LegalTriple(
                subject=matter, predicate="terminates_on",
                obj=date_str, source_file=filename,
            ))

    # ── Defined terms ─────────────────────────────────────────────────────────

    for m in _DEFINED_TERM_RE.finditer(text):
        term = m.group(1).strip()
        definition = m.group(2).strip()[:300]
        _add_entity(term, "defined_term", {"definition": definition, "source": filename})

    # ── Monetary amounts ──────────────────────────────────────────────────────

    #   Monetary amounts 
    for m in _MONEY_RE.finditer(text):
        amount = m.group(0).strip()
        
        # Extract a 100-char window around the amount to identify its context
        start_idx = max(0, m.start() - 100)
        end_idx = min(len(text), m.end() + 100)
        context_window = text[start_idx:end_idx].lower()
        
        context_type = "amount"
        if "liability cap" in context_window or "aggregate liability" in context_window:
            context_type = "liability_cap"
        elif "fee" in context_window or "subscription" in context_window:
            context_type = "fee"
        elif "salary" in context_window or "remuneration" in context_window:
            context_type = "salary"
        elif "rent" in context_window:
            context_type = "rent"
        elif "deposit" in context_window:
            context_type = "deposit"
            
        # Add the entity, and explicitly link it to the matter if context is found
        is_new = _add_entity(amount, "amount", {"context": context_type, "source": filename})
        if is_new and matter and context_type != "amount":
            triples.append(LegalTriple(
                subject=matter,
                predicate=f"has_{context_type}",
                obj=amount,
                source_file=filename,
            ))

    return entities, triples


def summarise_extractions(entities: list[LegalEntity], triples: list[LegalTriple]) -> dict:
    """Return a quick count summary for logging."""
    by_type: dict[str, int] = {}
    for e in entities:
        by_type[e.entity_type] = by_type.get(e.entity_type, 0) + 1
    return {
        "total_entities": len(entities),
        "total_triples": len(triples),
        "by_type": by_type,
    }
