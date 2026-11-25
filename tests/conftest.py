import pytest

LEAVE = """# Leave Policy

## Annual Leave

All shore staff are entitled to 25 working days of paid annual leave per calendar year. Leave must be requested at
least 14 days in advance. Up to 5 unused days may be carried over into the next year.

## Sick Leave

A medical certificate is required after 3 consecutive days of sickness absence. Sick pay is 100% for the first 10 days.
"""
TRAVEL = """# Travel and Expenses

## Hotel limits

Hotel stays are reimbursed up to USD 180 per night in Europe. Receipts are mandatory for every expense claim.

## Claims

Expense claims must be submitted within 30 days of the trip.
"""
CATALOG = "part_no,description,unit_price_usd,lead_time_days\nP-1001,Fuel filter,45.5,14\nP-1002,Oil seal,12,7\n"

REQ = {
    "brief": "Build an HR policy assistant for shore staff. It answers questions on annual leave and travel expenses. "
             "It must also answer payroll tax questions.",
    "scope": "HR policy questions for shore staff", "audience": "Shore staff", "tone": "Professional",
    "must_answer_topics": ["annual leave", "travel expenses", "payroll tax"],
    "must_refuse_topics": ["legal advice"], "capabilities": [], "escalation": "Email hr@example.com",
    "constraints": ["Answer only from the provided documents."], "interview": [],
}
GROUND = {"gaps": ["payroll tax"], "topics": []}


@pytest.fixture
def kb_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "leave.md").write_text(LEAVE)
    (d / "travel.md").write_text(TRAVEL)
    return d


@pytest.fixture
def kb_dir_csv(kb_dir):
    (kb_dir / "catalog.csv").write_text(CATALOG)
    return kb_dir


def _big_texts():
    nouns = ["hotel", "taxi", "meal", "laptop", "phone", "training"]
    a = "# Travel and Expenses\n\n" + "\n\n".join(
        f"## {n.title()} costs\n\nThe {n} allowance for shore staff on business trips is USD {50 + 10 * i} per day and the "
        f"claim must be filed within {5 + i} days of the trip. Receipts are mandatory for every claim." for i, n in enumerate(nouns))
    kinds = ["annual", "sick", "parental", "study", "compassionate", "unpaid"]
    b = "# Leave Policy\n\n" + "\n\n".join(
        f"## {k.title()} leave\n\nShore staff are entitled to {10 + i} working days of {k} leave per year. Requests need "
        f"{3 + i} days notice and manager approval is mandatory." for i, k in enumerate(kinds))
    topics = ["gift", "conflict", "harassment", "safety", "data", "bribery"]
    c = "# Code of Conduct\n\n" + "\n\n".join(
        f"## {t.title()} rule\n\nShore staff must report any {t} incident within {24 + i} hours to the compliance office; "
        f"failure to report is mandatory grounds for disciplinary action." for i, t in enumerate(topics))
    return {"travel.md": a, "leave.md": b, "conduct.md": c}


@pytest.fixture
def big_corpus(tmp_path):
    """3 prose docs (18 paragraphs, shared vocabulary) + a small CSV catalogue."""
    from forgeai.docs import chunk_documents, load_documents
    d = tmp_path / "big"
    d.mkdir()
    for name, text in _big_texts().items():
        (d / name).write_text(text)
    (d / "catalog.csv").write_text("part_no,description,unit_price_usd,lead_time_days,supplier\n" + "\n".join(
        f"P-{1000 + i},Part number {i} filter,{10 + 7 * i}.5,{3 + i},Supplier{i % 3}" for i in range(8)))
    docs = load_documents(d)
    return docs, chunk_documents(docs, 60, 10)
