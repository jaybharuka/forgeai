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
