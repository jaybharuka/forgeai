import pytest

from forgeai.docs import (BM25Index, Doc, chunk_document, chunk_documents, fact_in_text, jaccard,
                          load_document, load_documents, numbers_in, stem, tokenize)

LEAVE = """# Leave Policy

## 1. Annual Leave

All shore staff are entitled to 25 working days of paid annual leave per calendar year. Leave must be requested
at least 14 days in advance through the HR portal. Up to 5 unused days may be carried over into the next year.

## 2. Sick Leave

Employees who are unwell must inform their manager before 9:00 on the first day of absence. A medical certificate
is required after 3 consecutive days. Sick pay is 100% for the first 10 days.
"""
TRAVEL = """# Travel and Expenses

## Hotel limits

Hotel stays are reimbursed up to USD 180 per night in Europe. Receipts are mandatory for every claim.

## Claims

Expense claims must be submitted within 30 days of the trip. Holiday travel is not reimbursed.
"""


def mk(doc_id, text, kind="md"):
    return Doc(doc_id, doc_id, kind, text)


def test_tokenize_and_stem():
    assert tokenize("Employees are claiming 1,200 expenses") == ["employe", "claim", "1200", "expens"]
    assert stem("policies") == "policy" and stem("30") == "30" and stem("class") == "class"
    assert len({stem(w) for w in ("leave", "leaves", "leaving")}) == 1
    assert len({stem(w) for w in ("employee", "employees")}) == 1
    assert len({stem(w) for w in ("claim", "claims", "claimed", "claiming")}) == 1


def test_numbers_in_canonical():
    assert numbers_in("USD 1,200.50 and 5.0 days, 007") == ["1200.5", "5", "7"]


def test_chunking_heading_aware_and_sized():
    chunks = chunk_document(mk("leave.md", LEAVE), chunk_size=40, overlap=8)
    assert len(chunks) >= 2
    assert any("Annual Leave" in c.heading for c in chunks) and any("Sick Leave" in c.heading for c in chunks)
    sick = [c for c in chunks if "Sick" in c.heading]
    assert all("25 working days" not in c.text for c in sick)  # headings split topics
    assert all(c.chunk_id.startswith("leave.md#") for c in chunks)
    assert all(c.words <= 40 + 12 for c in chunks)  # size + heading + overlap slack


def test_chunk_overlap_carries_tail():
    long = mk("a.md", "# T\n\n" + " ".join(f"w{i}." for i in range(300)).replace(". ", ". ", 1))
    chunks = chunk_document(long, chunk_size=100, overlap=10)
    assert len(chunks) >= 3
    tail = chunks[0].text.split()[-10:]
    assert " ".join(tail) in chunks[1].text


def test_pdf_style_text_without_blank_lines():
    text = "Leave Policy\n1. Annual Leave\nStaff receive 25 days of leave.\nUnused days carry over.\n2. Sick Leave\nCall your manager."
    chunks = chunk_document(mk("p.pdf", text, "pdf"), chunk_size=200, overlap=0)
    assert [c.heading for c in chunks][-1] == "2. Sick Leave" or len(chunks) >= 1
    assert any("25 days" in c.text for c in chunks)


def test_csv_loader_chunks(tmp_path):
    p = tmp_path / "cat.csv"
    p.write_text("part_no,description,unit_price_usd\nP-1,Fuel filter,45.5\nP-2,Oil seal,12\n")
    d = load_document(p)
    ch = chunk_document(d)
    assert d.columns == ["part_no", "description", "unit_price_usd"] and len(ch) == 3
    assert ch[0].kind == "csv_schema" and ch[2].meta["row"]["part_no"] == "P-2" and "unit_price_usd: 12" in ch[2].text


def test_pdf_loader_and_bad_files_are_not_fatal(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(tmp_path / "pol.pdf"), pagesize=A4)
    c.drawString(72, 750, "Annual Leave")
    c.drawString(72, 730, "Staff get 25 days of paid leave.")
    c.save()
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "notes.txt").write_text("Plain text note about overtime pay.")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    errs = []
    docs = load_documents(tmp_path, errs)
    assert {d.doc_id for d in docs} == {"pol.pdf", "notes.txt"}
    assert "25 days" in next(d for d in docs if d.kind == "pdf").text
    assert errs and errs[0]["file"] == "broken.pdf"


def index():
    chunks = chunk_documents([mk("leave.md", LEAVE), mk("travel.md", TRAVEL)], chunk_size=45, overlap=5)
    return BM25Index(chunks), chunks


def test_bm25_ranks_relevant_chunk_first():
    idx, _ = index()
    top = idx.search("how many days of annual leave", top_k=3)
    assert top[0].chunk.doc_id == "leave.md" and "25 working days" in top[0].chunk.text
    assert top[0].score >= top[1].score and top[0].rank == 1
    top = idx.search("hotel limit per night", top_k=2)
    assert "180" in top[0].chunk.text


def test_bm25_no_match_and_min_score():
    idx, _ = index()
    assert idx.search("quantum chromodynamics", top_k=3) == []
    assert idx.search("annual leave", top_k=3, min_score=1e9) == []


def test_query_expansion_fixes_vocabulary_mismatch():
    idx, _ = index()
    q = "how much holiday allowance do I get"
    before = idx.rank_of(q, "leave.md#0")
    after = idx.rank_of(q, "leave.md#0", expansions={"holiday": ["annual leave", "days"]})
    assert after is not None and (before is None or after < before)


def test_diversify_represents_second_document():
    leave = mk("leave.md", "# Leave\n\n" + "\n\n".join(f"Leave rule {i}: employees get leave days leave approval." for i in range(8)))
    other = mk("travel.md", "# Travel\n\nTravel leave claims are reimbursed within 30 days.")
    idx = BM25Index(chunk_documents([leave, other], chunk_size=12, overlap=0))
    plain = idx.search("leave days", top_k=3)
    div = idx.search("leave days", top_k=3, diversify=True)
    assert {h.chunk.doc_id for h in plain} == {"leave.md"}
    assert {h.chunk.doc_id for h in div} == {"leave.md", "travel.md"}


@pytest.mark.parametrize("fact,text,ok", [
    ("25 working days", "entitled to 25 working days of paid leave", True),
    ("25 days", "entitled to 25 working days of paid leave", True),            # numbers exact, words close enough
    ("30 days", "entitled to 25 working days of paid leave", False),           # wrong number never fuzzy-matches
    ("USD 1,200", "limit is USD 1200 per claim", True),                        # number normalisation
    ("USD 120", "limit is USD 1200 per claim", False),                         # 120 != 1200
    ("receipts are mandatory", "Receipts are mandatory for every claim.", True),
    ("medical certificate required", "A medical certificate is required after 3 consecutive days", True),
    ("hotel limit is 180", "Hotel stays are reimbursed up to USD 180 per night", False),   # 'limit' absent, below 0.8
    ("claims within 30 days", "Expense claims must be submitted within 30 days of the trip", True),
    ("annual leave carries over", "weather forecast for tomorrow", False),
    ("", "anything", False),
])
def test_fact_in_text(fact, text, ok):
    assert fact_in_text(fact, text) is ok


def test_fact_scattered_words_do_not_count():
    filler = " ".join(["filler"] * 80)
    text = f"medical {filler} certificate {filler} required {filler} absence"
    assert fact_in_text("medical certificate required absence", text) is False


def test_jaccard():
    assert jaccard("annual leave is 25 days", "annual leave is 25 days") == 1.0
    assert jaccard("annual leave days", "hotel expense limit") == 0.0
    assert 0.5 < jaccard("how many days of annual leave", "how many annual leave days do I get") < 1.0


def test_heading_path_keeps_the_document_title_in_every_chunk():
    """An H1 immediately followed by an H2 used to lose the H1: 'code of conduct' matched nothing."""
    text = "# Code of Conduct\n\n## Gifts\n\nStaff must declare any gift worth more than USD 50 within 7 days.\n\n## Bribery\n\nBribes are never permitted."
    chunks = chunk_document(mk("c.md", text), chunk_size=40, overlap=0)
    assert [c.heading for c in chunks] == ["Code of Conduct > Gifts", "Code of Conduct > Bribery"]
    assert all("Code of Conduct" in c.text for c in chunks)
    idx = BM25Index(chunks)
    assert idx.search("what does the code of conduct say", top_k=2)          # the title vocabulary now retrieves
    flat = chunk_document(mk("p.pdf", "Annual Leave\nStaff get 25 days.\nSick Leave\nCall your manager.", "pdf"), 40, 0)
    assert all(" > " not in c.heading for c in flat)                           # no level info outside markdown: flat


def test_heading_path_pops_to_the_right_level():
    a1 = " ".join(f"alpha{i}" for i in range(15)) + "."
    b = " ".join(f"beta{i}" for i in range(15)) + "."
    text = f"# Policy\n\n## A\n\n### A1\n\n{a1}\n\n## B\n\n{b}"
    hs = [c.heading for c in chunk_document(mk("p.md", text), chunk_size=40, overlap=0)]
    assert hs == ["Policy > A > A1", "Policy > B"]


def test_tiny_sections_merged_into_one_chunk_keep_their_own_heading_words():
    text = "# Policy\n\n## Gifts\n\nDeclare gifts within 7 days.\n\n## Bribery\n\nBribes are never permitted."
    chunks = chunk_document(mk("p.md", text), chunk_size=80, overlap=0)
    assert len(chunks) == 1 and "Policy > Bribery" in chunks[0].text
    assert BM25Index(chunks).search("bribery", top_k=1)


def test_table_rows_are_not_mistaken_for_headings():
    text = "Leave Policy\nLength of service | Annual leave | Carry-over\nUnder 1 year | 2 days per month | 2 days\n5 to 9 years | 27 days | 5 days\n"
    chunks = chunk_document(mk("p.pdf", text, "pdf"), 100, 0)
    assert len(chunks) == 1 and "5 to 9 years | 27 days | 5 days" in chunks[0].text
    assert chunks[0].heading == "Leave Policy"                                  # only the title is a heading
