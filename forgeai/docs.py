"""Document loading, chunking, BM25 retrieval and deterministic text matching.

Why BM25 and not embeddings (deliberate): it is deterministic, needs no model
download, and - crucially - its misses are *explainable* ("the chunk ranked 7th
because the question said 'holiday' and the doc says 'annual leave'").  That
explainability is what lets the critic apply a targeted fix (raise top_k, add a
query expansion, change chunk size) instead of guessing.  Embeddings are a
sensible future option, e.g. as a second retriever fused with BM25.

Also here, because they share the tokenizer: ``fact_in_text`` (fuzzy fact match
with an exact-number rule) and ``jaccard`` (near-duplicate detection).
"""
from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

SUPPORTED = {".pdf", ".md", ".markdown", ".txt", ".csv", ".docx"}


# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #
@dataclass
class Doc:
    doc_id: str  # file name, e.g. "leave_policy.pdf" - the id citations use
    path: str
    kind: str  # pdf | md | txt | csv | docx
    text: str = ""
    columns: list[str] = field(default_factory=list)  # csv only
    rows: list[dict] = field(default_factory=list)  # csv only

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>#<n>"
    doc_id: str
    text: str
    heading: str = ""
    index: int = 0
    kind: str = "text"  # text | csv_row | csv_schema
    meta: dict = field(default_factory=dict)

    @property
    def words(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "doc_id": self.doc_id, "heading": self.heading,
                "kind": self.kind, "text": self.text}


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("–", "-").replace("—", "-")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("•", "- ")
    return re.sub(r"[ \t]+", " ", text)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join((p.extract_text() or "") for p in reader.pages)


def _read_docx(path: Path) -> str:
    """Minimal .docx reader (no extra dependency): paragraphs from word/document.xml."""
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf8", "ignore")
    paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
    out = []
    for p in paras:
        style = re.search(r'<w:pStyle w:val="([^"]+)"', p)
        text = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))
        text = re.sub(r"&amp;", "&", re.sub(r"&lt;", "<", re.sub(r"&gt;", ">", text)))
        if not text.strip():
            out.append("")
        elif style and style.group(1).lower().startswith("heading"):
            out.append("# " + text.strip())
        else:
            out.append(text.strip())
    return "\n".join(out)


def load_document(path: str | Path) -> Doc:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return Doc(p.name, str(p), "pdf", _clean(_read_pdf(p)))
    if ext == ".docx":
        return Doc(p.name, str(p), "docx", _clean(_read_docx(p)))
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(raw))
        rows = [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in reader]
        return Doc(p.name, str(p), "csv", raw, columns=[c.strip() for c in (reader.fieldnames or [])], rows=rows)
    return Doc(p.name, str(p), "md" if ext in {".md", ".markdown"} else "txt", _clean(raw))


def load_documents(folder: str | Path, errors: list[dict] | None = None) -> list[Doc]:
    """Load every supported file in ``folder`` (sorted).  A bad file is recorded in
    ``errors`` and skipped - never fatal."""
    docs: list[Doc] = []
    for p in sorted(Path(folder).iterdir()):
        if p.name.startswith(".") or not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue
        try:
            d = load_document(p)
            if d.text.strip():
                docs.append(d)
            elif errors is not None:
                errors.append({"file": p.name, "error": "no extractable text"})
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append({"file": p.name, "error": f"{e.__class__.__name__}: {e}"})
    return docs


# --------------------------------------------------------------------------- #
# tokenisation, stemming, text-matching primitives
# --------------------------------------------------------------------------- #
STOPWORDS = frozenset("""a an and are as at be been but by can could did do does for from had has have how i if in into is it its
may me my of on or our shall should so than that the their them then there these they this those to us was we were what when
where which who whom why will with would you your per also any each such not no yes""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def stem(w: str) -> str:
    """Light suffix stripper producing a *matching key* (not always a real word).

    Conservative: never touches numbers or short words.  The point is that
    employee/employees, leave/leaves/leaving, claim/claims/claimed share a key.
    """
    if len(w) <= 3 or any(c.isdigit() for c in w):
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif re.search(r"(?:ss|x|z|ch|sh)es$", w):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    for suf in ("ingly", "edly", "ing", "ed", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def _normalise_numbers(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def tokenize(text: str, *, stemming: bool = True, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN.findall(_normalise_numbers(text.lower()))
    out = []
    for t in toks:
        if drop_stop and t in STOPWORDS:
            continue
        if len(t) < 2 and not t.isdigit():
            continue
        out.append(stem(t) if stemming else t)
    return out


def canon_num(s: str) -> str:
    """'05.50' -> '5.5', '5.0' -> '5', '007' -> '7'."""
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.lstrip("0") or "0"


def numbers_in(text: str) -> list[str]:
    """Canonical numeric tokens ('1,200' -> '1200', '5.0' -> '5')."""
    return [canon_num(n) for n in _NUM.findall(_normalise_numbers(text))]


def jaccard(a: str | Iterable[str], b: str | Iterable[str]) -> float:
    sa = set(tokenize(a)) if isinstance(a, str) else set(a)
    sb = set(tokenize(b)) if isinstance(b, str) else set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _min_window(text_tokens: list[str], fact_tokens: set[str], need: int) -> int:
    """Smallest span of text_tokens containing >= need distinct fact tokens."""
    pos = [(i, t) for i, t in enumerate(text_tokens) if t in fact_tokens]
    best, counts, left = 10**9, {}, 0
    for right in range(len(pos)):
        t = pos[right][1]
        counts[t] = counts.get(t, 0) + 1
        while len(counts) >= need:
            best = min(best, pos[right][0] - pos[left][0] + 1)
            lt = pos[left][1]
            counts[lt] -= 1
            if counts[lt] == 0:
                del counts[lt]
            left += 1
    return best


def fact_in_text(fact: str, text: str, threshold: float = 0.8) -> bool:
    """Fuzzy "is this fact stated in this text?" - fully deterministic.

    1. Every number in the fact must appear *exactly* in the text (a wrong or
       missing figure is never fuzzy-matched away).
    2. Normalised substring match -> True.
    3. Otherwise >= ``threshold`` of the fact's content stems must be present
       *and close together* (so scattered words across a long text don't count).
    """
    if not fact or not text:
        return False
    text_nums = set(numbers_in(text))
    if any(n not in text_nums for n in numbers_in(fact)):
        return False
    norm = lambda s: " ".join(re.findall(r"[a-z0-9.%$]+", _normalise_numbers(s.lower())))  # noqa: E731
    nf, nt = norm(fact), norm(text)
    if nf and nf in nt:
        return True
    ft = set(tokenize(fact))
    if not ft:
        return False
    tt = tokenize(text)
    need = max(1, math.ceil(threshold * len(ft) - 1e-9))
    if len(ft & set(tt)) < need:
        return False
    if len(ft) >= 4:
        return _min_window(tt, ft, need) <= 4 * len(ft) + 10
    return True


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
_BULLET = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+(?=[a-z])|\([a-z0-9]\)\s+)")
_NUMBERED_HEAD = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?|Section\s+\d+[.:]?|[A-Z][.)])\s+\S")


def _is_heading(line: str, md: bool) -> str | None:
    s = line.strip()
    if md and s.startswith("#"):
        return s.lstrip("#").strip() or None
    words = s.split()
    if not words or len(words) > 12 or s[-1] in ".;,:!?" or _BULLET.match(s) or "|" in s:
        return None
    if _NUMBERED_HEAD.match(s):
        # "2. Annual Leave" yes; "30 days of leave" no (lowercase second word)
        rest = re.sub(r"^\S+\s+", "", s)
        if rest[:1].isupper():
            return s
    if s.isupper() and len(words) <= 10 and any(c.isalpha() for c in s):
        return s
    if len(words) <= 8 and s[0].isupper() and all(w[0].isupper() or not w[0].isalpha() or w.lower() in {"and", "of", "the", "for", "to", "&", "a", "in", "on"} for w in words):
        return s
    return None


def _blocks(text: str, kind: str) -> list[tuple[str, str, int]]:
    """Split text into ('h', heading, level) / ('p', paragraph-or-bullet, 0) blocks.

    ``level`` is the markdown depth (``##`` -> 2); 0 when unknown (PDF / txt heuristics)."""
    blocks: list[tuple[str, str, int]] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            blocks.append(("p", " ".join(cur).strip(), 0))
            cur.clear()

    for line in text.split("\n"):
        s = line.strip()
        if not s:
            flush()
            continue
        h = _is_heading(s, md=kind in {"md", "docx"})
        if h is not None:
            flush()
            level = len(s) - len(s.lstrip("#")) if kind in {"md", "docx"} and s.startswith("#") else 0
            blocks.append(("h", h, level))
        elif _BULLET.match(s):
            flush()
            cur.append(s)
        else:
            cur.append(s)
    flush()
    return blocks


def paragraph_word_counts(doc: Doc) -> list[int]:
    """Word counts of the paragraph blocks of a text document (used to derive chunk size)."""
    if doc.kind == "csv":
        return []
    return [len(b.split()) for typ, b, _ in _blocks(doc.text, doc.kind) if typ == "p"]


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def _split_long(par: str, limit: int) -> list[str]:
    if len(par.split()) <= limit:
        return [par]
    out, cur, n = [], [], 0
    pieces: list[str] = []
    for s in _SENT.split(par):  # sentences; a sentence still over the limit is hard-split by words
        ws = s.split()
        pieces += [" ".join(ws[i : i + limit]) for i in range(0, len(ws), limit)] if len(ws) > limit else [s]
    for s in pieces:
        w = len(s.split())
        if cur and n + w > limit:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_document(doc: Doc, chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    """Heading-aware paragraph packing, sizes measured in words.

    Paragraphs are packed until ``chunk_size`` words; a new heading starts a new
    chunk (once the current one holds >= 30% of a chunk); consecutive chunks
    under the same heading share ``overlap`` trailing words so a fact straddling
    a boundary is still retrievable whole.  CSVs: one chunk per row + a schema
    chunk.
    """
    if doc.kind == "csv":
        return _chunk_csv(doc)
    chunks: list[Chunk] = []
    heading, cur_heading = "", ""
    stack: list[tuple[int, str]] = []  # markdown heading path, so the H1 title stays in every chunk below it
    cur: list[str] = []
    cur_w = 0

    def emit(carry: bool) -> None:
        nonlocal cur, cur_w
        if not cur:
            return
        body = "\n".join(cur)
        text = f"{cur_heading}\n{body}" if cur_heading and not body.startswith(cur_heading) else body
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, text, cur_heading, len(chunks)))
        tail = " ".join(body.split()[-overlap:]) if (carry and overlap > 0) else ""
        cur, cur_w = ([tail] if tail else []), (len(tail.split()) if tail else 0)

    for typ, txt, level in _blocks(doc.text, doc.kind):
        if typ == "h":
            if level:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, txt))
            else:
                stack = [(1, txt)]
            path = " > ".join(t for _, t in stack)
            if cur_w >= 0.3 * chunk_size or not cur:
                emit(carry=False)
                cur, cur_w = [], 0
                cur_heading = path
            else:  # tiny section merged into the current chunk: keep its heading words next to its text
                cur.append(path)
                cur_w += len(path.split())
            heading = path
            continue
        for unit in _split_long(txt, chunk_size):
            w = len(unit.split())
            if not cur:
                cur_heading = cur_heading or heading
            if cur and cur_w + w > chunk_size:
                emit(carry=True)
                cur_heading = heading
            cur.append(unit)
            cur_w += w
    emit(carry=False)
    return chunks


def _chunk_csv(doc: Doc) -> list[Chunk]:
    chunks = [Chunk(f"{doc.doc_id}#0", doc.doc_id,
                    f"Table {doc.doc_id}: {len(doc.rows)} rows with columns: {', '.join(doc.columns)}.",
                    "schema", 0, "csv_schema", {"columns": doc.columns, "n_rows": len(doc.rows)})]
    for i, row in enumerate(doc.rows, start=1):
        text = "; ".join(f"{k}: {v}" for k, v in row.items())
        chunks.append(Chunk(f"{doc.doc_id}#{i}", doc.doc_id, text, "", i, "csv_row", {"row": row}))
    return chunks


def chunk_documents(docs: list[Doc], chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size, overlap))
    return out


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Index:
    """Pure-Python Okapi BM25 over chunks, with query expansion and diversification."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf: list[dict[str, int]] = []
        self._len: list[int] = []
        df: dict[str, int] = {}
        for c in chunks:
            toks = tokenize(c.text)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            self._len.append(len(toks))
            for t in tf:
                df[t] = df.get(t, 0) + 1
        n = len(chunks)
        self._avgdl = (sum(self._len) / n) if n else 0.0
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._pos = {c.chunk_id: i for i, c in enumerate(chunks)}

    def query_terms(self, query: str, expansions: dict[str, list[str]] | None = None) -> dict[str, float]:
        """token -> weight.  Original terms weigh 1.0, expansion terms 0.6."""
        terms = {t: 1.0 for t in tokenize(query)}
        qset = set(terms)
        for key, extra in (expansions or {}).items():
            keyset = set(tokenize(key))
            if keyset and keyset <= qset:
                for e in extra:
                    for t in tokenize(e):
                        terms.setdefault(t, 0.6)
        return terms

    def score_all(self, query: str, expansions: dict[str, list[str]] | None = None) -> list[float]:
        terms = self.query_terms(query, expansions)
        scores = []
        for tf, dl in zip(self._tf, self._len):
            s = 0.0
            for t, w in terms.items():
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1))
                s += w * self._idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            scores.append(s)
        return scores

    def ranking(self, query: str, expansions: dict[str, list[str]] | None = None) -> list[tuple[int, float]]:
        sc = self.score_all(query, expansions)
        return sorted(((i, s) for i, s in enumerate(sc) if s > 0), key=lambda x: (-x[1], x[0]))

    def search(
        self, query: str, top_k: int = 5, min_score: float = 0.0,
        expansions: dict[str, list[str]] | None = None, diversify: bool = False,
    ) -> list[Hit]:
        ranked = [(i, s) for i, s in self.ranking(query, expansions) if s >= min_score]
        picked = ranked[:top_k]
        if diversify and top_k >= 2 and picked:
            docs_in = {self.chunks[i].doc_id for i, _ in picked}
            if len(docs_in) == 1:
                # swap the last slot for the best chunk of another document, if any scored
                other = next(((i, s) for i, s in ranked[top_k:] if self.chunks[i].doc_id not in docs_in), None)
                if other:
                    picked = picked[:-1] + [other]
        return [Hit(self.chunks[i], s, r + 1) for r, (i, s) in enumerate(picked)]

    def rank_of(self, query: str, chunk_id: str, expansions: dict[str, list[str]] | None = None) -> int | None:
        """1-based rank of a chunk for the query, or None if it doesn't match at all."""
        idx = self._pos.get(chunk_id)
        if idx is None:
            return None
        for r, (i, _) in enumerate(self.ranking(query, expansions), start=1):
            if i == idx:
                return r
        return None

    def rank_and_score(self, query: str, chunk_id: str,
                       expansions: dict[str, list[str]] | None = None) -> tuple[int | None, float]:
        """(1-based rank or None if it does not match at all, its BM25 score) - used by the critic's diagnosis."""
        idx = self._pos.get(chunk_id)
        if idx is None:
            return None, 0.0
        for r, (i, sc) in enumerate(self.ranking(query, expansions), start=1):
            if i == idx:
                return r, sc
        return None, 0.0
