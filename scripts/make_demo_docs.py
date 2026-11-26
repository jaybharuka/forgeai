#!/usr/bin/env python3
"""Regenerate every demo PDF from its markdown source.

    python scripts/make_demo_docs.py              # all demos
    python scripts/make_demo_docs.py hr           # one demo
    python scripts/make_demo_docs.py --check      # fail if a committed PDF differs from its source

Sources live in demos/<demo>/source/*.md and become demos/<demo>/docs/<same name>.pdf.
(demos/procurement/docs/catalogue.csv is authored directly - see that demo's SYNTHESIS.md.)

Supported markdown subset: ``# Title``, ``## 1. Section``, ``### 1.1 Sub-section``, paragraphs, ``- bullets`` and
pipe tables.  A pipe table is rendered as monospaced *text* (one line per row, cells separated by " | ") so that
text extraction keeps each row on one line - the way many real policy PDFs behave.  Output is deterministic
(``invariant=1``: no timestamps), so regenerating produces identical bytes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "demos"


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20, spaceAfter=6, alignment=TA_LEFT),
        "meta": ParagraphStyle("m", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, spaceAfter=10, leading=11),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13, spaceBefore=12, spaceAfter=5),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=8, spaceAfter=3),
        "p": ParagraphStyle("p", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=13.5, spaceAfter=6),
        "li": ParagraphStyle("li", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=13.5, leftIndent=14,
                             firstLineIndent=-9, spaceAfter=3),
        "table": ParagraphStyle("tb", parent=base["Code"], fontName="Courier", fontSize=8.2, leading=11, leftIndent=6,
                                spaceBefore=3, spaceAfter=9),
    }


def table_lines(rows: list[list[str]]) -> str:
    """Pipe-table rows -> aligned monospaced lines, cells separated by ' | '."""
    widths = [max(len(r[i]) for r in rows if i < len(r)) for i in range(max(len(r) for r in rows))]
    out = []
    for n, r in enumerate(rows):
        out.append(" | ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip())
        if n == 0:
            out.append("-" * (sum(widths) + 3 * (len(widths) - 1)))
    return "\n".join(out)


def parse(md: str) -> list:
    st = styles()
    flow: list = []
    para: list[str] = []
    rows: list[list[str]] = []
    first_meta = True

    def flush_para() -> None:
        nonlocal first_meta
        if para:
            text = escape(" ".join(para).strip())
            flow.append(Paragraph(text, st["meta"] if first_meta and flow else st["p"]))
            first_meta = False
            para.clear()

    def flush_table() -> None:
        if rows:
            flow.append(Preformatted(table_lines(rows), st["table"]))
            rows.clear()

    for line in md.splitlines():
        s = line.rstrip()
        if s.startswith("|"):
            flush_para()
            if re.fullmatch(r"\|[\s:|-]+\|?", s):
                continue
            rows.append([c.strip() for c in s.strip().strip("|").split("|")])
            continue
        flush_table()
        if not s.strip():
            flush_para()
        elif s.startswith("# "):
            flush_para()
            flow.append(Paragraph(escape(s[2:].strip()), st["title"]))
        elif s.startswith("## "):
            flush_para()
            flow.append(Paragraph(escape(s[3:].strip()), st["h1"]))
        elif s.startswith("### "):
            flush_para()
            flow.append(Paragraph(escape(s[4:].strip()), st["h2"]))
        elif s.startswith("- "):
            flush_para()
            flow.append(Paragraph("- " + escape(s[2:].strip()), st["li"]))
        else:
            para.append(s.strip())
    flush_para()
    flush_table()
    return flow


def render(md_path: Path, pdf_path: Path) -> None:
    title = next((l[2:].strip() for l in md_path.read_text(encoding="utf-8").splitlines() if l.startswith("# ")), md_path.stem)
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title=title, author="ForgeAI demo (synthetic document)", invariant=1)
    doc.build(parse(md_path.read_text(encoding="utf-8")))


def sources(demos: list[str]) -> list[tuple[Path, Path]]:
    out = []
    for d in demos or sorted(p.name for p in DEMOS.iterdir() if (p / "source").is_dir()):
        for md in sorted((DEMOS / d / "source").glob("*.md")):
            out.append((md, DEMOS / d / "docs" / f"{md.stem}.pdf"))
    return out


def main(argv: list[str]) -> int:
    check = "--check" in argv
    pairs = sources([a for a in argv if not a.startswith("--")])
    bad = 0
    for md, pdf in pairs:
        if check:
            tmp = pdf.with_suffix(".check.pdf")
            render(md, tmp)
            same = pdf.exists() and tmp.read_bytes() == pdf.read_bytes()
            tmp.unlink()
            print(f"{'ok      ' if same else 'DIFFERS '} {pdf.relative_to(ROOT)}")
            bad += not same
        else:
            pdf.parent.mkdir(parents=True, exist_ok=True)
            render(md, pdf)
            words = len(md.read_text(encoding="utf-8").split())
            print(f"wrote {pdf.relative_to(ROOT)}  (~{words} words in source)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
