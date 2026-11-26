# How the HR demo documents were made

**These documents are synthetic.** Nordvik Maritime Lines Ltd, its offices, document numbers, portals (PeopleHub, TravelDesk,
ExpenseFlow), suppliers and every figure are invented. They were written by **Claude (Anthropic's model)** in a Claude Code
session, from the prompts below. No real company policy was copied or used. The markdown sources are in `source/`; the PDFs in
`docs/` are rendered from them by `python scripts/make_demo_docs.py hr` (reportlab; output is byte-reproducible).

## Prompt used for the three policies

> Write three realistic HR policy documents for the shore-based (office) staff of a fictional shipping company. Invent the
> company name. Each document is 800-1200 words with numbered sections and clauses (1.1, 1.2 ...), one table, concrete figures
> (days, amounts, deadlines) and a document header line (number, version, effective date, owner):
>
> 1. **Leave policy** - annual leave, carry-over, public holidays, sick leave, family leave, unpaid leave, business travel.
> 2. **Travel and expenses policy** - approval, flights, accommodation caps, meal allowances, claims, corporate card, vessel visits.
> 3. **Code of conduct** - gifts and hospitality, conflicts of interest, bribery, harassment and speaking up, confidentiality,
>    safety, discipline.
>
> Build in these deliberate traps so that a small language model will get some questions wrong:
>
> - **Synonyms**: the documents only ever say "annual leave"; users and the brief will say "holidays" and "PTO". "Public holidays"
>   must exist as a different concept so "holidays" is genuinely ambiguous.
> - **An exception clause**: the carry-over limit is 5 days, but staff with less than 1 year of service may carry over only 2.
> - **A cross-reference**: the leave policy sends the reader to Section 7 of the travel policy for travel on leave days, and the
>   travel policy sends the reader back to the leave policy, so some questions need both documents.
> - **Easily confused figures**: domestic vs international daily meal allowance (USD 55 vs 75); gift thresholds (25 / 75 / 150 /
>   100); 24-hour reporting deadlines in two places; "30 days" used for different things.
> - **A decoy for lexical matching**: the word "weather" appears in the travel policy (flight rebooking) and "payroll" appears in
>   passing (leave policy 8.1 "next payroll run", travel policy 6.4 "payroll currency"), but **nothing** explains payroll tax or how
>   to read a salary slip.
> - Render the one table in each document as monospaced text, one line per row.

## What the traps are for

| Trap | Where | What it should expose |
|---|---|---|
| "holidays"/"PTO" vs "annual leave" | leave policy s.2, s.5 | retrieval vocabulary mismatch -> query_expansions |
| carry-over exception (2 vs 5 days) | leave policy 4.1-4.2 | answers that give only the general rule (prompt_defect) |
| leave <-> travel cross-reference | leave 9.1, travel 7.1 | multi_doc cases; both docs must be retrieved |
| USD 55 domestic vs 75 international | travel 5.1 | confusion of similar figures |
| gift thresholds 25/75/150 | code of conduct 2.2 | confusion of similar figures |
| payroll tax / salary slips not covered | the brief only | groundability gap -> refuse + escalate |
| business travel in the brief, "weather" in the docs | brief, travel 3.3 | the tool gate must NOT attach `weather` |

## The brief and answers

`brief.txt` is the requester's paragraph (it asks for one thing the documents do not cover). `answers.json` is keyed by the intake
fields (`scope`, `audience`, `tone`, `must_refuse_topics`, `escalation`, `constraints`); only the questions the interviewer
actually asks are matched to it, and every field answered from this file is recorded as *from the requester*.
