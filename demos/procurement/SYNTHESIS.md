# How the procurement demo documents were made

**These documents are synthetic.** Nordvik Maritime Lines Ltd, the suppliers (Baltic Marine Supply, Pacific Engine Parts), the
makers (Hartwell Diesel, Dunmore Power, Sorensen Separators ...), part numbers, prices and terms are invented. They were written by
**Claude (Anthropic's model)** in a Claude Code session, from the prompts below. The terms-of-sale markdown sources are in
`source/` and are rendered to PDF by `python scripts/make_demo_docs.py procurement`. `docs/catalogue.csv` was authored directly (it
is data, not prose) from the second prompt.

## Prompt used for the two supplier terms documents

> Write two supplier "terms of sale" documents (about 700-800 words each, numbered clauses, one discount table each) for two
> fictional marine spares suppliers selling to a shipping company. They must cover: **tiered volume discounts**, **delivery terms
> with Incoterms**, an **urgent-delivery surcharge**, **minimum order quantities**, **warranty**, **payment terms**,
> cancellations and returns, packing and documents, liability. Make the two suppliers' terms **similar in structure but different
> in every figure**, so that they are easy to confuse:
>
> - Baltic Marine Supply: discount tiers at 5,000 / 15,000 / 40,000 USD (3% / 6% / 9%); FCA Gdansk; urgent = 3 working days, +15%;
>   warranty 12 months or 2,000 hours; 30 days net, 2% early-payment discount within 10 days.
> - Pacific Engine Parts: discount tiers at 8,000 / 25,000 / 60,000 USD (4% / 7% / 10%); DAP Singapore; urgent = 5 working days,
>   +20%; warranty 18 months or 3,000 hours; 45 days net, no early-payment discount.

## Prompt used for the catalogue

> Write a spares catalogue CSV with about 40 rows and the columns `part_no, description, equipment, maker, unit_price_usd,
> lead_time_days, supplier, min_order_qty, stock_status`, for two suppliers. Include: **look-alike part numbers** (`MP-4410` vs
> `MP-4410A`, `ME-2210` vs `ME-2210A`, `AE-3120` vs `AE-3120-P`); **the same part from both suppliers at different prices and lead
> times** (`FL-1180`, `MP-4412`); **the same description under different part numbers** from the two suppliers (`ME-2301`/`ME-2302`,
> `FL-1185`/`FL-1186`, `SG-7022`/`SG-7025`); a mix of stock statuses (In stock, Low stock, Made to order, Backorder).

## What the traps are for

| Trap | Where | What it should expose |
|---|---|---|
| `MP-4410` vs `MP-4410A` and other look-alikes | catalogue | wrong-row lookups; exact part numbers |
| same part number from two suppliers | `FL-1180`, `MP-4412` | an answer that gives only one supplier's price |
| two different discount schedules | the two terms documents | applying the wrong tier / the other supplier's tier |
| 12 vs 18 months warranty, 30 vs 45 days payment | terms 6.1, 7.1 | confusion of similar figures |
| FCA vs DAP, 3 vs 5 working-day urgent handling | terms 3, 4 | delivery-date arithmetic |
| "vessels" and "ports" in the brief, "severe weather" in a force-majeure clause | brief, BMS 10.2 | the tool gate must NOT attach `weather` |
| live steel price and USD/EUR rate requested | the brief only | groundability gap -> refuse + escalate |
| totals with discounts and delivery dates | the brief | `csv_lookup` + `calculator` + `current_date` should be attached |

## The brief and answers

`brief.txt` is the requester's paragraph; `answers.json` is keyed by the intake fields, as for the HR demo.
