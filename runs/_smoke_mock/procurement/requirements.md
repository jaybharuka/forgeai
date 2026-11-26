# Requirements

> Brief: Build a ship-spares procurement assistant for the technical superintendents of Nordvik Maritime Lines. They will ask about part prices, lead times, stock status and minimum order quantities in the spares catalogue, and about each supplier's terms: volume discounts, delivery terms, urgent-delivery surcharges, warranty and payment terms. The assistant must calculate order totals including the applicable volume discount, and work out the expected delivery date of an order from today's date and the lead time, for parts delivered to vessels at their next port. It should also tell users today's steel market price and the current USD/EUR exchange rate so they can budget.

## GAPS - NOT IN DOCUMENTS

### GAP - NOT IN DOCUMENTS: users today's steel market price

The brief asks for this, but the documents do not support it. The agent will **refuse and escalate** instead of answering. Escalation used: _Purchasing Desk: purchasing@nordvik-maritime.example or +31 10 555 0177 (ext. 5400)_

## Scope _(inferred from brief)_

Build a ship-spares procurement assistant for the technical superintendents of Nordvik Maritime Lines

## Audience _(requester)_

Technical superintendents and purchasing officers of Nordvik Maritime Lines

## Tone _(requester)_

Precise and businesslike; show the calculation steps briefly

## Escalation _(requester)_

Purchasing Desk: purchasing@nordvik-maritime.example or +31 10 555 0177 (ext. 5400)

## Must Answer Topics _(inferred from brief)_

- users today's steel market price - **GAP - NOT IN DOCUMENTS** (signals disagree: lexical=partial, llm=no)
- lead time - supported

## Must Refuse Topics _(inferred from brief)_

- legal advice
- topics outside the documents

## Capabilities _(inferred from brief)_

- look up catalogue prices and lead times
- calculate totals
- provide delivery dates

## Constraints _(inferred from brief)_

- Answer only from the provided documents
- Cite the source document for every answer

## Interview

3 of max 5 questions asked.

- **audience** - Who will be asking the agent questions? -> Technical superintendents and purchasing officers of Nordvik Maritime Lines _(from requester)_
- **tone** - What tone should the agent use? -> Precise and businesslike; show the calculation steps briefly _(from requester)_
- **escalation** - Where should unanswerable questions be sent? -> Purchasing Desk: purchasing@nordvik-maritime.example or +31 10 555 0177 (ext. 5400) _(from requester)_

## Documents

- **catalogue.csv** (412 words): CSV table with 40 rows. Columns: part_no, description, equipment, maker, unit_price_usd, lead_time_days, supplier, min_order_qty, stock_status. _Topics: part, order, stock, engin, description_
- **terms_baltic_marine_supply.pdf** (741 words): Supplier Terms of Sale - Baltic Marine Supply Baltic Marine Supply Sp. z o.o. _Topics: order, item, discount, purchas, buyer_
- **terms_pacific_engine_parts.pdf** (715 words): Supplier Terms of Sale - Pacific Engine Parts Pacific Engine Parts Pte Ltd | Document PEP-GT-2026 | For orders placed from 1 January 2026 to 31 March 2027 1. Scope and prices 1.1 These General Terms apply to every purchase order placed by Nordvik Maritime Lines Ltd ("the Buyer") with Pacific Engine _Topics: order, item, part, line, discount_
