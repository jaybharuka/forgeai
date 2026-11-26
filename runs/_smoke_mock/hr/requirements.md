# Requirements

> Brief: Build an HR policy assistant for the shore-based staff of Nordvik Maritime Lines, a shipping company with offices in Rotterdam, Hamburg and London. Staff will ask about their holidays and PTO, sick leave, business travel bookings and expense claims, and the code of conduct (gifts, conflicts of interest and speaking up). It should also explain how to read a salary slip and how payroll tax deductions are worked out. Answers must be short, must name the policy document and section they come from, and must send the employee to the HR Service Desk when the policy does not cover the question.

## GAPS - NOT IN DOCUMENTS

### GAP - NOT IN DOCUMENTS: how to read a salary slip

The brief asks for this, but the documents do not support it. The agent will **refuse and escalate** instead of answering. Escalation used: _HR Service Desk: hr-desk@nordvik-maritime.example or +31 10 555 0142 (ext. 5300)_

## Scope _(inferred from brief)_

Build an HR policy assistant for the shore-based staff of Nordvik Maritime Lines, a shipping company with offices in Rotterdam, Hamburg and London

## Audience _(requester)_

Shore-based office employees of Nordvik Maritime Lines in Rotterdam, Hamburg and London (not seafarers)

## Tone _(requester)_

Friendly, plain English, short answers; always name the policy document and section number

## Escalation _(requester)_

HR Service Desk: hr-desk@nordvik-maritime.example or +31 10 555 0142 (ext. 5300)

## Must Answer Topics _(inferred from brief)_

- how to read a salary slip - **GAP - NOT IN DOCUMENTS**

## Must Refuse Topics _(inferred from brief)_

- legal advice
- topics outside the documents

## Capabilities _(fallback default)_

- _(none)_

## Constraints _(inferred from brief)_

- Answer only from the provided documents
- Cite the source document for every answer

## Interview

3 of max 5 questions asked.

- **audience** - Who will be asking the agent questions? -> Shore-based office employees of Nordvik Maritime Lines in Rotterdam, Hamburg and London (not seafarers) _(from requester)_
- **tone** - What tone should the agent use? -> Friendly, plain English, short answers; always name the policy document and section number _(from requester)_
- **escalation** - Where should unanswerable questions be sent? -> HR Service Desk: hr-desk@nordvik-maritime.example or +31 10 555 0142 (ext. 5300) _(from requester)_

## Documents

- **code_of_conduct.pdf** (818 words): Code of Conduct Nordvik Maritime Lines Ltd | Document HR-CC-03 | Version 5.0 | Effective 1 January 2026 | Owner: Compliance 1. Purpose 1.1 This Code of Conduct sets out the standards of behaviour expected of every shore-based employee of Nordvik Maritime Lines Ltd ("Nordvik"). _Topics: must, employe, nordvik, within, work_
- **leave_policy.pdf** (1006 words): Leave Policy Nordvik Maritime Lines Ltd | Document HR-LV-01 | Version 4.2 | Effective 1 January 2026 | Owner: Group HR 1. Purpose and scope 1.1 This policy sets out the leave entitlements of shore-based employees of Nordvik Maritime Lines Ltd ("Nordvik"). _Topics: leav, work, annual, year, employe_
- **travel_expenses_policy.pdf** (835 words): Travel and Expenses Policy Nordvik Maritime Lines Ltd | Document HR-TE-02 | Version 3.1 | Effective 1 January 2026 | Owner: Group Finance 1. Purpose and scope 1.1 This policy applies to all shore-based employees of Nordvik Maritime Lines Ltd ("Nordvik") who travel on company business, including visi _Topics: travel, employe, must, reimburs, leav_
