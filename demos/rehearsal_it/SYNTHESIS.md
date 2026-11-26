# The IT-helpdesk rehearsal demo

**Purpose: this is our stand-in for the unseen brief at the review.** It is run end to end like the other demos, but **nothing in
the code, the prompts or the thresholds may be tuned on it.** If running it exposes a *generic crash* (an unhandled error that
would hit any brief), that is fixed in the general code path; a poor score on it is simply reported, never "fixed".

**These documents are synthetic.** Brightway Freight Ltd, its portals and figures are invented. They were written by **Claude
(Anthropic's model)** in a Claude Code session from the prompt below. The markdown sources are in `source/`; the PDFs are rendered
by `python scripts/make_demo_docs.py rehearsal_it`.

## Prompt

> Write two short documents (200-300 words each, numbered clauses) for the IT helpdesk of a fictional mid-size logistics company:
> (1) an IT security policy covering passwords, multi-factor authentication, the VPN and incident reporting; (2) a laptop request
> and replacement process. Use concrete figures. Do not add traps - this set stands in for a brief we have never seen.
>
> The brief (written separately) asks for one thing the documents do not cover: the *current status of an employee's open support
> tickets* (the assistant has no ticket system), so the groundability guard should flag it.

There is no `answers.json` on purpose: this demo is run with `--unattended` and the interviewer's own defaults, which is how an
unseen brief may well be run.
