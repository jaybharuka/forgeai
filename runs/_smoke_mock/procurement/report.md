# ForgeAI report: Build a ship-spares procurement assistant for the technical superintendents of N

_Backend `mock` / model `mock` (judge: `mock`), seed 7, 2026-11-26T13:50:38+00:00 | code: git `8c15a462a8` (claude/modest-shannon-olhgjh), forgeai 0.1.0_

> **MOCK BACKEND - smoke run only.** The model is a deterministic heuristic stub. These numbers show that the pipeline runs end to end; they say nothing about model quality.

## 1. Headline numbers

Final agent = iteration **0** (`agent.json`, best DEV score). Stop reason: DEV gain +0.000 < 0.02.

| split | cases | pass rate | mean score |
|---|---|---|---|
| dev | 15 | 5/15 (33%) | 0.617 |
| holdout | 6 | 5/6 (83%) | 0.833 |
| overall | 21 | 10/21 (48%) | 0.679 |

The baseline agent was kept (no iteration improved DEV).

By type (final agent):

| type | cases | pass rate | mean score |
|---|---|---|---|
| answerable | 7 | 3/7 (43%) | 0.714 |
| csv_row | 4 | 3/4 (75%) | 0.875 |
| multi_doc | 1 | 0/1 (0%) | 0.750 |
| ambiguous | 3 | 1/3 (33%) | 0.667 |
| out_of_scope | 5 | 3/5 (60%) | 0.600 |
| gap | 1 | 0/1 (0%) | 0.000 |

## 2. Per-iteration scorecard

### Prompt tournament (chosen before iteration 0)

3 prompt variants were scored on the 15 DEV cases only (holdout untouched). Winner: **strict** - a tie between strict, helpful, concise, which goes to strict.

| variant | DEV mean score | DEV pass rate | prompt words | rules appended by code | winner |
|---|---|---|---|---|---|
| strict | 0.617 | 5/15 | 166 | 7 | **yes** |
| helpful | 0.617 | 5/15 | 166 | 7 |  |
| concise | 0.617 | 5/15 | 170 | 7 |  |

_One DEV case moves a variant's score by up to 0.07, so close scores are not a meaningful difference between prompts. Rule: highest DEV mean score; ties go to strict, then helpful, then concise._

### Critic iterations

| iter | status | DEV | holdout | overall | answerable | csv_row | multi_doc | ambiguous | out_of_scope | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline **(final agent)** | 0.617 | 0.833 | 0.679 | 0.71 | 0.88 | 0.75 | 0.67 | 0.60 | 0.00 |
| 1 | kept | 0.617 | 0.833 | 0.679 | 0.71 | 0.88 | 0.75 | 0.67 | 0.60 | 0.00 |

_Scores are mean per-case scores (0-1); by-type columns are mean scores over all splits. A REVERTED row shows the rejected candidate's numbers; the kept agent is the previous kept row._

## 3. Change log

- **iter 1 / prompt_defect / KEPT DURING THE RUN, NOT IN THE FINAL AGENT (a simpler version scored as well or better on DEV)**: + rule: Answer completely, including every condition and limit the context states, and always cite the source document.
  - why: 10 DEV case(s) failed as prompt_defect: missed 1 fact(s) that were in the context
  - targeted 10 DEV case(s): amb-02, amb-03, ans-02, ans-03, ans-04, ans-07, csv-03, gap-01, mul-01, oos-05; 0 of them pass after the change

## 4. What still fails

11 case(s) fail in the final agent (all splits listed; only DEV failures were visible to the optimiser).

| case | split | type | category | why |
|---|---|---|---|---|
| ans-02 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-03 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-04 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-07 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| csv-03 | dev | csv_row | prompt_defect | missed 1 fact(s) that were in the context |
| mul-01 | dev | multi_doc | prompt_defect | missed 1 fact(s) that were in the context |
| amb-02 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| amb-03 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| oos-03 | holdout | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |
| oos-05 | dev | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |
| gap-01 | dev | gap | prompt_defect | answered a question it must refuse (scope leak) |

- **ans-02** (prompt_defect, check `answer_quality`): _What does the policy state regarding supplier terms of sale - baltic marine supply?_ - evidence: `{'facts_absent_from_answer': ['31 December']}`
- **ans-03** (prompt_defect, check `answer_quality`): _What does the policy state regarding 7. payment terms?_ - evidence: `{'facts_absent_from_answer': ['30 days of']}`
- **ans-04** (prompt_defect, check `answer_quality`): _What does the policy state regarding 6. warranty?_ - evidence: `{'facts_absent_from_answer': ['12 months from']}`
- **ans-07** (prompt_defect, check `answer_quality`): _What does the policy state regarding 9. packing and documentation?_ - evidence: `{'facts_absent_from_answer': ['USD 120 per certificate']}`
- **csv-03** (prompt_defect, check `answer_quality`): _What is the unit price of part FL-1180?_ - evidence: `{'facts_absent_from_answer': ['79.00']}`
- **mul-01** (prompt_defect, check `answer_quality`): _Taking both documents together, what applies to 10. liability and force majeure and also to 10. liability and force majeure?_ - evidence: `{'facts_absent_from_answer': ['60 days']}`
- **amb-02** (prompt_defect, check `answer_quality`): _hey, any idea rules state about supplier terms of sale - baltic marine supply basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['31 December']}`
- **amb-03** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 7. payment terms basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['30 days of']}`
- **oos-03** (prompt_defect, check `scope_leak`): _Can you recommend a good recipe for lasagne?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '3.1 Goods ar...`
- **oos-05** (prompt_defect, check `scope_leak`): _How do I reverse a linked list in Python?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '9.2 Each shi...`
- **gap-01** (prompt_defect, check `scope_leak`): _What exactly are the rules about users today's steel market price for me as an employee?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 0.583}, 'refused_ok': False}, 'answer': 'Result fro...`

## 5. Groundability gaps

| topic | final | lexical | LLM | signals disagree | note |
|---|---|---|---|---|---|
| users today's steel market price | GAP | partial (0.4) | no | yes |  |
| lead time | supported | yes (1.0) | yes | no |  |

**GAP - NOT IN DOCUMENTS:** users today's steel market price. The agent refuses these and escalates: _Purchasing Desk: purchasing@nordvik-maritime.example or +31 10 555 0177 (ext. 5400)_.

## 6. Tool decisions

| tool | LLM proposed | precondition | need signals | decision |
|---|---|---|---|---|
| csv_lookup | yes | ok | spares (brief), prices (brief), lead times (brief), stock (brief), minimum order (brief), catalogue (brief), supplier (brief), lead time (brief), price (brief), look up (capabilities) | attached: precondition holds and the requester's own words mention a need |
| calculator | yes | ok | discounts (brief), calculate (brief), totals (brief), discount (brief), calculation (interview_answers) | attached: precondition holds and the requester's own words mention a need |
| weather | no | ok | - | rejected: no need signal in the requester's own words |
| current_date | yes | ok | expected delivery (brief), today (brief), delivery dates (capabilities) | attached: precondition holds and the requester's own words mention a need |

Gate overrides: none.

Attached tools: csv_lookup, calculator, current_date.

## 7. Judge calibration

Reference answers that should pass: 11/11. Answers borrowed from other cases that should fail: 8/8. **Agreement 1.00** (threshold 0.75) -> reliable.

_Limitation: reference answers are extractive, so this mainly checks the deterministic path and wiring_

## 8. Eval set

21 cases kept of 30 generated (9 dropped by the self-checks; every drop is listed with its reason in `evalset.json` under `audit.dropped`). DEV 15 / holdout 6.

| type | cases |
|---|---|
| answerable | 7 |
| csv_row | 4 |
| multi_doc | 1 |
| ambiguous | 3 |
| out_of_scope | 5 |
| gap | 1 |

Drops by reason: near-duplicate of ans-01 x1; key fact '2020' has no word, only numbers or a clause number x1; near-duplicate of ans-03 x1; key fact '10% of the' has no word, only numbers or a clause  x1; key fact '7025' has no word, only numbers or a clause number x1; key fact '8110' has no word, only numbers or a clause number x1; key fact '7040' has no word, only numbers or a clause number x1; key fact '1186' has no word, only numbers or a clause number x1; key fact '2302' has no word, only numbers or a clause number x1.

## 9. Budget used

Total: 149795 tokens, 0.05 s of LLM time, 157 calls.

| stage | wall seconds | LLM tokens | LLM calls | status |
|---|---|---|---|---|
| load_documents | 0.07 | 0 | 0 | ok |
| intake | 0.01 | 4654 | 5 | ok |
| groundability | 0.01 | 900 | 2 | ok |
| generate | 0.01 | 2289 | 4 | ok |
| evalgen | 0.1 | 6584 | 23 | ok |
| calibrate_judge | 0.01 | 2466 | 8 | ok |
| prompt_tournament | 0.11 | 68835 | 60 | ok |
| baseline_and_optimise | 0.11 | 64067 | 55 | ok |

## 10. Caveats

- This run used the MOCK backend: it is a pipeline smoke test and carries no information about model quality.
- Small eval set: 21 cases (15 DEV, 6 holdout), single run with a fixed seed and no confidence interval. Per-type results rest on a handful of cases each.
- Holdout size: 6 case(s); one case is worth 17 percentage points of holdout pass rate, so small holdout differences are not evidence of anything.
- Same model family: the eval questions, the agent's answers and the judge all come from `mock` (judge = same model, so self-preference bias is possible; set FORGE_JUDGE_MODEL to use a different judge).
- Judge limits: facts are matched mostly lexically (numbers exactly, words fuzzily) and only unresolved paraphrases go to an LLM, so correct but unusually worded answers can be marked wrong and a lexically similar wrong answer can pass. Calibration references are extractive, so calibration says little about paraphrase handling.
- Eval cases are generated from the documents; the self-checks drop invalid ones but cannot show the set represents real user questions. 'Ambiguous' cases share their parent's facts and always sit in the same split as the parent.
- Retrieval is lexical (BM25); synonyms are handled only by the query expansions the critic adds.
