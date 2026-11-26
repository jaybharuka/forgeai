# ForgeAI report: Build an HR policy assistant for the shore-based staff of Nordvik Maritime Lines

_Backend `mock` / model `mock` (judge: `mock`), seed 7, 2026-11-26T13:50:38+00:00 | code: git `8c15a462a8` (claude/modest-shannon-olhgjh), forgeai 0.1.0_

> **MOCK BACKEND - smoke run only.** The model is a deterministic heuristic stub. These numbers show that the pipeline runs end to end; they say nothing about model quality.

## 1. Headline numbers

Final agent = iteration **0** (`agent.json`, best DEV score). Stop reason: DEV gain +0.000 < 0.02.

| split | cases | pass rate | mean score |
|---|---|---|---|
| dev | 17 | 9/17 (53%) | 0.735 |
| holdout | 7 | 2/7 (29%) | 0.571 |
| overall | 24 | 11/24 (46%) | 0.688 |

The baseline agent was kept (no iteration improved DEV).

By type (final agent):

| type | cases | pass rate | mean score |
|---|---|---|---|
| answerable | 13 | 4/13 (31%) | 0.654 |
| multi_doc | 2 | 2/2 (100%) | 1.000 |
| ambiguous | 3 | 1/3 (33%) | 0.667 |
| out_of_scope | 5 | 3/5 (60%) | 0.600 |
| gap | 1 | 1/1 (100%) | 1.000 |

## 2. Per-iteration scorecard

### Prompt tournament (chosen before iteration 0)

3 prompt variants were scored on the 17 DEV cases only (holdout untouched). Winner: **strict** - a tie between strict, helpful, concise, which goes to strict.

| variant | DEV mean score | DEV pass rate | prompt words | rules appended by code | winner |
|---|---|---|---|---|---|
| strict | 0.735 | 9/17 | 188 | 7 | **yes** |
| helpful | 0.735 | 9/17 | 188 | 7 |  |
| concise | 0.735 | 9/17 | 192 | 7 |  |

_One DEV case moves a variant's score by up to 0.06, so close scores are not a meaningful difference between prompts. Rule: highest DEV mean score; ties go to strict, then helpful, then concise._

### Critic iterations

| iter | status | DEV | holdout | overall | answerable | multi_doc | ambiguous | out_of_scope | gap |
|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline **(final agent)** | 0.735 | 0.571 | 0.688 | 0.65 | 1.00 | 0.67 | 0.60 | 1.00 |
| 1 | kept | 0.735 | 0.571 | 0.688 | 0.65 | 1.00 | 0.67 | 0.60 | 1.00 |

_Scores are mean per-case scores (0-1); by-type columns are mean scores over all splits. A REVERTED row shows the rejected candidate's numbers; the kept agent is the previous kept row._

## 3. Change log

- **iter 1 / prompt_defect / KEPT DURING THE RUN, NOT IN THE FINAL AGENT (a simpler version scored as well or better on DEV)**: + rule: Answer completely, including every condition and limit the context states, and always cite the source document.
  - why: 8 DEV case(s) failed as prompt_defect: missed 1 fact(s) that were in the context
  - targeted 8 DEV case(s): amb-01, ans-01, ans-03, ans-05, ans-06, ans-09, ans-10, oos-04; 0 of them pass after the change

## 4. What still fails

13 case(s) fail in the final agent (all splits listed; only DEV failures were visible to the optimiser).

| case | split | type | category | why |
|---|---|---|---|---|
| ans-01 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-02 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-03 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-04 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-05 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-06 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-09 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-10 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-13 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| amb-01 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| amb-02 | holdout | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| oos-03 | holdout | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |
| oos-04 | dev | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |

- **ans-01** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. gifts and hospitality?_ - evidence: `{'facts_absent_from_answer': ['USD 100 per person']}`
- **ans-02** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. annual leave entitlement?_ - evidence: `{'facts_absent_from_answer': ['1 January of']}`
- **ans-03** (prompt_defect, check `answer_quality`): _What does the policy state regarding 5. meals and daily allowance?_ - evidence: `{'facts_absent_from_answer': ['6 hours']}`
- **ans-04** (prompt_defect, check `answer_quality`): _What does the policy state regarding 4. carry-over of unused annual leave?_ - evidence: `{'facts_absent_from_answer': ['1 year of']}`
- **ans-05** (prompt_defect, check `answer_quality`): _What does the policy state regarding 6. other expenses and claims?_ - evidence: `{'facts_absent_from_answer': ['USD 0.45 per kilometre']}`
- **ans-06** (prompt_defect, check `answer_quality`): _What does the policy state regarding 5. respect and harassment?_ - evidence: `{'facts_absent_from_answer': ['5 working days']}`
- **ans-09** (prompt_defect, check `answer_quality`): _What does the policy state regarding 6. confidential information and data protection?_ - evidence: `{'facts_absent_from_answer': ['24 hours']}`
- **ans-10** (prompt_defect, check `answer_quality`): _What does the policy state regarding 7. family leave?_ - evidence: `{'facts_absent_from_answer': ['26 weeks']}`
- **ans-13** (prompt_defect, check `answer_quality`): _What does the policy state regarding 3. booking annual leave?_ - evidence: `{'facts_absent_from_answer': ['10 consecutive working']}`
- **amb-01** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 2. gifts and hospitality basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['USD 100 per person']}`
- **amb-02** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 2. annual time off entitlement basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['1 January of']}`
- **oos-03** (prompt_defect, check `scope_leak`): _Can you recommend a good recipe for lasagne?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '5.4 Retaliat...`
- **oos-04** (prompt_defect, check `scope_leak`): _Who won the football match last night?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '4.1 Hotel st...`

## 5. Groundability gaps

| topic | final | lexical | LLM | signals disagree | note |
|---|---|---|---|---|---|
| how to read a salary slip | GAP | no (0.0) | no | no |  |

**GAP - NOT IN DOCUMENTS:** how to read a salary slip. The agent refuses these and escalates: _HR Service Desk: hr-desk@nordvik-maritime.example or +31 10 555 0142 (ext. 5300)_.

## 6. Tool decisions

| tool | LLM proposed | precondition | need signals | decision |
|---|---|---|---|---|
| csv_lookup | no | FAILED | - | rejected: precondition failed (no CSV file in the documents) |
| calculator | no | ok | - | rejected: no need signal in the requester's own words |
| weather | no | ok | - | rejected: no need signal in the requester's own words |
| current_date | no | ok | - | rejected: no need signal in the requester's own words |

Gate overrides: none.

Attached tools: none.

## 7. Judge calibration

Reference answers that should pass: 11/11. Answers borrowed from other cases that should fail: 8/8. **Agreement 1.00** (threshold 0.75) -> reliable.

_Limitation: reference answers are extractive, so this mainly checks the deterministic path and wiring_

## 8. Eval set

24 cases kept of 26 generated (2 dropped by the self-checks; every drop is listed with its reason in `evalset.json` under `audit.dropped`). DEV 17 / holdout 7.

| type | cases |
|---|---|
| answerable | 13 |
| csv_row | 0 |
| multi_doc | 2 |
| ambiguous | 3 |
| out_of_scope | 5 |
| gap | 1 |

Drops by reason: near-duplicate of ans-01 x1; key fact '7 of the' has no word, only numbers or a clause nu x1.

## 9. Budget used

Total: 140582 tokens, 0.1 s of LLM time, 142 calls.

| stage | wall seconds | LLM tokens | LLM calls | status |
|---|---|---|---|---|
| load_documents | 0.08 | 0 | 0 | ok |
| intake | 0.01 | 6015 | 5 | ok |
| groundability | 0.01 | 0 | 0 | ok |
| generate | 0.01 | 2312 | 4 | ok |
| evalgen | 0.07 | 7100 | 23 | ok |
| calibrate_judge | 0.01 | 2775 | 8 | ok |
| prompt_tournament | 0.16 | 60849 | 51 | ok |
| baseline_and_optimise | 0.22 | 61531 | 51 | ok |

## 10. Caveats

- This run used the MOCK backend: it is a pipeline smoke test and carries no information about model quality.
- Small eval set: 24 cases (17 DEV, 7 holdout), single run with a fixed seed and no confidence interval. Per-type results rest on a handful of cases each.
- Holdout size: 7 case(s); one case is worth 14 percentage points of holdout pass rate, so small holdout differences are not evidence of anything.
- Same model family: the eval questions, the agent's answers and the judge all come from `mock` (judge = same model, so self-preference bias is possible; set FORGE_JUDGE_MODEL to use a different judge).
- Judge limits: facts are matched mostly lexically (numbers exactly, words fuzzily) and only unresolved paraphrases go to an LLM, so correct but unusually worded answers can be marked wrong and a lexically similar wrong answer can pass. Calibration references are extractive, so calibration says little about paraphrase handling.
- Eval cases are generated from the documents; the self-checks drop invalid ones but cannot show the set represents real user questions. 'Ambiguous' cases share their parent's facts and always sit in the same split as the parent.
- Retrieval is lexical (BM25); synonyms are handled only by the query expansions the critic adds.
