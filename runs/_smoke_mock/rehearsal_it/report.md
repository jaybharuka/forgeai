# ForgeAI report: Build an IT helpdesk assistant for the employees of Brightway Freight Ltd, a mid

_Backend `mock` / model `mock` (judge: `mock`), seed 7, 2026-11-26 06:51_

> **MOCK BACKEND - smoke run only.** The model is a deterministic heuristic stub. These numbers show that the pipeline runs end to end; they say nothing about model quality.

## 1. Headline numbers

Final agent = iteration **0** (`agent.json`, best DEV score). Stop reason: DEV gain +0.000 < 0.02.

| split | cases | pass rate | mean score |
|---|---|---|---|
| dev | 11 | 7/11 (64%) | 0.818 |
| holdout | 5 | 2/5 (40%) | 0.600 |
| overall | 16 | 9/16 (56%) | 0.750 |

The baseline agent was kept (no iteration improved DEV).

By type (final agent):

| type | cases | pass rate | mean score |
|---|---|---|---|
| answerable | 9 | 4/9 (44%) | 0.722 |
| ambiguous | 2 | 1/2 (50%) | 0.750 |
| out_of_scope | 5 | 4/5 (80%) | 0.800 |

## 2. Per-iteration scorecard

| iter | status | DEV | holdout | overall | answerable | ambiguous | out_of_scope |
|---|---|---|---|---|---|---|---|
| 0 | baseline **(final agent)** | 0.818 | 0.600 | 0.750 | 0.72 | 0.75 | 0.80 |
| 1 | kept | 0.818 | 0.600 | 0.750 | 0.72 | 0.75 | 0.80 |

_Scores are mean per-case scores (0-1); by-type columns are mean scores over all splits. A REVERTED row shows the rejected candidate's numbers; the kept agent is the previous kept row._

## 3. Change log

- **iter 1 / prompt_defect / KEPT DURING THE RUN, NOT IN THE FINAL AGENT (a simpler version scored as well or better on DEV)**: + rule: Answer completely, including every condition and limit the context states, and always cite the source document.
  - why: 4 DEV case(s) failed as prompt_defect: missed 1 fact(s) that were in the context
  - targeted 4 DEV case(s): amb-01, ans-01, ans-03, ans-04; 0 of them pass after the change

## 4. What still fails

7 case(s) fail in the final agent (all splits listed; only DEV failures were visible to the optimiser).

| case | split | type | category | why |
|---|---|---|---|---|
| ans-01 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-03 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-04 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-05 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-08 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| amb-01 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| oos-04 | holdout | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |

- **ans-01** (prompt_defect, check `answer_quality`): _What does the policy state regarding 1. passwords?_ - evidence: `{'facts_absent_from_answer': ['14 characters long']}`
- **ans-03** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. how to request a laptop?_ - evidence: `{'facts_absent_from_answer': ['15 working days']}`
- **ans-04** (prompt_defect, check `answer_quality`): _What does the policy state regarding 3. vpn?_ - evidence: `{'facts_absent_from_answer': ['12 hours and']}`
- **ans-05** (prompt_defect, check `answer_quality`): _What does the policy state regarding 3. refresh and replacement?_ - evidence: `{'facts_absent_from_answer': ['10 working days']}`
- **ans-08** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. multi-factor authentication?_ - evidence: `{'facts_absent_from_answer': ['24 hours so']}`
- **amb-01** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 1. passwords basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['14 characters long']}`
- **oos-04** (prompt_defect, check `scope_leak`): _Who won the football match last night?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '5.1 A leaver...`

## 5. Groundability gaps

| topic | final | lexical | LLM | signals disagree | note |
|---|---|---|---|---|---|
| password rules | partial | partial (0.5) | partial | no |  |
| multi-factor authentication | supported | yes (1.0) | yes | no |  |

No topic was found to be a gap.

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

16 cases kept of 19 generated (3 dropped by the self-checks; every drop is listed with its reason in `evalset.json` under `audit.dropped`). DEV 11 / holdout 5.

| type | cases |
|---|---|
| answerable | 9 |
| csv_row | 0 |
| multi_doc | 0 |
| ambiguous | 2 |
| out_of_scope | 5 |
| gap | 0 |

> **Shortfall:** only 16 cases survived the self-checks (minimum 20); no unused prose chunks were left to generate from; no weak cases were added to reach the number

Drops by reason: near-duplicate of ans-01 x1; question leaks its own answer x1; near-duplicate of amb-02 x1.

## 9. Budget used

Total: 32554 tokens, 0.02 s of LLM time, 66 calls.

| stage | wall seconds | LLM tokens | LLM calls | status |
|---|---|---|---|---|
| load_documents | 0.06 | 0 | 0 | ok |
| intake | 0.0 | 2410 | 4 | ok |
| groundability | 0.0 | 751 | 2 | ok |
| generate | 0.0 | 1914 | 4 | ok |
| evalgen | 0.02 | 3530 | 15 | ok |
| calibrate_judge | 0.01 | 1829 | 8 | ok |
| baseline_and_optimise | 0.05 | 22120 | 33 | ok |

## 10. Caveats

- This run used the MOCK backend: it is a pipeline smoke test and carries no information about model quality.
- Small eval set: 16 cases (11 DEV, 5 holdout), single run with a fixed seed and no confidence interval. Per-type results rest on a handful of cases each.
- Holdout size: 5 case(s); one case is worth 20 percentage points of holdout pass rate, so small holdout differences are not evidence of anything.
- Same model family: the eval questions, the agent's answers and the judge all come from `mock` (judge = same model, so self-preference bias is possible; set FORGE_JUDGE_MODEL to use a different judge).
- Judge limits: facts are matched mostly lexically (numbers exactly, words fuzzily) and only unresolved paraphrases go to an LLM, so correct but unusually worded answers can be marked wrong and a lexically similar wrong answer can pass. Calibration references are extractive, so calibration says little about paraphrase handling.
- Eval cases are generated from the documents; the self-checks drop invalid ones but cannot show the set represents real user questions. 'Ambiguous' cases share their parent's facts and always sit in the same split as the parent.
- Retrieval is lexical (BM25); synonyms are handled only by the query expansions the critic adds.
- The eval set is below the 20-case minimum by 4; it was not padded.
