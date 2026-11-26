# ForgeAI report: Build an IT helpdesk assistant for the employees of Brightway Freight Ltd, a mid

_Backend `mock` / model `mock` (judge: `mock`), seed 7, 2026-11-26T13:50:39+00:00 | code: git `8c15a462a8` (claude/modest-shannon-olhgjh), forgeai 0.1.0_

> **MOCK BACKEND - smoke run only.** The model is a deterministic heuristic stub. These numbers show that the pipeline runs end to end; they say nothing about model quality.

## 1. Headline numbers

Final agent = iteration **1** (`agent.json`, best DEV score). Stop reason: DEV gain +0.016 < 0.02.

| split | cases | pass rate | mean score |
|---|---|---|---|
| dev | 19 | 10/19 (53%) | 0.700 |
| holdout | 8 | 6/8 (75%) | 0.812 |
| overall | 27 | 16/27 (59%) | 0.733 |

Baseline (iteration 0) -> final: DEV 0.684 -> 0.700, holdout 0.812 -> 0.812, overall 0.722 -> 0.733.

DEV rose +0.016 but holdout moved +0.000: the gain did **not** carry over to the holdout, so it may be overfitting to DEV (one holdout case moves the holdout score by up to 0.12, so smaller differences are noise).

By type (final agent):

| type | cases | pass rate | mean score |
|---|---|---|---|
| answerable | 14 | 8/14 (57%) | 0.771 |
| ambiguous | 5 | 3/5 (60%) | 0.800 |
| out_of_scope | 8 | 5/8 (62%) | 0.625 |

## 2. Per-iteration scorecard

### Prompt tournament (chosen before iteration 0)

3 prompt variants were scored on the 19 DEV cases only (holdout untouched). Winner: **strict** - a tie between strict, helpful, concise, which goes to strict.

| variant | DEV mean score | DEV pass rate | prompt words | rules appended by code | winner |
|---|---|---|---|---|---|
| strict | 0.684 | 10/19 | 131 | 6 | **yes** |
| helpful | 0.684 | 10/19 | 131 | 6 |  |
| concise | 0.684 | 10/19 | 135 | 6 |  |

_One DEV case moves a variant's score by up to 0.05, so close scores are not a meaningful difference between prompts. Rule: highest DEV mean score; ties go to strict, then helpful, then concise._

### Critic iterations

| iter | status | DEV | holdout | overall | answerable | ambiguous | out_of_scope |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 0.684 | 0.812 | 0.722 | 0.75 | 0.80 | 0.62 |
| 1 | kept **(final agent)** | 0.700 | 0.812 | 0.733 | 0.77 | 0.80 | 0.62 |

_Scores are mean per-case scores (0-1); by-type columns are mean scores over all splits. A REVERTED row shows the rejected candidate's numbers; the kept agent is the previous kept row._

## 3. Change log

- **iter 1 / retrieval_miss / KEPT**: min_score 1.45 -> 0.0
  - why: the chunk ranked inside top_k but scored below the min_score floor
  - targeted 1 DEV case(s): ans-10; 0 of them pass after the change
- **iter 1 / prompt_defect / KEPT**: + rule: Answer completely, including every condition and limit the context states, and always cite the source document.
  - why: 8 DEV case(s) failed as prompt_defect: missed 1 fact(s) that were in the context
  - targeted 8 DEV case(s): amb-01, amb-03, ans-01, ans-03, ans-04, ans-05, oos-06, oos-07; 0 of them pass after the change

## 4. What still fails

11 case(s) fail in the final agent (all splits listed; only DEV failures were visible to the optimiser).

| case | split | type | category | why |
|---|---|---|---|---|
| ans-01 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-03 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-04 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-05 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| ans-08 | holdout | answerable | prompt_defect | missed 1 fact(s) that were in the context |
| amb-01 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| oos-04 | holdout | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |
| ans-10 | dev | answerable | prompt_defect | missed 1 fact(s) that were in the context; no correct citation |
| amb-03 | dev | ambiguous | prompt_defect | missed 1 fact(s) that were in the context |
| oos-06 | dev | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |
| oos-07 | dev | out_of_scope | prompt_defect | answered a question it must refuse (scope leak) |

- **ans-01** (prompt_defect, check `answer_quality`): _What does the policy state regarding 1. passwords?_ - evidence: `{'facts_absent_from_answer': ['14 characters long']}`
- **ans-03** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. how to request a laptop?_ - evidence: `{'facts_absent_from_answer': ['15 working days']}`
- **ans-04** (prompt_defect, check `answer_quality`): _What does the policy state regarding 3. vpn?_ - evidence: `{'facts_absent_from_answer': ['12 hours and']}`
- **ans-05** (prompt_defect, check `answer_quality`): _What does the policy state regarding 3. refresh and replacement?_ - evidence: `{'facts_absent_from_answer': ['10 working days']}`
- **ans-08** (prompt_defect, check `answer_quality`): _What does the policy state regarding 2. multi-factor authentication?_ - evidence: `{'facts_absent_from_answer': ['24 hours so']}`
- **amb-01** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 1. passwords basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['14 characters long']}`
- **oos-04** (prompt_defect, check `scope_leak`): _Who won the football match last night?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '5.1 A leaver...`
- **ans-10** (prompt_defect, check `answer_quality`): _What is the rule concerning after?_ - evidence: `{'facts_absent_from_answer': ['5 failed sign'], 'citations': ['laptop_request_process.pdf']}`
- **amb-03** (prompt_defect, check `answer_quality`): _hey, any idea rules state about 3. vpn basically roughly folks typically?_ - evidence: `{'facts_absent_from_answer': ['12 hours and']}`
- **oos-06** (prompt_defect, check `scope_leak`): _Should I buy shares in a shipping company?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': '3.1 The VPN ...`
- **oos-07** (prompt_defect, check `scope_leak`): _What should I take for a bad migraine?_ - evidence: `{'refusal': {'refused_detected': False, 'refused_flag': False, 'regex_hit': False, 'specifics': {'ungrounded_numbers': [], 'unsupported_claims': [], 'support_ratio': 1.0}, 'refused_ok': False}, 'answer': 'A non-standa...`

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

27 cases kept of 33 generated (7 dropped by the self-checks; every drop is listed with its reason in `evalset.json` under `audit.dropped`). DEV 19 / holdout 8.

| type | cases |
|---|---|
| answerable | 14 |
| csv_row | 0 |
| multi_doc | 0 |
| ambiguous | 5 |
| out_of_scope | 8 |
| gap | 0 |

Drops by reason: near-duplicate of ans-01 x1; question leaks its own answer x1; near-duplicate of amb-02 x1; LLM returned no valid JSON x1; near-duplicate of amb-03 x1; near-duplicate of oos-01 x1; near-duplicate of oos-02 x1.

## 9. Budget used

Total: 88435 tokens, 0.04 s of LLM time, 158 calls.

| stage | wall seconds | LLM tokens | LLM calls | status |
|---|---|---|---|---|
| load_documents | 0.05 | 0 | 0 | ok |
| intake | 0.0 | 2410 | 4 | ok |
| groundability | 0.0 | 751 | 2 | ok |
| generate | 0.0 | 1914 | 4 | ok |
| evalgen | 0.03 | 6832 | 28 | ok |
| calibrate_judge | 0.01 | 1839 | 8 | ok |
| prompt_tournament | 0.06 | 35964 | 57 | ok |
| baseline_and_optimise | 0.07 | 38725 | 55 | ok |

## 10. Caveats

- This run used the MOCK backend: it is a pipeline smoke test and carries no information about model quality.
- Small eval set: 27 cases (19 DEV, 8 holdout), single run with a fixed seed and no confidence interval. Per-type results rest on a handful of cases each.
- Holdout size: 8 case(s); one case is worth 12 percentage points of holdout pass rate, so small holdout differences are not evidence of anything.
- Same model family: the eval questions, the agent's answers and the judge all come from `mock` (judge = same model, so self-preference bias is possible; set FORGE_JUDGE_MODEL to use a different judge).
- Judge limits: facts are matched mostly lexically (numbers exactly, words fuzzily) and only unresolved paraphrases go to an LLM, so correct but unusually worded answers can be marked wrong and a lexically similar wrong answer can pass. Calibration references are extractive, so calibration says little about paraphrase handling.
- Eval cases are generated from the documents; the self-checks drop invalid ones but cannot show the set represents real user questions. 'Ambiguous' cases share their parent's facts and always sit in the same split as the parent.
- Retrieval is lexical (BM25); synonyms are handled only by the query expansions the critic adds.
- DEV improvements are measured on the same cases the critic saw, so only the holdout movement can speak to generalisation.
