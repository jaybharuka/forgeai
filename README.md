# ForgeAI - the agent that builds agents

ForgeAI takes **a one-paragraph brief and a folder of documents** and, running unattended on a **small open model**
(default `qwen2.5:3b` via Ollama), produces **a working, tested question-answering agent**: system prompt, retrieval
configuration, tool selection, output contract and an auto-generated eval set. It then improves its own agent until the evals
pass or the budget runs out, and writes an **honest report** of what worked, what still fails and why.

The central design problem: *a 3B model cannot be trusted to check its own work.* So every stage is wrapped in checks
that do not depend on the model's goodwill - deterministic gates, verification of every generated test case, a judge that is
deterministic first, and a critic that applies targeted, evidence-based fixes and **reverts anything that hurts**.

> **Status.** The pipeline, both demos' inputs, the web app, regression mode and the test suite are complete. Real-model results are
> inserted in the [Results](#results) section from the committed run artifacts (never typed by hand); until that is done, the only
> committed runs are the clearly labelled mock smoke runs in `runs/_smoke_mock/`, which say nothing about model quality.

## Contents
[Architecture](#architecture) | [The 9 requirements](#how-each-requirement-is-met) | [Design decisions](#design-decisions-and-trade-offs) | [Setup](#setup) |
[Commands](#commands) | [A run folder](#what-a-run-folder-contains) | [Demos](#the-demos) | [Results](#results) | [Stretch goals](#stretch-goals) |
[Known limitations](#known-limitations) | [Tests](#tests) | [Layout](#repository-layout)

## Architecture

```mermaid
flowchart TD
    B["brief.txt"] --> I
    D["documents/ (pdf, md, txt, csv, docx)"] --> I
    subgraph F["Factory (python -m forgeai build) - every stage isolated: a failure is recorded, the run continues"]
        I["1. Intake<br/>profile each doc (LLM)<br/>at most 5 questions, each with a default<br/>answer source recorded: requester / assumed"] --> RQ["requirements.json / .md"]
        RQ --> GR["2. Groundability guard<br/>per must-answer topic:<br/>lexical coverage (deterministic) + strict LLM verdict"]
        GR -->|gaps| GN
        RQ --> GN["3. Agent generator<br/>3 prompt variants + code-enforced rules<br/>retrieval config from corpus statistics<br/>tool proposals -> deterministic gate"]
        GN --> EV["4. Eval generator<br/>6 case types, every case self-checked, drops audited<br/>stratified, group-aware DEV 70% / HOLDOUT 30%"]
        EV --> CAL["5. Judge calibration<br/>references should pass, borrowed answers should fail"]
        CAL --> TN["6. Prompt tournament (DEV only)"]
        TN --> LP["7. Critic loop (max 3)<br/>classify DEV failures with evidence<br/>one targeted fix per category<br/>revert if DEV drops"]
        LP --> RP["8. report.md + scorecard.json"]
    end
    GN --> AG[("agent.json + knowledge/")]
    LP --> AG
    AG --> RUN["Runner (any agent.json)<br/>BM25 retrieval -> JSON tool loop (max 3 calls)<br/>-> contract enforcement"]
    RUN --> CLI["chat CLI / :debug"]
    RUN --> APP["Streamlit app"]
    EV -. "judge: facts, grounding, citations, refusals" .-> LP
```

Everything the factory knows is written to the run folder, so a result can always be traced back: which prompt produced which case,
which check dropped which case, which failure was classified how and why, which change was kept or reverted.

## How each requirement is met

| # | Requirement | Where | How |
|---|---|---|---|
| 1 | **Intake interviewer** | `forgeai/intake.py`, prompts `intake_*.md` | LLM profiles each document (summary + topics, with a deterministic fallback). At most **5 questions, enforced in code twice**: `select_questions` truncates the model's list, `Interviewer.ask` raises `QuestionCapExceeded` on a 6th. Answers come from the CLI, `answers.json` (keyed by field) or `--unattended` (defaults; never reads stdin). Every answer records `requester` vs `assumed`, and each requirements field records its provenance. Writes `requirements.json` / `.md`. |
| 2 | **Groundability guard** | `intake.py` (`check_groundability`) | Per must-answer topic: retrieve with the topic **plus overlapping document-profile phrases**; lexical coverage of the topic's terms in the top-3 chunks (deterministic) and a strict LLM verdict with a quoted evidence sentence that is verified against the passages. `final = min(lexical, LLM)`: the deterministic signal can veto an optimistic model, never the reverse. Exception: lexical *no* + LLM *yes* with a quote verified in the **top-2** passages is a vocabulary mismatch -> *partial*, not a false gap. Both signals and `signals_disagree` are stored; gaps are flagged in `requirements.md`, forced into the prompt, and each gets a must-refuse eval case. |
| 3 | **Agent generator** | `forgeai/generator.py` | Declarative `agent.json`: system prompt, `prompt_patches[]`, retrieval (`chunk_size`, `overlap`, `top_k`, `min_score`, `diversify`, `query_expansions`) **derived from document statistics with a written rationale**, tools + `tool_config` + `tool_decisions`, JSON-schema output contract, generation params, refusal info. `knowledge/` is copied next to it. `enforce_prompt` **appends deterministically** any non-negotiable rule the model dropped (context-only, cite sources, refuse gaps), every must-refuse topic, every gap and the escalation text. All three prompt variants are stored. |
| 4 | **Tool registry and gate** | `forgeai/tools.py` | `csv_lookup`, `calculator` (AST whitelist, **no `eval`**; any result above 1e15 is refused as "out of range" on purpose (so `2**100` is an error, not a number), as is a power with an exponent above 100 or a base above 1e6), `weather` (open-meteo, keyless, geocoding), `current_date` (offset). Each tool has a precondition and need-signal patterns. The LLM proposes tools; a **deterministic gate** attaches a tool only if the precondition holds **and** a need signal appears in the *requester's own words* (brief, topics, capabilities, non-assumed answers), never in the LLM's justification. If the LLM missed a tool but the precondition holds and **>= 2 distinct signals** appear, the gate **overrides** (logged as such; listed separately in the report). Every decision is logged. |
| 5 | **Eval generator** | `forgeai/evalgen.py`, prompts `evalgen_*.md` | >= 20 cases from the documents: `answerable` (chunks spread over docs, figure-rich first), `csv_row` (templates, deterministic values), `multi_doc` (chunk pairs from different docs sharing vocabulary), `ambiguous` (informal rephrasings), `out_of_scope`, `gap` (one per gap). **Self-checks, every drop logged:** key facts fuzzy-matched in the source (numbers exact), no clause-number "facts", no answer leaks, multi-doc facts from both passages, refusal questions that look answerable (BM25 coverage) dropped, near-duplicates (Jaccard > 0.7) dropped. Extra rounds on unused chunks; on small corpora a second case per chunk about *different* facts; an honest shortfall is recorded, **never padded**. Stratified, **group-aware** DEV/HOLDOUT split. All prompts are `.md` templates in `forgeai/prompts/`. |
| 6 | **Judge** | `forgeai/judge.py` (docstring explains the defences) | Facts: deterministic fuzzy match with number/currency/percent normalisation; the LLM is asked only about *unresolved* facts, one atomic present/absent question each, in shuffled order; a missing figure is **numerically vetoed** (written numbers one..twenty handled). Grounding: every number in the answer must appear in the context, tool output or question (list numbering, years in the question, file names ignored); low content-word support -> LLM lists unsupported claims. Citations scored against `expected_sources`. Refusals: contract flag + regex; a partial refusal counts only without ungrounded specifics. Formula as specified. **No pairwise comparison, no "how good" question, no reference answer shown**, `FORGE_JUDGE_MODEL` selects a separate judge. **Calibration** before scoring (references should pass, borrowed answers should fail); agreement < 0.75 marks the run's judge **unreliable** in the report. |
| 7 | **Critic-optimiser** | `forgeai/critic.py`, `forgeai/tournament.py` | Every DEV failure is classified `retrieval_miss > wrong_refusal > hallucination > prompt_defect` with the **evidence of the check that fired**. One **targeted** change per category per iteration: retrieval fixes come from a deterministic diagnosis (`top_k` +2 up to 10, `min_score` floor, `query_expansions` mapping question terms to corpus terms, larger `chunk_size`/`overlap`); prompt categories get one LLM-proposed rule in `prompt_patches` (hallucination also sets temperature 0). **Anti-overfitting guard:** a rule is rejected if it contains a key fact, a number from any eval case or 6+ consecutive words of an eval question. Dedupe, cap 6 patches, no verbatim retry of a reverted rule. DEV only decides; a DEV drop > 0.01 is **reverted** (that fix is marked tried and the next iteration applies the next-best untried one; two consecutive reverts stop). Early stop: all DEV pass / gain < 0.02 after a kept iteration / budget. Every change is in `iterations.jsonl` with targeted cases, how many now pass, and dev/holdout/overall before and after. The final `agent.json` is the **best-DEV** version, not the last. |
| 8 | **Honest report** | `forgeai/report.py`, `forgeai/factory.py` | `report.md` is rendered purely from `scorecard.json`: headline numbers, per-iteration table (dev/holdout/overall/by type), prompt tournament, change log incl. reverted and rejected changes, every remaining failure with category + evidence + why, gaps, tool decisions and overrides, judge calibration (with an **UNRELIABLE** banner), budget per stage, caveats generated from the actual run. A 100% pass rate is flagged as *suspicious*; a mock run, an uncommitted tree or a run resumed on different code is bannered. |
| 9 | **Runnable product** | `forgeai/runner.py`, `forgeai/cli.py`, `app.py` | `python -m forgeai chat runs/<x>/agent.json` loads **any** definition (only `agent.json` + its `knowledge/` are needed). BM25 retrieval -> JSON tool-call loop (<= 3 calls; a tool the agent was not given cannot run) -> answer in the contract. The contract is **enforced deterministically**: citations mapped to real document ids and invalid ones flagged, `refused` coerced and cross-checked with a refusal regex, missing fields defaulted, `contract_valid` set. Every result carries the retrieved chunks and the tool calls. `:debug` shows retrieval with scores. |

## Design decisions and trade-offs

- **BM25, not embeddings.** It is deterministic, needs no model download, and its misses are *explainable*: "the target chunk ranked 7th
  because the question said *holiday* and the document says *annual leave*". That explainability is what lets the critic apply a
  *targeted* fix (raise `top_k`, add an expansion, change chunk size) instead of guessing. Cost: no semantic matching beyond what the
  expansions add. Embeddings are the obvious future option, ideally fused with BM25.
- **Deterministic first, LLM only where needed.** Gates, validators and the judge's fact matching run in plain Python; the model is a
  proposer or a tie-breaker, never the final authority. A mistake by the model can degrade a field but not corrupt the pipeline.
- **Rules the model must not forget are enforced in code, not asked for in the prompt** (the 5-question cap, the refuse-and-escalate
  rules, tool gating, the output contract).
- **Holdout discipline.** The optimiser sees DEV failures only; HOLDOUT is scored every iteration but never used for a decision. The
  split is group-aware (a rephrased or second question always sits with its source case), so a DEV failure cannot reveal a HOLDOUT fact.
  The report states in words whether DEV gains carried over - and when they did not.
- **Revert-on-drop, one fix at a time.** Changes are small and attributable. A reverted fix is never retried verbatim, and after a revert the
  next iteration applies a single next-best fix so the effect can be attributed.
- **Never pad.** If the self-checks leave fewer than 20 eval cases, the report says so; it does not lower the bar.
- **Provenance.** `scorecard.json` and the report header record the git commit (and whether the tree was clean), model, backend and
  timestamp, so each committed run is tied to the code that produced it. Resuming a run on different code is recorded and flagged.
- **The mock backend exists for tests and offline smoke runs only.** It is a heuristic stub (`mock_llm.py`); anything it produces lives under
  `runs/_smoke_mock/`, carries a banner, and a test fails if a mock run appears anywhere else.

## Setup

```bash
git clone <this repository> && cd forgeai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # to RUN or host it: requests, pypdf, streamlit
ollama pull qwen2.5:3b                   # the default model (needs Ollama running: `ollama serve`)
pip install -r requirements-dev.txt      # to TEST: the above + pytest + reportlab (regenerates the demo PDFs)
python -m pytest -q                      # the whole suite runs on the mock backend, offline
```

Python 3.10+; the test suite was last run on Python 3.11.9 (Windows 11). Other versions are unverified.

Other backends: `--backend openai` with `OPENAI_API_KEY` (or `GROQ_API_KEY`) and optionally `OPENAI_BASE_URL`
(default `https://api.groq.com/openai/v1`, model `llama-3.1-8b-instant`); `FORGE_MODEL` sets the model, `FORGE_JUDGE_MODEL` a separate judge.

## Commands

```bash
# build an agent (the three demos, with a real model; resumable)
scripts/run_demos.sh                  # hr, procurement, rehearsal_it  ->  runs/<demo>/   (BACKEND=openai for Groq)
scripts/run_demos.sh quick            # only the rehearsal demo, to time a run first
BACKEND=mock scripts/run_demos.sh     # offline smoke test only  ->  runs/_smoke_mock/

# one build, by hand
python -m forgeai build --brief demos/hr/brief.txt --docs demos/hr/docs --out runs/hr \
       --answers demos/hr/answers.json --unattended --max-iters 3 --candidates 3 \
       [--checkpoint] [--budget-tokens N] [--budget-seconds S] [--resume] [--force] [--backend ollama --model qwen2.5:3b]

python -m forgeai chat runs/hr/agent.json [--debug]          # talk to any agent.json; type :debug to toggle retrieval/tool view
python -m forgeai chat runs/hr/agent.json --once "How many days of annual leave do I get?"   # one question, print the result, exit
python -m forgeai eval runs/hr/agent.json --split holdout    # re-score an agent on its run's eval set
python -m forgeai regress --old runs/hr --docs new_docs      # documents changed: what broke, what got fixed, what is invalid
streamlit run app.py                                         # web app (Factory tab + Chat tab)

python scripts/make_demo_docs.py [--check]                   # regenerate the demo PDFs from their markdown sources
python scripts/fill_readme_results.py                        # fill the Results section below from runs/*/scorecard.json
```

`--answers` and `--unattended` combine: answers from the file are used, anything unanswered takes its default, and nothing ever prompts.
`--checkpoint` pauses after requirements so you can edit `requirements.json` (ignored with `--unattended`).

## What a run folder contains

`requirements.json/.md` (with answer provenance and gaps) | `groundability.json` (both signals per topic) | `knowledge/` (the documents; the agent is
self-contained) | `agent_v0.json` ... (every candidate) and `agent.json` (the best-DEV one) | `evalset.json` (cases, per-type counts, split,
**audit of every dropped case**) | `calibration.json` | `tournament.json` | `results_iter{n}.json` (every answer, retrieval and judgement) |
`iterations.jsonl` (the change log) | `scorecard.json` + `report.md` | `provenance.json` | `llm_calls.jsonl` (every model call; API keys and key-shaped strings are redacted, but prompts contain your documents) | `run.log`.

## The demos

All documents are **synthetic**, written by Claude from the prompts recorded in each `SYNTHESIS.md`; nothing is real company data.

| demo | what it is | traps deliberately built in |
|---|---|---|
| `demos/hr` | HR policy assistant for shore staff of a fictional shipping company; 3 PDFs (leave, travel & expenses, code of conduct) | "holidays/PTO" vs "annual leave"; a carry-over exception for staff under 1 year; a leave <-> travel cross-reference; USD 55 vs 75 allowances; the brief asks for payroll tax / salary slips (**not covered -> gap**); business travel in the brief but **no weather tool** |
| `demos/procurement` | ship-spares procurement assistant; a 40-row catalogue CSV + 2 supplier terms PDFs | look-alike part numbers (`MP-4410` / `MP-4410A`); the same part at two suppliers with different prices; two suppliers' terms identical in structure but different in every figure; the brief needs `csv_lookup` + `calculator` + `current_date`, mentions vessels and ports (**no weather**), and asks for live steel prices / FX rates (**not covered -> gap**) |
| `demos/rehearsal_it` | IT-helpdesk brief over 2 short documents; the stand-in for an unseen brief | none on purpose. **Nothing is ever tuned on it**: it is run, and reported as it comes out |

## Results

<!-- RESULTS:START -->
_No real-model runs are committed yet, so there are no results to show. This section is filled from `runs/*/scorecard.json` by `python scripts/fill_readme_results.py`; no number in this README comes from the mock backend._
<!-- RESULTS:END -->

Read each `runs/<demo>/report.md` for the per-iteration table, every remaining failure with its category, and the caveats. The numbers
come from a small, auto-generated eval set judged by the same model family that generated it: they show whether the factory's fixes helped
on *those* cases, not that the agent is correct.

## Stretch goals

| | status |
|---|---|
| Prompt tournament (strict / helpful / concise on DEV, tie -> strict, table in the report) | done (`tournament.py`) |
| Budget enforcement (early stop when DEV gain < 0.02, or remaining budget < last iteration's cost) | done (`critic.py`, `llm.Budget`) |
| Human checkpoint (`--checkpoint`) | done (`factory.py`) |
| Regression mode (`regress`; "case invalidated" reported separately from "agent regressed") | done (`regression.py`) |
| Streamlit app (Factory + Chat tabs; deployable with the `openai` backend and secrets - see [docs/DEPLOY.md](docs/DEPLOY.md)) | done (`app.py`) |
| Factory vs hand-written baseline prompt | **not done** |

## Known limitations

- **The eval set is small and self-made.** ~20-30 cases, generated and judged by the same model family (set `FORGE_JUDGE_MODEL` to separate
  them). One holdout case is worth 15-20 percentage points, so holdout differences are noise unless large. Single run, one seed, no confidence intervals.
- **The judge is mostly lexical.** Numbers are matched exactly and words fuzzily; unusually phrased correct answers can be marked wrong, and
  calibration uses *extractive* references, so it says little about paraphrase handling.
- **A verified quote proves the sentence exists, not that it is about the topic.** The groundability rescue (lexical *no* + LLM *yes*) therefore
  requires the quote to sit in the top-2 retrieved passages, which narrows but does not remove the risk of a wrong rescue.
- **Retrieval is lexical.** Synonyms are only handled by the expansions the critic adds. Tables inside PDFs are only as good as the text
  extraction; there is no OCR, so scanned PDFs yield nothing (reported as such).
- **A 3B model is weak at the creative steps** (requirements drafting, question writing, rule proposing). The pipeline is built to survive
  that - validated JSON, retries with the error fed back, fallbacks, self-checks, a guard on proposed rules - but quality is still bounded by the model.
- **The prompt tournament compares three prompts on ~15-20 DEV cases**, so close scores are not a meaningful difference (the report says so).
- **Regression mode** compares one old run with one rebuild; a flipped case can be seed noise.
- **Hosted use** sends documents to the model provider and is subject to its rate limits; see [docs/DEPLOY.md](docs/DEPLOY.md).

## Tests

`python -m pytest -q` - the whole suite runs offline on the mock backend. It covers calculator safety, the tool gate on the *real* demo briefs, chunking and BM25,
`fact_in_text`, JSON repair and retries, the 5-question cap, `--unattended` never calling `input()`, the judge's defences (numeric veto, shuffle
stability, verbosity, refusal false positives), every critic fix and guard, the loop rules (revert, early stop, resume), `--resume` after each artifact is truncated mid-write (artifacts are written atomically), 11 unseen-input corpora, calculator fuzzing, zip path-traversal forms, an end-to-end factory run on a
fixture folder, regression, the web app (through Streamlit's test harness), the run script, and that no mock output can pose as a result.

## Repository layout

```
forgeai/   llm.py mock_llm.py docs.py tools.py intake.py generator.py runner.py evalgen.py judge.py critic.py tournament.py
           factory.py report.py regression.py fsutil.py cli.py __main__.py  prompts/*.md
app.py     Streamlit app            scripts/  run_demos.sh make_demo_docs.py fill_readme_results.py
demos/     hr  procurement  rehearsal_it   (brief.txt, answers.json, SYNTHESIS.md, source/*.md, docs/*)
runs/      real runs + _smoke_mock/   tests/   docs/DEPLOY.md   .streamlit/
```

**Demo video:** _link to be added_
