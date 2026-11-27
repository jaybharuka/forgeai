# Demo video script (about 5 minutes)

Record after the real runs are finished. Every number said aloud must be read from a committed `runs/<demo>/report.md`; the `<...>` slots below are for that.
Never show or present anything from `runs/_smoke_mock/` as a result. If it appears on screen at all, say "mock".

| time | screen | say |
|---|---|---|
| 0:00 | README title and the one-paragraph pitch | "ForgeAI takes a one-paragraph brief and a folder of documents and builds a tested question-answering agent, unattended, on a small open model. The hard part is that a model this small can't be trusted to check its own work, so every stage has a check that doesn't depend on it." |
| 0:25 | README mermaid diagram | Walk the stages left to right, one sentence each: intake (at most 5 questions), groundability guard, generator, eval generator, judge calibration, prompt tournament, critic loop, honest report. |
| 0:55 | `runs/rehearsal_it/` after `scripts/run_demos.sh quick` | "This is the brief the system had never seen. Nothing was tuned on it." Show `requirements.md` and the answer provenance (requester vs assumed). |
| 1:30 | `runs/hr/requirements.md`, `groundability.json` | "The brief asks about payroll tax. The documents don't cover it. The guard found that with two independent signals and made it a must-refuse case, instead of letting the agent invent an answer." |
| 2:00 | `runs/hr/report.md` header and per-iteration table | Read the real numbers: DEV `<dev>`, HOLDOUT `<holdout>`, overall `<overall>`. "DEV decides; HOLDOUT never does. Here is what happened to it: `<one sentence from the report>`." |
| 2:45 | Report: change log with a reverted change, rejected rules, remaining failures | "It reverts a fix that hurts. It rejects its own proposed rule if it copies eval content. And it lists what still fails and why." Show one real remaining failure. |
| 3:30 | `streamlit run app.py`, Chat tab, pick `runs/hr`, Debug on | Ask an in-scope question (citation plus retrieved chunks with scores), then the payroll question (refusal plus escalation text). Switch to `runs/procurement` and ask something that needs the calculator (tool call visible). |
| 4:15 | `python -m forgeai regress ...` summary line | "If the documents change, regress mode rebuilds and reports what broke, what got fixed, and which test cases became invalid, which is not the same as the agent regressing." Show only output you have actually produced. |
| 4:45 | README "Known limitations" | "Small self-made eval set, one seed, a mostly lexical judge. The numbers show whether the fixes helped on those cases, not that the agent is correct." |
| 5:00 | End card | Repo link. |

Before recording: `git status` clean, `git log -1` is the freeze commit or a docs-only successor, `python -m pytest -q` green, README Results filled by `scripts/fill_readme_results.py`.
Put the final video link in the README's last line (currently "link to be added") and tick it in `docs/SUBMISSION_CHECKLIST.md`.
