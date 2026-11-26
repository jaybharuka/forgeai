# runs/

| folder | what it is |
|---|---|
| `hr/`, `procurement/` | the two demos, produced with a REAL model via `scripts/run_demos.sh` (Phase 7; not yet present) |
| `rehearsal_it/` | the unseen-brief stand-in: run, never tuned on |
| `_smoke_mock/` | MOCK-backend pipeline smoke runs. **Not model quality.** |

A run folder is self-contained: `agent.json` + `knowledge/` is the deliverable; `report.md` / `scorecard.json` explain it;
`iterations.jsonl`, `evalset.json`, `results_iter*.json`, `llm_calls.jsonl` are the audit trail.
