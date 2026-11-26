# MOCK smoke runs - not model quality

Everything in this folder was produced with `BACKEND=mock scripts/run_demos.sh`. The `mock` backend is a deterministic
heuristic stub (`forgeai/mock_llm.py`), **not a language model**. These runs only show that the pipeline executes end to end
(intake -> groundability -> generation -> eval set -> judge calibration -> critic loop -> report) on the three demo inputs.

**Do not quote any score from this folder as a result.** Every `report.md` here carries a `MOCK BACKEND` banner, and
`tests/test_demos.py` fails if a run outside this folder was made with the mock backend.

The real results are in `runs/hr/`, `runs/procurement/` and `runs/rehearsal_it/` (produced by `scripts/run_demos.sh` with Ollama).
