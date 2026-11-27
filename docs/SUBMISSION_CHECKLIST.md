# Submission checklist

Tick only what you have verified yourself in this checkout. Commands assume the repo root and the `.venv` active.

## Frozen code
- [ ] Pipeline code is unchanged since the freeze commit: `git diff 8206ad4 --stat -- forgeai app.py` is empty (docs, tests and scripts may differ)
- [ ] `pip install -r requirements-dev.txt && python -m pytest -q` is green (429 on the freeze commit)
- [ ] Working tree clean before every real run, so `scorecard.json` records `git_dirty: false`

## Real-model runs (the critical path)
- [ ] `PYTHON=.venv/Scripts/python.exe scripts/run_demos.sh quick` finished; wall time noted; `runs/rehearsal_it/report.md` read
- [ ] Full set: `PYTHON=.venv/Scripts/python.exe scripts/run_demos.sh` (hr, procurement, rehearsal_it); or Groq: `BACKEND=openai GROQ_API_KEY=... PYTHON=.venv/Scripts/python.exe scripts/run_demos.sh`
- [ ] Each `runs/<demo>/scorecard.json` has `run.backend` of `ollama` or `openai`, `git_dirty: false`, and the freeze commit
- [ ] Each `report.md` read end to end: no unexplained stage errors
- [ ] `python scripts/fill_readme_results.py` run; `git diff README.md` shows only the Results section changed
- [ ] `python -m pytest -q` still green with the real runs present (`tests/test_demos.py` checks that no mock run sits outside `runs/_smoke_mock`)
- [ ] If a number surprises you, say so in the README rather than re-running until it looks better

## Stretch goals
- [ ] Human baseline: write `demos/<demo>/baseline_prompt.md` BY HAND (the files hold a `TODO(human)` marker and `scripts/human_baseline.py` refuses to run until it is gone), without reading `evalset.json`
- [ ] `python scripts/human_baseline.py --run runs/hr --prompt demos/hr/baseline_prompt.md --backend <same as the run> [--model ...]`; copy `runs/hr/baseline/comparison.md` into the README stretch table and flip "not done" to "done"; repeat for the other demos or say which were done
- [ ] Regression mode shown on a real run with one edited document (`python -m forgeai regress --old runs/hr --docs <edited copy>`); keep only output you produced
- [ ] Hosted app deployed per `docs/DEPLOY.md`; open the URL in a private window, build the rehearsal example, chat, download the zip, upload it again in the Chat tab

## Documents
- [ ] README: Status paragraph updated (it still says real-model results are pending), Results filled, demo-video link replaces "link to be added"
- [ ] README commands and flags match `python -m forgeai build --help`, `chat --help`, `regress --help`
- [ ] `docs/DEPLOY.md` states the Python version and provider you actually deployed with
- [ ] `docs/REVIEW_PREP.md`: re-read answers 1, 3, 8 and 9 against the final numbers; add one sentence with the real holdout figure
- [ ] `docs/VIDEO_SCRIPT.md` `<...>` slots filled from the reports; video recorded and uploaded; link in README

## Hygiene
- [ ] `git grep -nIE "gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{20,}"` prints nothing; `.streamlit/secrets.toml` is not tracked
- [ ] `runs/*/llm_calls.jsonl` contain document text (keys are redacted). Fine for the synthetic demo documents; do not commit real company documents
- [ ] Final push of `claude/modest-shannon-olhgjh` AND `main`; `git ls-remote origin` shows the same hash for both
- [ ] A fresh clone passes: `git clone <url> /tmp/fresh && cd /tmp/fresh && pip install -r requirements-dev.txt && python -m pytest -q`
