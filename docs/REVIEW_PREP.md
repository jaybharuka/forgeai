# Review prep: the 10 hardest questions, with answers tied to the code

Every answer names the function that does the work and the test that pins it. Where the honest answer is "this is a limit", it says so;
those limits are also in the README's *Known limitations*. Real-run numbers are deliberately absent: quote them from `runs/<demo>/report.md`
only after `scripts/fill_readme_results.py` has filled the README.

**1. The eval set is made by the same small model that is being tested, and judged by it too. Isn't that circular?**
Partly, and the report says so. What breaks the circle: every generated case is *verified without the model's goodwill* before it counts
(`evalgen.py`: key facts must fuzzy-match the source text with numbers exact, no answer leaks, near-duplicates at Jaccard > 0.7 dropped,
"refusal" questions that BM25 says look answerable dropped, every drop logged in `evalset.json` under the audit). The judge is deterministic
first (`judge.py`: `fact_in_text`, numeric veto, grounding check on numbers) and asks the LLM only about *unresolved* atomic facts. `FORGE_JUDGE_MODEL`
puts a different model on judging. Limit: the eval set is small (about 20-30 cases), single seed, no confidence intervals; one holdout case is worth 15-20 points.

**2. How do you know the judge itself is any good?**
`Judge.calibrate` (`judge.py`) runs *before* scoring: reference answers should pass, answers borrowed from other cases should fail. Agreement below
`CALIBRATION_MIN_AGREEMENT = 0.75` flips `calibration.reliable` to false and `report.py` prints a "JUDGE UNRELIABLE" banner over the run's scores.
Limit, stated in the report: the references are extractive, so calibration says little about paraphrase handling.

**3. What stops the optimiser from overfitting to the eval set?**
Three separate guards. (a) `evalgen.stratified_split` makes a group-aware DEV 70% / HOLDOUT 30% split (a rephrased case always sits with its source), and
`critic.py` decides on DEV only; HOLDOUT is scored every iteration but never used for a decision. (b) `critic.check_patch` rejects any proposed prompt rule that
contains an eval number or copies `NGRAM = 6` consecutive words of an eval question; `check_expansions` does the same for query expansions. (c) A DEV drop above
`DEV_DROP_TOLERANCE = 0.01` is reverted and never retried verbatim; two reverts in a row stop the loop. The final agent is the best-DEV version. The report states in
words whether DEV gains carried over to HOLDOUT. Limit: with only a handful of holdout cases, small differences are noise.

**4. Why BM25 and not embeddings?**
Determinism and *diagnosability*. `docs.BM25Index` needs no model download, and a retrieval miss is explainable ("target chunk ranked 7th because the question said
*holiday* and the document says *annual leave*"). `critic.diagnose_retrieval` turns that into a targeted fix (`top_k` +2 up to 10, `min_score`, `query_expansions`,
`chunk_size`). Cost: no semantic matching beyond those expansions; scanned PDFs yield nothing (no OCR) and that is reported. Embeddings fused with BM25 is the named future step.

**5. A 3B model cannot be trusted. Which guarantees do not depend on it behaving?**
The 5-question cap is enforced twice in code (`intake.select_questions` truncates, `Interviewer.ask` raises `QuestionCapExceeded` on the 6th). Tool attachment is a
deterministic gate (`tools.gate_tools`): precondition AND a need signal in the *requester's own words*, never the LLM's justification; a tool the LLM missed is attached only
with at least 2 distinct signals (`OVERRIDE_MIN_SIGNALS`) and logged as an override. The runner cannot run a tool the agent was not given (`tools.call_tool`'s `allowed` list).
`generator.enforce_prompt` appends any non-negotiable rule the model dropped. `runner.enforce_contract` coerces and cross-checks the output contract. JSON from the model goes
through `llm.extract_json` / `repair_json` and a retry that feeds the error back.

**6. The calculator tool: can it be abused?**
`tools.safe_calculate` parses with `ast` and evaluates a whitelist (numbers, `+ - * / // % **`, a few math functions); no `eval`, no names, no attributes. Inputs are capped
at 200 characters, results and literals at 1e15, powers at exponent 100 and base 1e6. `2**100` is refused on purpose (documented in the README). `tests/test_resilience.py`
fuzzes 4,000 seeded random expressions (control characters, nested parens, `__import__`, huge powers) and asserts that only a number or `CalcError` ever comes out, in under 0.5 s each.
The fuzz found one gap, a bare literal `1e308` bypassing the cap; it is fixed.

**7. What happens if the run crashes halfway, or a file is half-written?**
Each stage runs inside `Factory.stage`, so one failure is recorded and the run continues (the report has an Errors section). Artifacts are written with
`fsutil.write_atomic` (temp file + `os.replace`), so a crash leaves the old file or the new one, never half. `--resume` skips finished stages from cached JSON;
`critic._read_records` drops a torn last log line, and `_resume_files_ok` redoes the loop from the baseline if the last kept iteration's files are unreadable.
`tests/test_resilience.py::test_resume_survives_a_truncated_artifact` truncates each of 11 artifacts in turn and asserts that the resumed run finishes with no errors.
It found one real bug (a truncated `results_iter0.json` crashed the resume), now fixed.

**8. Does it work on a brief it has never seen?**
`demos/rehearsal_it` stands in for that: it is run once and reported as it comes out, never tuned on. `tests/test_resilience.py` also runs the whole factory on 11
deliberately awkward inputs (one tiny doc, CSV only, a 150-section doc, Latin-1 text, an empty file next to a valid one, a corrupt PDF, a single 600-sentence paragraph, an
unsupported extension only, an empty brief, a long non-English emoji brief, duplicate documents) and requires every run either to produce a result or to say exactly why not.
Those tests use the mock backend, so they prove the pipeline does not crash; they say nothing about answer quality.

**9. Are any of the numbers fake or from the mock model?**
No number in the README can come from the mock backend: `scripts/fill_readme_results.py` ignores any run whose backend is `mock` or that has no final scorecard
(`tests/test_readme_results.py`), and `tests/test_demos.py` fails if a mock run exists anywhere but `runs/_smoke_mock/`. Mock reports carry a banner (`report.py`). Each
`scorecard.json` records git commit, whether the tree was dirty, model, backend and timestamp (`factory.provenance`); a run resumed on different code is bannered.
The committed `_smoke_mock` runs predate the final freeze commit; they only demonstrate the pipeline, and they say so.

**10. Privacy and security of the hosted app.**
Documents and briefs go to whichever provider you configure (stated in `docs/DEPLOY.md`). `llm_calls.jsonl` is redacted at the log site (`llm.redact`: the configured key and
anything shaped like `sk-`, `gsk_` or `Bearer ...`; HTTP error bodies too), but it still contains your document text, so the downloadable zip excludes it by default
(`app.zip_run`). Uploads: 20 files, 10 MB each, five extensions, sanitised names (`app.safe_name`). Run-zip upload (`app.unzip_agent`) rejects `../`, absolute, backslash and
drive-letter paths (six forms tested), more than 200 files, and more than 60 MB expanded. Limits: no authentication, no per-user quotas, and the token budget is per session, not per visitor.
