"""Factory: orchestrates every stage, unattended, and never dies on one bad stage.

profile -> interview -> requirements (+ optional checkpoint) -> groundability ->
generate -> evalgen -> calibrate judge -> baseline eval + critic loop -> report

* Each stage writes its artifact; ``resume=True`` skips stages whose artifact
  already exists (a long local-model run may crash).
* Each stage is wrapped: an exception is recorded in the scorecard's ``errors``
  and the run continues wherever the missing output is not required.
* ``unattended=True`` never reads stdin (and ignores the checkpoint).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import __version__

from .critic import classify_failures, optimise
from .docs import BM25Index, chunk_documents, load_documents
from .evalgen import generate_evalset
from .generator import derive_retrieval, generate_agent, save_agent
from .intake import check_groundability, run_intake, write_intake_artifacts
from .judge import Judge
from .llm import LLM, BudgetExceeded
from .report import build_caveats, render_report
from .tournament import run_tournament
from .runner import Agent

ARTIFACTS = ["provenance.json", "tournament.json", "requirements.json", "requirements.md", "groundability.json", "knowledge", "agent_v*.json", "agent.json",
             "evalset.json", "calibration.json", "results_iter*.json", "iterations.jsonl", "scorecard.json", "report.md",
             "llm_calls.jsonl", "run.log"]


class FactoryError(RuntimeError):
    pass


def provenance(repo: str | Path | None = None) -> dict:
    """Which code produced this run: git commit (+ whether the tree was clean), version, timestamp.

    ``git_dirty`` ignores ``runs/`` (a run's own artifacts live in the repo and must not make it look modified).
    Outside a git checkout the commit is "unknown" - and the report says so."""
    root = Path(repo) if repo else Path(__file__).resolve().parent.parent

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", ".", ":(exclude)runs") if commit else None
    return {"git_commit": commit or "unknown", "git_branch": git("rev-parse", "--abbrev-ref", "HEAD") if commit else None,
            "git_dirty": (bool(status) if status is not None else None), "forgeai_version": __version__,
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds")}


def _usage(llm: LLM) -> dict:
    b = llm.budget
    return {"tokens": b.tokens, "seconds": b.seconds, "calls": b.calls}


class Factory:
    def __init__(self, brief_path: str | Path, docs_dir: str | Path, out_dir: str | Path, llm: LLM, *,
                 answers_path: str | Path | None = None, unattended: bool = False, checkpoint: bool = False,
                 max_iters: int = 3, resume: bool = False, force: bool = False, candidates: int = 3, seed: int = 7,
                 out: Callable[[str], None] | None = None, input_fn: Callable[[str], str] | None = None):
        self.brief_path, self.docs_dir, self.run = Path(brief_path), Path(docs_dir), Path(out_dir)
        self.llm, self.answers_path = llm, answers_path
        self.unattended, self.checkpoint, self.max_iters = unattended, checkpoint, max_iters
        self.resume, self.force, self.candidates, self.seed = resume, force, candidates, seed
        self.out = out or print
        self.input_fn = input_fn
        self.errors: list[dict] = []
        self.warnings: list[dict] = []
        self.stages: dict[str, dict] = {}
        self.t_start = time.time()
        self.req: dict | None = None
        self.ground: dict | None = None
        self.agent0: dict | None = None
        self.evalset: dict | None = None
        self.calibration: dict | None = None
        self.opt: dict | None = None
        self.docs: list = []
        self.stop_reason = ""
        self.prov = provenance()
        self.tournament: dict | None = None

    # -- logging -----------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        self.out(line)
        try:
            with (self.run / "run.log").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # -- run folder ------------------------------------------------------------------------
    def _record_provenance(self) -> list[dict]:
        """Append this invocation to provenance.json; a run resumed on different code is visible afterwards."""
        path = self.run / "provenance.json"
        try:
            hist = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        except ValueError:
            hist = []
        hist.append({**self.prov, "resumed": self.resume})
        path.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        return hist

    def _prepare(self) -> None:
        self.run.mkdir(parents=True, exist_ok=True)
        existing = [p for pat in ARTIFACTS for p in self.run.glob(pat)]
        if existing and not (self.resume or self.force):
            raise FactoryError(f"{self.run} already contains run artifacts ({', '.join(sorted(p.name for p in existing)[:4])}...). "
                               "Use --resume to continue it or --force to overwrite it.")
        if existing and self.force and not self.resume:
            for p in existing:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        self.prov_history = self._record_provenance()

    # -- stage wrapper ------------------------------------------------------------------------
    def stage(self, name: str, fn: Callable[[], str | None]) -> bool:
        """Run one stage; returns True on success.  ``fn`` may return 'resumed' to label a skipped stage."""
        t0, u0 = time.time(), _usage(self.llm)
        status = "ok"
        self.log(f"stage {name} ...")
        try:
            r = fn()
            status = r or "ok"
        except BudgetExceeded as e:
            status = "budget"
            self.errors.append({"stage": name, "error": f"budget exceeded: {e}"})
        except Exception as e:  # noqa: BLE001 - one bad stage must not kill the run
            status = "failed"
            self.errors.append({"stage": name, "error": f"{e.__class__.__name__}: {e}"})
            try:
                (self.run / "run.log").open("a", encoding="utf-8").write(traceback.format_exc() + "\n")
            except OSError:
                pass
        dt, u1 = time.time() - t0, _usage(self.llm)
        self.stages[name] = {"wall_seconds": round(dt, 2), "tokens": u1["tokens"] - u0["tokens"],
                             "calls": u1["calls"] - u0["calls"], "status": status}
        self.log(f"stage {name}: {status} in {dt:.1f}s ({u1['calls'] - u0['calls']} LLM calls)")
        return status in ("ok", "resumed")

    def skip(self, name: str, why: str) -> None:
        self.stages[name] = {"wall_seconds": 0, "tokens": 0, "calls": 0, "status": f"skipped ({why})"}
        self.log(f"stage {name}: skipped ({why})")

    def _cached(self, path: Path) -> dict | None:
        if self.resume and path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                return None
        return None

    # -- stages ------------------------------------------------------------------------------------
    def s_load(self) -> None:
        errs: list[dict] = []
        self.docs = load_documents(self.docs_dir, errs)
        self.warnings += [{"stage": "load_documents", "error": f"{e['file']}: {e['error']}"} for e in errs]
        if not self.docs:
            raise FactoryError(f"no readable documents in {self.docs_dir}")

    def s_intake(self) -> str | None:
        cached = self._cached(self.run / "requirements.json")
        if cached:
            self.req = cached
            return "resumed"
        brief = self.brief_path.read_text(encoding="utf-8").strip()
        if not brief:
            raise FactoryError("the brief is empty")
        interactive = (not self.unattended) and sys.stdin.isatty()
        self.req = run_intake(self.llm, brief, self.docs, answers_path=self.answers_path, unattended=self.unattended,
                              input_fn=self.input_fn, output_fn=self.out, interactive=interactive)
        write_intake_artifacts(self.run, self.req, None)
        if self.checkpoint:
            if self.unattended:
                self.log("checkpoint ignored: --unattended never asks for input")
            else:
                (self.input_fn or input)(f"\nCHECKPOINT: edit {self.run / 'requirements.json'} if you want, then press Enter to continue ")
                self.req = json.loads((self.run / "requirements.json").read_text(encoding="utf-8"))
        return None

    def s_ground(self) -> str | None:
        cached = self._cached(self.run / "groundability.json")
        if cached:
            self.ground = cached
            return "resumed"
        cfg = derive_retrieval(self.docs)
        index = BM25Index(chunk_documents(self.docs, cfg["chunk_size"], cfg["overlap"]))
        errs: list[dict] = []
        self.ground = check_groundability(self.llm, self.req["must_answer_topics"], index, errors=errs,
                                          profiles=self.req.get("documents"))
        self.warnings += [{"stage": e["stage"], "error": e["error"]} for e in errs]
        write_intake_artifacts(self.run, self.req, self.ground)
        self.req["gaps"] = self.ground["gaps"]
        return None

    def s_generate(self) -> str | None:
        cached = self._cached(self.run / "agent_v0.json")
        if cached and (self.run / "knowledge").is_dir():
            self.agent0 = cached
            return "resumed"
        errs: list[dict] = []
        self.agent0 = generate_agent(self.llm, self.req, self.ground, self.docs, self.run, errs)
        self.warnings += [{"stage": e["stage"], "error": e["error"]} for e in errs]
        save_agent(self.agent0, self.run / "agent_v0.json")
        save_agent(self.agent0, self.run / "agent.json")  # a runnable agent exists even if later stages fail
        return None

    def s_evalgen(self) -> str | None:
        cached = self._cached(self.run / "evalset.json")
        if cached:
            self.evalset = cached
            return "resumed"
        agent = Agent(self.agent0, self.run, self.llm)
        self.evalset = generate_evalset(self.llm, self.req, (self.ground or {}).get("gaps", []), agent.docs, agent.chunks, self.seed)
        (self.run / "evalset.json").write_text(json.dumps(self.evalset, indent=2, ensure_ascii=False), encoding="utf-8")
        return None

    def _judge(self) -> Judge:
        return Judge(self.llm, extra_context=(self.req or {}).get("escalation", ""),
                     doc_ids=[d["doc_id"] for d in self.agent0.get("documents", [])])

    def s_calibrate(self) -> str | None:
        cached = self._cached(self.run / "calibration.json")
        if cached:
            self.calibration = cached
            return "resumed"
        self.calibration = self._judge().calibrate(self.evalset["cases"], (self.req or {}).get("escalation", ""))
        (self.run / "calibration.json").write_text(json.dumps(self.calibration, indent=2), encoding="utf-8")
        if not self.calibration["reliable"]:
            self.log("WARNING: judge calibration below threshold - the report will mark this run's scores unreliable")
        return None

    def s_tournament(self) -> str | None:
        cached = self._cached(self.run / "tournament.json")
        if cached:
            self.tournament = cached
            return "resumed"
        result, winner_def = run_tournament(self.llm, self.run, self.agent0, self.evalset["cases"], self._judge(),
                                            self.candidates, self.log)
        self.tournament = result
        if result["winner"] != self.agent0.get("prompt_variant"):  # the winner becomes the baseline (agent_v0)
            self.agent0 = winner_def
            save_agent(self.agent0, self.run / "agent_v0.json")
            save_agent(self.agent0, self.run / "agent.json")
        self.log(f"  tournament winner: '{result['winner']}'" + (" (tie -> strict)" if result["tie"] and result["winner"] == "strict" else ""))
        return None

    def s_optimise(self) -> str | None:
        self.opt = optimise(self.llm, self.run, self.agent0, self.evalset, self._judge(), max_iters=self.max_iters,
                            log=self.log, resume=self.resume)
        self.stop_reason = self.opt["stop_reason"]
        return None

    # -- scorecard -------------------------------------------------------------------------------------
    def assemble(self) -> dict:
        llm, req, ev, opt = self.llm, self.req or {}, self.evalset, self.opt
        sc: dict[str, Any] = {
            "run": {"name": (self.agent0 or {}).get("name") or self.brief_path.stem, "backend": llm.backend, "model": llm.model,
                    "judge_model": llm.judge_variant().model, "seed": self.seed, "created": self.prov["timestamp"],
                    "git_commit": self.prov["git_commit"], "git_branch": self.prov["git_branch"], "git_dirty": self.prov["git_dirty"],
                    "forgeai_version": self.prov["forgeai_version"],
                    "code_commits_seen": sorted({h["git_commit"] for h in getattr(self, "prov_history", [self.prov])}),
                    "max_iters": self.max_iters, "unattended": self.unattended, "resumed": self.resume,
                    "wall_seconds": round(time.time() - self.t_start, 1)},
            "tournament": ({**self.tournament, "requested": self.candidates, "ran": True} if self.tournament else
                           {"requested": self.candidates, "ran": False,
                            "note": "prompt tournament not run (disabled, failed, or no DEV cases); the default 'strict' prompt was used"}),
            "errors": self.errors, "warnings": self.warnings, "stages": self.stages,
            "budget": llm.budget.snapshot(), "escalation": req.get("escalation"),
            "groundability": self.ground, "calibration": self.calibration,
            "tool_decisions": (self.agent0 or {}).get("tool_decisions"), "tools": (self.agent0 or {}).get("tools"),
            "iterations": opt["records"] if opt else [], "stop_reason": self.stop_reason or None,
        }
        if ev:
            a = ev["audit"]
            sc["evalset"] = {"total": ev["total"], "generated": a["generated"], "dropped_count": a["dropped_count"],
                             "dropped": a["dropped"], "counts_by_type": ev["counts_by_type"], "dev": ev["split"]["counts"]["dev"],
                             "holdout": ev["split"]["counts"]["holdout"], "shortfall": a["shortfall"],
                             "shortfall_note": a["shortfall_note"], "rounds": a["rounds"],
                             "coverage_gaps": []}
            cov = ev["coverage"]
            if cov["docs_without_answerable_case"]:
                sc["evalset"]["coverage_gaps"].append(f"documents without an answerable case: {cov['docs_without_answerable_case']}")
            if cov["gaps_without_case"]:
                sc["evalset"]["coverage_gaps"].append(f"gaps without a refusal case: {cov['gaps_without_case']}")
        if opt:
            sc["final"] = {"iteration": opt["best_iteration"], "scorecard": opt["best_eval"]["scorecard"]}
            sc["remaining_failures"] = classify_failures(ev["cases"], opt["best_eval"]["judgements"], opt["best_eval"]["results"], None)
            sc["final_failures_by_category"] = {}
            for f in sc["remaining_failures"]:
                sc["final_failures_by_category"][f["category"]] = sc["final_failures_by_category"].get(f["category"], 0) + 1
        sc["caveats"] = build_caveats(sc)
        return sc

    def finish(self) -> dict:
        sc = self.assemble()
        (self.run / "scorecard.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (self.run / "report.md").write_text(render_report(sc), encoding="utf-8")
        return sc

    def summary_line(self, sc: dict) -> str:
        fin = sc.get("final")
        its = sc.get("iterations") or []
        n_it = sum(1 for r in its if r["action"] in ("accepted", "reverted"))
        n_rev = sum(1 for r in its if r["action"] == "reverted")
        b = sc["budget"]
        if fin:
            f, base = fin["scorecard"], (its[0].get("after") or {}) if its else {}
            nums = (f"dev {base.get('dev')}->{f['dev']['mean_score']} | holdout {base.get('holdout')}->{f['holdout']['mean_score']} | "
                    f"overall pass {f['overall']['pass_rate']}")
        else:
            nums = "NO RESULTS"
        return (f"DONE {sc['run']['name'][:40]} | {sc['run']['backend']}:{sc['run']['model']} | {nums} | iterations {n_it}"
                f"{f' ({n_rev} reverted)' if n_rev else ''} | stop: {sc.get('stop_reason')} | {b['tokens']} tokens, "
                f"{sc['run']['wall_seconds']}s | {len(sc['errors'])} stage error(s) | {self.run / 'report.md'}")

    # -- orchestration -----------------------------------------------------------------------------------
    def execute(self) -> dict:
        self._prepare()
        self.log(f"code: git {self.prov['git_commit'][:10]}{' (UNCOMMITTED CHANGES)' if self.prov['git_dirty'] else ''} "
                 f"| forgeai {__version__}")
        self.log(f"ForgeAI build -> {self.run} (backend {self.llm.backend}:{self.llm.model}, "
                 f"{'unattended' if self.unattended else 'interactive'}{', resume' if self.resume else ''})")
        ok = self.stage("load_documents", self.s_load)
        ok = ok and self.stage("intake", self.s_intake)
        if ok:
            self.stage("groundability", self.s_ground)
            if self.ground is None:  # guard failed: continue with no known gaps (recorded as an error)
                self.ground = {"gaps": [], "topics": []}
            ok = self.stage("generate", self.s_generate)
        else:
            self.skip("groundability", "no requirements")
            self.skip("generate", "no requirements")
        if ok and self.agent0:
            ok = self.stage("evalgen", self.s_evalgen) and bool(self.evalset and self.evalset["cases"])
        else:
            self.skip("evalgen", "no agent")
            ok = False
        if ok:
            self.stage("calibrate_judge", self.s_calibrate)
            if self.candidates > 1:
                self.stage("prompt_tournament", self.s_tournament)  # a failure here just keeps the default prompt
            else:
                self.skip("prompt_tournament", "--candidates 1")
            self.stage("baseline_and_optimise", self.s_optimise)
        else:
            self.skip("calibrate_judge", "no eval set")
            self.skip("prompt_tournament", "no eval set")
            self.skip("baseline_and_optimise", "no eval set")
        sc = self.finish()
        self.log(self.summary_line(sc))
        return sc


def run_factory(*args: Any, **kwargs: Any) -> dict:
    return Factory(*args, **kwargs).execute()
