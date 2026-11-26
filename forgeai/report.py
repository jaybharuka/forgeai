"""report.md renderer.  Pure function of the scorecard dict (also written as scorecard.json),
so the report can never show a number the scorecard does not contain.

Principle: state what the numbers show and no more.  Caveats are generated from
the actual run (set sizes, backend, judge model, shortfall), not boilerplate.
"""
from __future__ import annotations

from typing import Any

TYPES_ORDER = ["answerable", "csv_row", "multi_doc", "ambiguous", "out_of_scope", "gap"]


def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pr(agg: dict | None) -> str:
    if not agg or not agg.get("n"):
        return "n/a (0 cases)"
    ok = round((agg["pass_rate"] or 0) * agg["n"])
    return f"{ok}/{agg['n']} ({100 * (agg['pass_rate'] or 0):.0f}%)"


def _cell(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return out + [""]


def render_report(sc: dict) -> str:
    L: list[str] = []
    run, final = sc.get("run", {}), sc.get("final") or {}
    L += [f"# ForgeAI report: {run.get('name') or 'agent'}", ""]
    commit = str(run.get("git_commit") or "unknown")
    code = (f"code: git `{commit[:10]}`" + (f" ({run.get('git_branch')})" if run.get("git_branch") else "")
            + (" **with uncommitted changes**" if run.get("git_dirty") else "") + f", forgeai {run.get('forgeai_version')}")
    L += [f"_Backend `{run.get('backend')}` / model `{run.get('model')}` (judge: `{run.get('judge_model')}`), seed {run.get('seed')}, "
          f"{run.get('created')} | {code}_", ""]
    if run.get("git_dirty"):
        L += ["> **This run was produced from uncommitted code**: the commit hash above does not identify the code that ran.", ""]
    if commit == "unknown":
        L += ["> The code version is **unknown** (not a git checkout), so this run cannot be tied to a commit.", ""]
    if len(run.get("code_commits_seen") or []) > 1:
        L += [f"> **This run was resumed across different code versions** ({', '.join(c[:10] for c in run['code_commits_seen'])}): "
              "parts of it were produced by different code.", ""]
    if run.get("backend") == "mock":
        L += ["> **MOCK BACKEND - smoke run only.** The model is a deterministic heuristic stub. These numbers show that the "
              "pipeline runs end to end; they say nothing about model quality.", ""]
    cal = sc.get("calibration") or {}
    if cal and not cal.get("reliable"):
        L += [f"> **JUDGE UNRELIABLE FOR THIS RUN.** Calibration agreement {_f(cal.get('agreement'), 2)} is below "
              f"{cal.get('threshold')}. Treat every score below as unverified.", ""]
    if not cal:
        L += ["> **Judge calibration was not run** (stage failed or was skipped); scores are unverified.", ""]
    if sc.get("errors"):
        L += [f"> {len(sc['errors'])} stage error(s) occurred; see *Errors* at the end. Missing sections are listed there.", ""]

    # 1. headline
    L += ["## 1. Headline numbers", ""]
    if final:
        fs = final["scorecard"]
        L += [f"Final agent = iteration **{final['iteration']}** (`agent.json`, best DEV score). Stop reason: "
              f"{sc.get('stop_reason') or 'n/a'}.", ""]
        L += _table(["split", "cases", "pass rate", "mean score"],
                    [[k, fs[k]["n"], _pr(fs[k]), _f(fs[k]["mean_score"])] for k in ("dev", "holdout", "overall")])
        base = (sc.get("iterations") or [{}])[0].get("after") or {}
        if base and final["iteration"] != 0:
            L += [f"Baseline (iteration 0) -> final: DEV {_f(base.get('dev'))} -> {_f(fs['dev']['mean_score'])}, "
                  f"holdout {_f(base.get('holdout'))} -> {_f(fs['holdout']['mean_score'])}, "
                  f"overall {_f(base.get('overall'))} -> {_f(fs['overall']['mean_score'])}.", ""]
            L += [_generalisation(base, fs, sc), ""]
        elif base:
            ran = any(r["action"] in ("accepted", "reverted") for r in sc.get("iterations") or [])
            L += ["The baseline agent was kept (no iteration improved DEV)." if ran else
                  "No optimisation iteration ran, so the baseline agent is the final agent (see the stop reason).", ""]
        L += ["By type (final agent):", ""]
        types = [t for t in TYPES_ORDER if t in fs["by_type"]]
        L += _table(["type", "cases", "pass rate", "mean score"], [[t, fs["by_type"][t]["n"], _pr(fs["by_type"][t]),
                                                                    _f(fs["by_type"][t]["mean_score"])] for t in types])
        if fs["overall"]["n"] and fs["overall"]["pass_rate"] == 1.0:
            L += ["> **A 100% pass rate is suspicious, not proof.** The eval set is small "
                  f"({fs['overall']['n']} cases), its questions were written by the same model family that builds and judges the "
                  "agent, and facts are matched largely lexically. Do not read this as 'the agent is correct'.", ""]
    else:
        L += ["_No evaluation results are available (see Errors)._", ""]

    # 2. iterations
    L += ["## 2. Per-iteration scorecard", ""]
    tn = sc.get("tournament") or {}
    if tn.get("ran"):
        L += [f"### Prompt tournament (chosen before iteration 0)", "",
              f"{len(tn['table'])} prompt variants were scored on the {tn['n_dev']} DEV cases only (holdout untouched). "
              f"Winner: **{tn['winner']}**" + (f" - a tie between {', '.join(tn['tied_variants'])}, which goes to strict." if tn["tie"] else "."), ""]
        L += _table(["variant", "DEV mean score", "DEV pass rate", "prompt words", "rules appended by code", "winner"],
                    [[r["variant"], _f(r["dev_mean_score"]), f"{round((r['dev_pass_rate'] or 0) * r['n_dev'])}/{r['n_dev']}",
                      r["prompt_words"], r["appended_by_code"], "**yes**" if r["winner"] else ""] for r in tn["table"]])
        L += [f"_One DEV case moves a variant's score by up to {1 / max(1, tn['n_dev']):.2f}, so close scores are not a meaningful "
              "difference between prompts. Rule: " + tn["rule"] + "._", "", "### Critic iterations", ""]
    elif tn.get("requested", 1) > 1:
        L += [f"_Prompt tournament: not run. {tn.get('note', '')}_", ""]
    its = sc.get("iterations") or []
    types_present = [t for t in TYPES_ORDER if any(t in ((r.get("after") or {}).get("by_type") or {}) for r in its)]
    rows = []
    fin_it = final.get("iteration")
    for r in its:
        if r["action"] == "stop":
            continue
        a = r.get("after") or {}
        if r["action"] == "no_change":
            rows.append([r["iteration"], "no change possible", "-", "-", "-"] + ["-"] * len(types_present))
            continue
        label = {"baseline": "baseline", "accepted": "kept", "reverted": "REVERTED"}.get(r["action"], r["action"])
        if r["iteration"] == fin_it:
            label += " **(final agent)**"
        rows.append([r["iteration"], label, _f(r.get("dev_after")), _f(r.get("holdout_after")), _f(r.get("overall_after"))]
                    + [_f((a.get("by_type") or {}).get(t), 2) for t in types_present])
    if rows:
        L += _table(["iter", "status", "DEV", "holdout", "overall"] + [f"{t}" for t in types_present], rows)
        L += ["_Scores are mean per-case scores (0-1); by-type columns are mean scores over all splits. A REVERTED row shows "
              "the rejected candidate's numbers; the kept agent is the previous kept row._", ""]
    else:
        L += ["_No iterations were run._", ""]

    # 3. change log
    L += ["## 3. Change log", ""]
    n_log = 0
    for r in its:
        for c in r.get("changes", []):
            n_log += 1
            status = c["status"].upper()
            if c["status"] == "kept" and final and r["iteration"] > final.get("iteration", 0):
                status = "KEPT DURING THE RUN, NOT IN THE FINAL AGENT (a simpler version scored as well or better on DEV)"
            L.append(f"- **iter {r['iteration']} / {c['category']} / {status}**: {c['summary']}")
            L.append(f"  - why: {c['rationale']}")
            L.append(f"  - targeted {c['targeted_n']} DEV case(s): {', '.join(c['targeted_case_ids'])}; "
                     f"{c['targeted_pass_after']} of them pass after the change")
        for rej in r.get("rejected", []):
            n_log += 1
            rule = f' rule "{rej["rule"]}"' if rej.get("rule") else ""
            L.append(f"- **iter {r['iteration']} / {rej['category']} / REJECTED**:{rule} - {rej['reason']}")
    if not n_log:
        L.append("_No changes were proposed or applied._")
    L.append("")

    # 4. remaining failures
    L += ["## 4. What still fails", ""]
    fails = sc.get("remaining_failures") or []
    if final and not fails:
        L += ["No case fails in the final agent (see the 100% caveat in section 1 if it applies).", ""]
    elif fails:
        L += [f"{len(fails)} case(s) fail in the final agent (all splits listed; only DEV failures were visible to the optimiser).", ""]
        L += _table(["case", "split", "type", "category", "why"], [[f["case_id"], f["split"], f["type"], f["category"], f["why"]] for f in fails])
        for f in fails:
            L.append(f"- **{f['case_id']}** ({f['category']}, check `{f['check']}`): _{f['question']}_ - evidence: "
                     f"`{_short(f['evidence'])}`")
        L.append("")
    else:
        L += ["_Not available._", ""]

    # 5. gaps
    L += ["## 5. Groundability gaps", ""]
    g = sc.get("groundability") or {}
    if g.get("topics"):
        L += _table(["topic", "final", "lexical", "LLM", "signals disagree", "note"],
                    [[t["topic"], t["final"].upper() if t["final"] == "gap" else t["final"],
                      f"{t['lexical']['verdict']} ({t['lexical']['coverage']})", t["llm"]["verdict"],
                      "yes" if t["signals_disagree"] else "no", t.get("reason", "")] for t in g["topics"]])
        if g.get("gaps"):
            L += [f"**GAP - NOT IN DOCUMENTS:** {', '.join(g['gaps'])}. The agent refuses these and escalates: "
                  f"_{sc.get('escalation') or 'n/a'}_.", ""]
        else:
            L += ["No topic was found to be a gap.", ""]
    else:
        L += ["_Groundability was not run._", ""]

    # 6. tools
    L += ["## 6. Tool decisions", ""]
    td = sc.get("tool_decisions") or []
    if td:
        L += _table(["tool", "LLM proposed", "precondition", "need signals", "decision"],
                    [[d["tool"], "yes" if d["proposed_by_llm"] else "no", "ok" if d["precondition_ok"] else "FAILED",
                      ", ".join(f"{s['match']} ({s['field']})" for s in d["need_signals"]) or "-", d["decision"]] for d in td])
        ov = [d["tool"] for d in td if d.get("override")]
        L += [("**Gate overrides (the model failed to propose these, the gate attached them):** " + ", ".join(ov)) if ov
              else "Gate overrides: none.", "", f"Attached tools: {', '.join(sc.get('tools') or []) or 'none'}.", ""]
    else:
        L += ["_Not available._", ""]

    # 7. calibration
    L += ["## 7. Judge calibration", ""]
    if cal:
        L += [f"Reference answers that should pass: {cal['reference_passed']}/{cal['n_reference']}. "
              f"Answers borrowed from other cases that should fail: {cal['borrowed_failed']}/{cal['n_borrowed']}. "
              f"**Agreement {_f(cal['agreement'], 2)}** (threshold {cal['threshold']}) -> "
              f"{'reliable' if cal['reliable'] else '**UNRELIABLE**'}.", "", f"_Limitation: {cal.get('limitation')}_", ""]
    else:
        L += ["_Calibration did not run._", ""]

    # 8. eval set
    L += ["## 8. Eval set", ""]
    ev = sc.get("evalset") or {}
    if ev:
        L += [f"{ev['total']} cases kept of {ev['generated']} generated ({ev['dropped_count']} dropped by the self-checks; "
              f"every drop is listed with its reason in `evalset.json` under `audit.dropped`). DEV {ev['dev']} / holdout {ev['holdout']}.", ""]
        L += _table(["type", "cases"], [[t, ev["counts_by_type"].get(t, 0)] for t in TYPES_ORDER])
        if ev.get("shortfall"):
            L += [f"> **Shortfall:** {ev['shortfall_note']}", ""]
        reasons: dict[str, int] = {}
        for d in ev.get("dropped", []):
            k = d["reason"].split(" (")[0].split(":")[0][:60]
            reasons[k] = reasons.get(k, 0) + 1
        if reasons:
            L += ["Drops by reason: " + "; ".join(f"{k} x{v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])) + ".", ""]
        if ev.get("coverage_gaps"):
            L += ["Coverage gaps: " + "; ".join(ev["coverage_gaps"]) + ".", ""]
    else:
        L += ["_Eval set was not generated._", ""]

    # 9. budget
    L += ["## 9. Budget used", ""]
    b = sc.get("budget") or {}
    L += [f"Total: {b.get('tokens', 0)} tokens, {b.get('seconds', 0)} s of LLM time, {b.get('calls', 0)} calls"
          + (f" (limit: {b['max_tokens']} tokens)" if b.get("max_tokens") else "") + ".", ""]
    stages = sc.get("stages") or {}
    if stages:
        L += _table(["stage", "wall seconds", "LLM tokens", "LLM calls", "status"],
                    [[k, v["wall_seconds"], v["tokens"], v["calls"], v["status"]] for k, v in stages.items()])

    # 10. caveats
    L += ["## 10. Caveats", ""] + [f"- {c}" for c in sc.get("caveats", [])] + [""]
    if sc.get("errors"):
        L += ["## Errors", ""] + [f"- **{e['stage']}**: {e['error']}" for e in sc["errors"]] + [""]
    if sc.get("warnings"):
        L += ["## Recovered warnings", ""] + [f"- {w['stage']}: {w['error']}" for w in sc["warnings"]] + [""]
    return "\n".join(L)


def _short(ev: Any, n: int = 220) -> str:
    s = str(ev)
    return s if len(s) <= n else s[: n - 3] + "..."


def _generalisation(base: dict, fs: dict, sc: dict) -> str:
    """One sentence that says what DEV vs holdout movement does and does not show."""
    nh = fs["holdout"]["n"]
    dd = (fs["dev"]["mean_score"] or 0) - (base.get("dev") or 0)
    dh = (fs["holdout"]["mean_score"] or 0) - (base.get("holdout") or 0)
    if not nh:
        return "There is no holdout, so generalisation was not measured."
    unit = f"one holdout case moves the holdout score by up to {1 / nh:.2f}, so smaller differences are noise"
    if dd > 0 and dh > 0:
        return f"DEV rose {dd:+.3f} and holdout {dh:+.3f}: consistent with the fixes generalising ({unit})."
    if dd > 0 and dh <= 0:
        return (f"DEV rose {dd:+.3f} but holdout moved {dh:+.3f}: the gain did **not** carry over to the holdout, so it may be "
                f"overfitting to DEV ({unit}).")
    return f"DEV moved {dd:+.3f} and holdout {dh:+.3f} ({unit})."


def build_caveats(sc: dict) -> list[str]:
    run, ev, fin = sc.get("run", {}), sc.get("evalset") or {}, sc.get("final") or {}
    fs = fin.get("scorecard") or {}
    c = []
    if run.get("backend") == "mock":
        c.append("This run used the MOCK backend: it is a pipeline smoke test and carries no information about model quality.")
    if ev:
        c.append(f"Small eval set: {ev['total']} cases ({ev['dev']} DEV, {ev['holdout']} holdout), single run with a fixed seed and "
                 "no confidence interval. Per-type results rest on a handful of cases each.")
        if ev["holdout"]:
            c.append(f"Holdout size: {ev['holdout']} case(s); one case is worth {100 / ev['holdout']:.0f} percentage points of "
                     "holdout pass rate, so small holdout differences are not evidence of anything.")
    same = run.get("model") == run.get("judge_model")
    c.append(f"Same model family: the eval questions, the agent's answers and the judge all come from `{run.get('model')}`"
             + (" (judge = same model, so self-preference bias is possible; set FORGE_JUDGE_MODEL to use a different judge)."
                if same else f" except the judge (`{run.get('judge_model')}`); generation-time blind spots are still shared."))
    c.append("Judge limits: facts are matched mostly lexically (numbers exactly, words fuzzily) and only unresolved paraphrases go "
             "to an LLM, so correct but unusually worded answers can be marked wrong and a lexically similar wrong answer can pass. "
             "Calibration references are extractive, so calibration says little about paraphrase handling.")
    c.append("Eval cases are generated from the documents; the self-checks drop invalid ones but cannot show the set represents "
             "real user questions. 'Ambiguous' cases share their parent's facts and always sit in the same split as the parent.")
    c.append("Retrieval is lexical (BM25); synonyms are handled only by the query expansions the critic adds.")
    if ev.get("shortfall"):
        c.append(f"The eval set is below the 20-case minimum by {ev['shortfall']}; it was not padded.")
    if fin and sc.get("iterations"):
        base = sc["iterations"][0].get("after") or {}
        if fs.get("holdout", {}).get("n") and fs["dev"]["mean_score"] is not None and (fs["dev"]["mean_score"] or 0) > (base.get("dev") or 0):
            c.append("DEV improvements are measured on the same cases the critic saw, so only the holdout movement can speak to generalisation.")
    return c
