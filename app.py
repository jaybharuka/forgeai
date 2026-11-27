"""ForgeAI web app: a Factory tab (brief + documents -> tested agent) and a Chat tab (talk to ANY agent.json).

Run locally:   streamlit run app.py
Hosted:        Streamlit Community Cloud / Hugging Face Spaces with the `openai` backend (e.g. Groq llama-3.1-8b-instant);
               configure secrets as in docs/DEPLOY.md.  There is no Ollama on those hosts.

All logic lives in small plain functions (no Streamlit calls) so it is testable; ``main()`` is the thin UI on top.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
ALLOWED_EXT = {".pdf", ".md", ".txt", ".csv", ".docx"}
MAX_FILES, MAX_FILE_MB, MAX_ZIP_MB, MAX_ZIP_FILES = 20, 10, 60, 200
SECRET_KEYS = ["OPENAI_API_KEY", "GROQ_API_KEY", "OPENAI_BASE_URL", "OLLAMA_HOST", "FORGE_MODEL", "FORGE_JUDGE_MODEL"]
LOCAL_DEFAULT_BACKEND, HOSTED_DEFAULT_BACKEND = "ollama", "openai"


# --------------------------------------------------------------------------- #
# configuration (secrets -> environment -> LLM)
# --------------------------------------------------------------------------- #
def read_secrets(secrets: Any) -> dict[str, str]:
    """Copy known keys from st.secrets (or any mapping) - tolerating 'no secrets file' - without overriding the environment."""
    found: dict[str, str] = {}
    for k in SECRET_KEYS + ["FORGE_BACKEND", "FORGE_BUDGET_TOKENS"]:
        try:
            v = secrets[k]
        except Exception:  # noqa: BLE001 - KeyError, FileNotFoundError("No secrets found"), ...
            continue
        if v not in (None, ""):
            found[k] = str(v)
    return found


def apply_secrets(found: dict[str, str]) -> None:
    for k in SECRET_KEYS:
        if k in found and not os.environ.get(k):
            os.environ[k] = found[k]


def default_backend(found: dict[str, str]) -> str:
    return found.get("FORGE_BACKEND") or os.environ.get("FORGE_BACKEND") or (
        HOSTED_DEFAULT_BACKEND if os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY") else LOCAL_DEFAULT_BACKEND)


def make_llm(backend: str, model: str | None, seed: int = 7, budget_tokens: int | None = None, log_path: Path | None = None):
    from forgeai.llm import LLM, Budget

    return LLM(backend, model or None, seed=seed, budget=Budget(max_tokens=budget_tokens or None), log_path=log_path)


# --------------------------------------------------------------------------- #
# uploads, runs, zips
# --------------------------------------------------------------------------- #
class UploadError(ValueError):
    pass


def safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name).name).strip(" .") or "document"
    return n


def stage_uploads(workdir: Path, brief: str, files: list[tuple[str, bytes]], answers_text: str = "") -> tuple[Path, Path, Path | None]:
    """Write the brief, documents (validated) and optional answers.json into ``workdir``; returns their paths."""
    if not brief.strip():
        raise UploadError("The brief is empty.")
    if not files:
        raise UploadError("Add at least one document.")
    if len(files) > MAX_FILES:
        raise UploadError(f"At most {MAX_FILES} documents.")
    docs = workdir / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for name, data in files:
        n = safe_name(name)
        if Path(n).suffix.lower() not in ALLOWED_EXT:
            raise UploadError(f"'{name}': unsupported type (use {', '.join(sorted(ALLOWED_EXT))}).")
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise UploadError(f"'{name}' is larger than {MAX_FILE_MB} MB.")
        if n.lower() in seen:
            raise UploadError(f"Two documents are called '{n}'.")
        seen.add(n.lower())
        (docs / n).write_bytes(data)
    brief_path = workdir / "brief.txt"
    brief_path.write_text(brief.strip() + "\n", encoding="utf-8")
    answers_path = None
    if answers_text.strip():
        try:
            a = json.loads(answers_text)
        except ValueError as e:
            raise UploadError(f"answers.json is not valid JSON: {e}") from e
        if not isinstance(a, dict):
            raise UploadError("answers.json must be a JSON object keyed by intake field (audience, tone, escalation ...).")
        answers_path = workdir / "answers.json"
        answers_path.write_text(json.dumps(a), encoding="utf-8")
    return brief_path, docs, answers_path


def bundled_examples(root: Path = ROOT) -> dict[str, Path]:
    d = root / "demos"
    return {p.name: p for p in sorted(d.iterdir()) if (p / "brief.txt").exists() and (p / "docs").is_dir()} if d.is_dir() else {}


def load_example(path: Path) -> tuple[str, list[tuple[str, bytes]], str]:
    files = [(p.name, p.read_bytes()) for p in sorted((path / "docs").iterdir()) if p.is_file() and p.suffix.lower() in ALLOWED_EXT]
    answers = (path / "answers.json").read_text(encoding="utf-8") if (path / "answers.json").exists() else ""
    return (path / "brief.txt").read_text(encoding="utf-8").strip(), files, answers


def run_build(workdir: Path, brief: str, files: list[tuple[str, bytes]], answers_text: str, backend: str, model: str | None, *,
              max_iters: int = 3, candidates: int = 3, budget_tokens: int | None = None, seed: int = 7,
              log: Callable[[str], None] = print) -> tuple[Path, dict]:
    """Stage the inputs and run the unattended factory; returns (run folder, scorecard)."""
    from forgeai.factory import Factory

    brief_path, docs, answers_path = stage_uploads(workdir, brief, files, answers_text)
    run = workdir / "run"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir()
    llm = make_llm(backend, model, seed, budget_tokens, run / "llm_calls.jsonl")
    sc = Factory(brief_path, docs, run, llm, answers_path=answers_path, unattended=True, max_iters=max_iters,
                 candidates=candidates, seed=seed, out=log).execute()
    return run, sc


def zip_run(run: Path, include_calls: bool = False) -> bytes:
    """The deliverable as a zip: agent.json + knowledge/ + report + audit trail."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob("*")):
            if p.is_file() and (include_calls or p.name != "llm_calls.jsonl"):
                z.write(p, p.relative_to(run).as_posix())
    return buf.getvalue()


def unzip_agent(data: bytes, dest: Path) -> Path:
    """Extract a run zip safely (no path traversal, size-limited); returns the folder holding agent.json."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.infolist()) > MAX_ZIP_FILES:
            raise UploadError(f"The zip has more than {MAX_ZIP_FILES} files.")
        if sum(i.file_size for i in z.infolist()) > MAX_ZIP_MB * 1024 * 1024:
            raise UploadError(f"The zip expands to more than {MAX_ZIP_MB} MB.")
        base = dest.resolve()
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if base != target and base not in target.parents:
                raise UploadError(f"Unsafe path in zip: {info.filename}")
        z.extractall(dest)
    found = sorted(dest.rglob("agent.json"), key=lambda p: len(p.parts))
    if not found:
        raise UploadError("The zip has no agent.json.")
    folder = found[0].parent
    if not (folder / "knowledge").is_dir():
        raise UploadError("The zip has no knowledge/ folder next to agent.json (the agent would have nothing to retrieve from).")
    return folder


def find_runs(roots: list[Path]) -> dict[str, Path]:
    """Run folders (agent.json + knowledge/) under the given roots, labelled; mock smoke runs are marked."""
    out: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for a in sorted(root.glob("**/agent.json")):
            d = a.parent
            if not (d / "knowledge").is_dir():
                continue
            backend = ""
            try:
                backend = json.loads((d / "scorecard.json").read_text(encoding="utf-8"))["run"]["backend"]
            except Exception:  # noqa: BLE001
                pass
            try:
                rel = d.relative_to(root.parent if root.name == "runs" else root)
            except ValueError:
                rel = d
            out[f"{'[MOCK] ' if backend == 'mock' else ''}{rel}"] = d
    return out


def format_debug(res: dict) -> str:
    lines = [f"contract_valid={res['contract_valid']}  issues={res['contract_issues']}  refusal_coerced={res['refusal_coerced']}  ({res['seconds']}s)"]
    lines.append("retrieved:" if res["retrieved"] else "retrieved: (nothing above min_score)")
    for h in res["retrieved"]:
        lines.append(f"  #{h['rank']} {h['chunk_id']:<30} score={h['score']:<7} {' '.join(h['text'].split())[:100]}")
    for i, c in enumerate(res["tool_calls"], 1):
        body = c.get("result") if c["ok"] else c.get("error")
        lines.append(f"tool call {i}: {c['name']}({c['args']}) ok={c['ok']} -> {str(body)[:200]}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# the UI
# --------------------------------------------------------------------------- #
def main() -> None:  # pragma: no cover - exercised through streamlit's AppTest in tests/test_app.py
    import streamlit as st

    st.set_page_config(page_title="ForgeAI", page_icon=None, layout="wide")
    found = read_secrets(st.secrets)
    apply_secrets(found)
    ss = st.session_state
    ss.setdefault("workdir", tempfile.mkdtemp(prefix="forgeai_"))
    ss.setdefault("last_run", None)
    ss.setdefault("chats", {})

    st.title("ForgeAI - the agent that builds agents")
    st.caption("A brief + your documents in, a tested, self-improved question-answering agent out. "
               "Every number in the report comes from an automatically generated eval set; read its caveats.")

    with st.sidebar:
        st.header("Model")
        backends = ["openai", "ollama", "mock"]
        backend = st.selectbox("Backend", backends, index=backends.index(default_backend(found)) if default_backend(found) in backends else 0,
                               help="openai = any OpenAI-compatible endpoint (e.g. Groq); ollama = local; mock = offline smoke test only")
        model = st.text_input("Model", value=found.get("FORGE_MODEL", ""), placeholder="llama-3.1-8b-instant / qwen2.5:3b")
        budget = st.number_input("Token budget (0 = unlimited)", min_value=0, value=int(found.get("FORGE_BUDGET_TOKENS", 400000)), step=50000)
        seed = st.number_input("Seed", min_value=0, value=7)
        if backend == "mock":
            st.warning("MOCK backend: a deterministic stub, not a language model. Results are NOT model quality.")
        if backend == "openai" and not (os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")):
            st.error("No API key. Add OPENAI_API_KEY (or GROQ_API_KEY) to the app secrets - see docs/DEPLOY.md.")

    tab_factory, tab_chat = st.tabs(["Factory", "Chat"])

    # ------------------------------------------------------------------ factory
    with tab_factory:
        examples = bundled_examples()
        source = st.radio("Input", ["My own brief and documents", "A bundled example"], horizontal=True, key="source")
        brief, files, answers_text = "", [], ""
        if source == "A bundled example" and examples:
            name = st.selectbox("Example", list(examples), key="example")
            brief, files, answers_text = load_example(examples[name])
            st.text_area("Brief", brief, height=130, disabled=True, key="brief_example")
            st.caption("Documents: " + ", ".join(n for n, _ in files) + (" | answers.json included" if answers_text else " | no answers.json (defaults are assumed)"))
        else:
            brief = st.text_area("Brief (one paragraph: who the agent is for and what it must answer)", height=130, key="brief_own")
            ups = st.file_uploader("Documents (pdf, md, txt, csv, docx)", accept_multiple_files=True,
                                   type=[e.lstrip(".") for e in sorted(ALLOWED_EXT)], key="docs_own")
            files = [(u.name, u.getvalue()) for u in ups or []]
            answers_text = st.text_area("Optional answers.json (intake answers keyed by field: audience, tone, escalation ...)", height=80, key="answers_own")
        c1, c2 = st.columns(2)
        max_iters = c1.slider("Critic iterations (max)", 1, 3, 3)
        candidates = c2.slider("Prompt variants to compare", 1, 3, 3)
        if st.button("Build agent", type="primary", key="build"):
            logbox = st.empty()
            lines: list[str] = []

            def log(msg: str) -> None:
                lines.append(msg)
                logbox.code("\n".join(lines[-40:]), language="text")
            try:
                with st.spinner("Building and testing the agent (this can take several minutes with a real model)..."):
                    run, sc = run_build(Path(ss["workdir"]), brief, files, answers_text, backend, model or None, max_iters=max_iters,
                                        candidates=candidates, budget_tokens=int(budget) or None, seed=int(seed), log=log)
                ss["last_run"] = str(run)
                ss["agent_choice"] = "Last built agent"  # the Chat tab should talk to what was just built, not a previously selected run
            except UploadError as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001 - never show a stack trace to the user for one bad run
                st.error(f"The build failed: {e.__class__.__name__}: {e}")
        if ss.get("last_run") and Path(ss["last_run"], "scorecard.json").exists():
            run = Path(ss["last_run"])
            sc = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))
            st.success("Build finished." if not sc["errors"] else f"Build finished with {len(sc['errors'])} stage error(s) - see the report.")
            if sc.get("final"):
                fs = sc["final"]["scorecard"]
                m = st.columns(3)
                for col, k in zip(m, ("dev", "holdout", "overall")):
                    col.metric(k, f"{fs[k]['mean_score']:.2f}", f"{round((fs[k]['pass_rate'] or 0) * fs[k]['n'])}/{fs[k]['n']} pass")
            st.download_button("Download the agent (zip: agent.json + knowledge + report)", zip_run(run), file_name="forgeai_agent.zip", mime="application/zip")
            with st.expander("Report", expanded=True):
                st.markdown((run / "report.md").read_text(encoding="utf-8"))
            st.info("Open the Chat tab to talk to this agent.")

    # ------------------------------------------------------------------ chat
    with tab_chat:
        options: dict[str, Path] = {}
        if ss.get("last_run") and Path(ss["last_run"], "agent.json").exists():
            options["Last built agent"] = Path(ss["last_run"])
        options.update(find_runs([ROOT / "runs", Path(os.environ.get("FORGE_RUNS_DIR", ROOT / "runs"))]))
        upload = st.file_uploader("...or upload a run zip (agent.json + knowledge/)", type=["zip"], key="agent_zip")
        if upload is not None:
            try:
                options["Uploaded zip"] = unzip_agent(upload.getvalue(), Path(ss["workdir"]) / "uploaded_agent")
            except (UploadError, zipfile.BadZipFile) as e:
                st.error(str(e))
        if not options:
            st.info("No agent yet. Build one in the Factory tab, pick a run from runs/, or upload a zip.")
        else:
            label = st.selectbox("Agent", list(options), key="agent_choice")
            folder = options[label]
            debug = st.toggle("Debug: show retrieval and tool calls", value=False)
            try:
                from forgeai.runner import Agent

                agent = Agent.load(folder / "agent.json", make_llm(backend, model or None, int(seed)))
            except Exception as e:  # noqa: BLE001
                st.error(f"Cannot load this agent: {e}")
                agent = None
            if agent:
                st.caption(f"{agent.d.get('name', 'agent')} | tools: {', '.join(agent.tools) or 'none'} | {len(agent.docs)} docs, {len(agent.chunks)} chunks")
                hist = ss["chats"].setdefault(str(folder), [])
                for turn in hist:
                    with st.chat_message(turn["role"]):
                        st.markdown(turn["content"])
                        if turn.get("debug") and debug:
                            st.code(turn["debug"], language="text")
                q = st.chat_input("Ask the agent a question")
                if q:
                    hist.append({"role": "user", "content": q})
                    with st.chat_message("user"):
                        st.markdown(q)
                    try:
                        res = agent.ask(q)
                        text = ("**Refused.** " if res["refused"] else "") + (res["answer"] or "(empty)")
                        if res["citations"]:
                            text += "\n\n_Sources: " + ", ".join(res["citations"]) + "_"
                        turn = {"role": "assistant", "content": text, "debug": format_debug(res)}
                    except Exception as e:  # noqa: BLE001
                        turn = {"role": "assistant", "content": f"Error: {e.__class__.__name__}: {e}"}
                    hist.append(turn)
                    with st.chat_message("assistant"):
                        st.markdown(turn["content"])
                        if turn.get("debug") and debug:
                            st.code(turn["debug"], language="text")


if __name__ == "__main__":
    main()
