import io
import json
import os
import zipfile
from pathlib import Path

import pytest

import app as forge_app
from forgeai.runner import Agent
from forgeai.llm import LLM

ROOT = Path(__file__).resolve().parent.parent
DOC = ("laptop.md", b"# Laptops\n\nLaptop requests are approved by the line manager within 3 working days of submission.\n")


# ---- configuration -----------------------------------------------------------------------------------------------------
def test_secrets_are_read_defensively_and_never_override_the_environment(monkeypatch):
    class NoSecrets:
        def __getitem__(self, k):
            raise FileNotFoundError("No secrets found")
    assert forge_app.read_secrets(NoSecrets()) == {}
    found = forge_app.read_secrets({"OPENAI_API_KEY": "sk-1", "FORGE_BACKEND": "openai", "FORGE_MODEL": "llama-3.1-8b-instant", "EMPTY": ""})
    assert found == {"OPENAI_API_KEY": "sk-1", "FORGE_MODEL": "llama-3.1-8b-instant", "FORGE_BACKEND": "openai"}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("FORGE_MODEL", "from-env")
    forge_app.apply_secrets(found)
    assert os.environ["OPENAI_API_KEY"] == "sk-1" and os.environ["FORGE_MODEL"] == "from-env"        # env wins


def test_default_backend_is_local_unless_a_key_or_setting_says_hosted(monkeypatch):
    for k in ("OPENAI_API_KEY", "GROQ_API_KEY", "FORGE_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    assert forge_app.default_backend({}) == "ollama"
    assert forge_app.default_backend({"FORGE_BACKEND": "mock"}) == "mock"
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert forge_app.default_backend({}) == "openai"


# ---- uploads ------------------------------------------------------------------------------------------------------------
def test_stage_uploads_validates_everything(tmp_path):
    ok = forge_app.stage_uploads(tmp_path / "w", "A brief.", [DOC], '{"tone": "short"}')
    assert ok[0].read_text().strip() == "A brief." and (ok[1] / "laptop.md").exists() and json.loads(ok[2].read_text()) == {"tone": "short"}
    for brief, files, answers, msg in [("", [DOC], "", "brief is empty"), ("b", [], "", "at least one document"),
                                       ("b", [("x.exe", b"1")], "", "unsupported type"), ("b", [DOC, DOC], "", "Two documents"),
                                       ("b", [("big.txt", b"x" * (forge_app.MAX_FILE_MB * 1024 * 1024 + 1))], "", "larger than"),
                                       ("b", [DOC], "{not json", "not valid JSON"), ("b", [DOC], "[1, 2]", "JSON object"),
                                       ("b", [(f"d{i}.md", b"x") for i in range(forge_app.MAX_FILES + 1)], "", "At most")]:
        with pytest.raises(forge_app.UploadError, match=msg):
            forge_app.stage_uploads(tmp_path / "w2", brief, files, answers)


def test_uploaded_file_names_cannot_escape_the_docs_folder(tmp_path):
    _, docs, _ = forge_app.stage_uploads(tmp_path / "w", "b", [("../../evil.md", b"# E\n\nx"), ("a/b/c.txt", b"hello")], "")
    assert sorted(p.name for p in docs.iterdir()) == ["c.txt", "evil.md"] and not (tmp_path / "evil.md").exists()
    assert forge_app.safe_name("..") == "document" and forge_app.safe_name("my file (1).pdf") == "my file _1_.pdf"


def test_bundled_examples_load():
    ex = forge_app.bundled_examples()
    assert {"hr", "procurement", "rehearsal_it"} <= set(ex)
    brief, files, answers = forge_app.load_example(ex["hr"])
    assert "HR policy assistant" in brief and len(files) == 3 and json.loads(answers)["audience"]
    assert forge_app.load_example(ex["rehearsal_it"])[2] == ""


# ---- build -> zip -> unzip -> chat (mock backend) ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    brief, files, answers = forge_app.load_example(forge_app.bundled_examples()["rehearsal_it"])
    w = tmp_path_factory.mktemp("w")
    run, sc = forge_app.run_build(w, brief, files, answers, "mock", None, max_iters=1, candidates=2, log=lambda m: None)
    return run, sc


def test_run_build_produces_a_scorecard_and_a_downloadable_zip(built):
    run, sc = built
    assert sc["final"] and sc["errors"] == [] and sc["run"]["backend"] == "mock" and sc["run"]["unattended"] is True
    data = forge_app.zip_run(run)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "agent.json" in names and "report.md" in names and "scorecard.json" in names
    assert any(n.startswith("knowledge/") for n in names) and "llm_calls.jsonl" not in names
    assert "llm_calls.jsonl" in zipfile.ZipFile(io.BytesIO(forge_app.zip_run(run, include_calls=True))).namelist()


def test_a_zipped_agent_loads_and_answers_from_somewhere_else(built, tmp_path):
    run, _ = built
    folder = forge_app.unzip_agent(forge_app.zip_run(run), tmp_path / "up")
    res = Agent.load(folder / "agent.json", LLM("mock")).ask("How long does it take to get a standard laptop delivered?")
    assert res["retrieved"] and "answer" in res and res["contract_valid"] is not None
    assert "retrieved:" in forge_app.format_debug(res)


def zip_of(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_unzip_rejects_zip_slip_missing_agent_and_missing_knowledge(tmp_path):
    with pytest.raises(forge_app.UploadError, match="Unsafe path"):
        forge_app.unzip_agent(zip_of({"../evil.txt": b"x"}), tmp_path / "a")
    assert not (tmp_path / "evil.txt").exists()
    with pytest.raises(forge_app.UploadError, match="no agent.json"):
        forge_app.unzip_agent(zip_of({"readme.txt": b"x"}), tmp_path / "b")
    with pytest.raises(forge_app.UploadError, match="no knowledge/"):
        forge_app.unzip_agent(zip_of({"agent.json": b"{}"}), tmp_path / "c")
    with pytest.raises(zipfile.BadZipFile):
        forge_app.unzip_agent(b"not a zip", tmp_path / "d")


def test_find_runs_lists_committed_runs_and_marks_mock_ones():
    runs = forge_app.find_runs([ROOT / "runs"])
    labels = list(runs)
    assert any(l.startswith("[MOCK] ") and "hr" in l for l in labels) and all((p / "knowledge").is_dir() for p in runs.values())
    assert forge_app.find_runs([ROOT / "does_not_exist"]) == {}


# ---- the real UI, driven by streamlit's own test harness -------------------------------------------------------------------------
def make_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.secrets["FORGE_BACKEND"] = "mock"
    return at.run()


def test_app_starts_with_both_tabs_and_warns_about_the_mock_backend(monkeypatch):
    at = make_app(monkeypatch)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Factory", "Chat"]
    assert any("MOCK backend" in w.value for w in at.sidebar.warning)
    assert at.sidebar.selectbox[0].value == "mock"


def test_app_empty_input_gives_a_clear_error_not_a_crash(monkeypatch):
    at = make_app(monkeypatch)
    at.button(key="build").click().run()
    assert not at.exception and any("brief is empty" in e.value for e in at.error)


def test_app_builds_an_example_with_the_mock_backend_then_chats_with_it(monkeypatch):
    at = make_app(monkeypatch)
    at.radio(key="source").set_value("A bundled example").run()
    at.selectbox(key="example").select("rehearsal_it").run()
    at.slider[0].set_value(1)
    at.slider[1].set_value(2)
    at.button(key="build").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert any("Build finished" in s.value for s in at.success)
    assert len(at.metric) == 3 and {m.label for m in at.metric} == {"dev", "holdout", "overall"}
    assert any("MOCK BACKEND" in m.value for m in at.markdown)                      # the report is shown, with its banner
    assert at.get("download_button")
    # chat tab: the freshly built agent is the default choice
    assert at.selectbox(key="agent_choice").value == "Last built agent"
    at.chat_input[0].set_value("How long do I wait for a standard laptop after approval?").run()
    assert not at.exception
    msgs = [m for m in at.chat_message]
    assert [m.name for m in msgs][-2:] == ["user", "assistant"]
    assert "laptop" in msgs[-1].markdown[0].value.lower() or "Sources" in msgs[-1].markdown[0].value
    at.toggle[0].set_value(True).run()                                                 # debug view shows retrieval
    assert any("retrieved:" in c.value for c in at.code)


@pytest.mark.parametrize("evil", ["../evil.txt", "/abs/evil.txt", "..\evil.txt", "C:\evil.txt", "a/../../evil.txt", "knowledge/../../evil.txt"])
def test_unzip_blocks_every_traversal_form_and_writes_nothing_outside(tmp_path, evil):
    dest = tmp_path / "x" / "dest"
    with pytest.raises(forge_app.UploadError, match="Unsafe path"):
        forge_app.unzip_agent(zip_of({"agent.json": b"{}", "knowledge/a.md": b"x", evil: b"pwn"}), dest)
    assert not [p for p in tmp_path.rglob("*") if p.name == "evil.txt"]


def test_unzip_caps_the_number_of_files(tmp_path):
    entries = {"agent.json": b"{}", "knowledge/a.md": b"x"} | {f"f{i}.txt": b"x" for i in range(forge_app.MAX_ZIP_FILES)}
    with pytest.raises(forge_app.UploadError, match="more than"):
        forge_app.unzip_agent(zip_of(entries), tmp_path / "d")
