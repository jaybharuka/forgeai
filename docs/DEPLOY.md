# Deploying the ForgeAI web app

The app (`app.py`) has two tabs: **Factory** (brief + documents in, tested agent out, live log, report viewer, download) and
**Chat** (talk to the agent you just built, to a committed run, or to any run zip you upload; a debug toggle shows the retrieved
chunks and tool calls). It needs no database; everything it writes goes to a per-session temporary folder.

## Why not Ollama in the cloud

Streamlit Community Cloud and Hugging Face Spaces give you a small CPU container, not a GPU or a long-lived local model server.
So a hosted app uses the **`openai` backend**, which speaks the OpenAI chat-completions API that many providers expose.
The tested path is **Groq** (`llama-3.1-8b-instant`): free tier, fast, same family of small open models the project targets.
The `ollama` backend still works wherever Ollama runs (your laptop); `mock` is for smoke tests only and the app warns when it is selected.

## Streamlit Community Cloud

1. Push the repository to GitHub (the `runs/` folder and `demos/` are used by the "bundled example" and the chat picker).
2. share.streamlit.io -> **New app** -> pick the repo, branch, and `app.py` as the main file.
3. **Advanced settings**: choose a recent Python (the code needs 3.10+; the test suite was run on 3.11.9 - other versions are unverified); paste the secrets from
   `.streamlit/secrets.toml.example` with your own key.
4. Deploy. Dependencies come from `requirements.txt` (`requests`, `pypdf`, `streamlit`); the test-only packages are in `requirements-dev.txt`, which the host does not need.

## Hugging Face Spaces (Streamlit SDK)

1. Create a Space, SDK **Streamlit**, and push this repository to it (or sync from GitHub).
2. The Space's `README.md` needs this front matter at the very top:

   ```yaml
   ---
   title: ForgeAI
   sdk: streamlit
   app_file: app.py
   python_version: "3.11"        # the test suite was run on 3.11.9; the code needs 3.10+
   ---
   ```
3. Settings -> **Variables and secrets**: add `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `FORGE_MODEL`, `FORGE_BACKEND=openai`
   (Spaces expose secrets as environment variables; the app reads both `st.secrets` and the environment).

## Things to know before sharing a link

- **Cost and rate limits.** One build makes roughly 100-200 model calls. The sidebar has a token budget (default 400,000) that stops
  the critic loop and, if exhausted earlier, the build; the LLM client also backs off on HTTP 429. Free tiers can still throttle.
- **Time.** A build with a hosted 8B model takes a few minutes; the page shows the live log. Browsers or hosts that close idle
  sessions will interrupt a run - use fewer iterations (sidebar slider) for demos.
- **Privacy.** Documents and briefs are sent to the model provider you configured. Do not upload confidential files to a public demo.
- **Persistence.** The filesystem is ephemeral and per session: download the zip (agent.json + knowledge + report) after a build.
  Chat can load that zip again later through "upload a run zip".
- **Uploads** are limited to 20 files, 10 MB each, types pdf / md / txt / csv / docx; zip uploads are extracted with a path-traversal check and limited to 200 files / 60 MB expanded.
- **Scanned PDFs** (images of text) have no extractable text and are reported as such; there is no OCR.

## Running it locally

```bash
pip install -r requirements.txt        # add requirements-dev.txt only if you also want to run the tests
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # optional; or just pick "ollama" in the sidebar
streamlit run app.py
```
