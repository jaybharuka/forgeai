#!/usr/bin/env bash
# Regenerate the three demo runs.  Usage:
#
#   scripts/run_demos.sh quick                 # ONLY the rehearsal demo: time a real run before committing to all three
#   scripts/run_demos.sh                       # Ollama (default), model qwen2.5:3b  -> runs/<demo>
#   BACKEND=openai scripts/run_demos.sh        # OpenAI-compatible endpoint (Groq by default) -> runs/<demo>
#   BACKEND=mock   scripts/run_demos.sh        # offline SMOKE test only (not model quality) -> runs/_smoke_mock/<demo>
#
# Environment:
#   MODEL        model name (ollama: qwen2.5:3b; openai: llama-3.1-8b-instant)
#   DEMOS        space-separated subset, default "hr procurement rehearsal_it" ("quick" = "rehearsal_it")
#   OUT_ROOT     where runs go (default: runs, or runs/_smoke_mock for the mock backend)
#   FORGE_ARGS   arguments for `forgeai build`; default "--max-iters 3 --candidates 3" (set explicitly on purpose:
#                3 critic iterations, 3 prompt variants scored on DEV).  Override to change, e.g.
#                FORGE_ARGS="--max-iters 3 --candidates 3 --budget-tokens 600000"
#   OLLAMA_HOST  default http://localhost:11434;  OPENAI_API_KEY / GROQ_API_KEY and OPENAI_BASE_URL for BACKEND=openai
#
# Each demo runs --unattended --resume: nothing ever waits for input, and a crashed run continues where it stopped.
# hr and procurement use their answers.json (answers are used; unanswered questions take their defaults);
# rehearsal_it deliberately has none (it stands in for an unseen brief - never tune on it).
set -u
cd "$(dirname "$0")/.."

BACKEND="${BACKEND:-ollama}"
PY="${PYTHON:-python}"
DEMOS="${DEMOS:-hr procurement rehearsal_it}"
FORGE_ARGS="${FORGE_ARGS---max-iters 3 --candidates 3}"
case "${1:-}" in
  quick) DEMOS="rehearsal_it" ;;
  ""|all) ;;
  *) echo "unknown option '$1' (use: quick | all)" >&2; exit 2 ;;
esac

case "$BACKEND" in
  ollama) MODEL="${MODEL:-qwen2.5:3b}"; OUT_ROOT="${OUT_ROOT:-runs}" ;;
  openai) MODEL="${MODEL:-llama-3.1-8b-instant}"; OUT_ROOT="${OUT_ROOT:-runs}" ;;
  mock)   MODEL="";                      OUT_ROOT="${OUT_ROOT:-runs/_smoke_mock}" ;;
  *) echo "unknown BACKEND '$BACKEND' (use ollama, openai or mock)" >&2; exit 2 ;;
esac

preflight_ollama() {
  local host="${OLLAMA_HOST:-http://localhost:11434}"
  "$PY" - "$host" "$MODEL" <<'PYEOF'
import sys, requests
host, model = sys.argv[1], sys.argv[2]
try:
    tags = requests.get(host.rstrip("/") + "/api/tags", timeout=5).json()
except Exception as e:
    print(f"ERROR: Ollama is not reachable at {host} ({e.__class__.__name__}).")
    print("Start it with:   ollama serve")
    sys.exit(2)
names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
want = {model, model if ":" in model else model + ":latest"}
if not (names & want):
    print(f"ERROR: model '{model}' is not pulled. Pull it with:")
    print(f"    ollama pull {model}")
    print(f"(available: {', '.join(sorted(n for n in names if n)) or 'none'})")
    sys.exit(2)
print(f"ollama ok: {host}, model {model} available")
PYEOF
}

case "$BACKEND" in
  ollama) preflight_ollama || exit $? ;;
  openai)
    if [ -z "${OPENAI_API_KEY:-}${GROQ_API_KEY:-}" ]; then
      echo "ERROR: BACKEND=openai needs OPENAI_API_KEY (or GROQ_API_KEY). For Groq: https://console.groq.com/keys" >&2; exit 2
    fi
    echo "openai-compatible backend: ${OPENAI_BASE_URL:-https://api.groq.com/openai/v1}, model $MODEL" ;;
  mock)
    echo "=================================================================="
    echo " MOCK BACKEND - smoke test of the pipeline, NOT model quality."
    echo " Output goes to $OUT_ROOT and must never be presented as a result."
    echo "==================================================================" ;;
esac

declare -a NAMES RCS SECS
for demo in $DEMOS; do
  dir="demos/$demo"
  if [ ! -d "$dir/docs" ]; then echo "skip $demo: $dir/docs not found" >&2; continue; fi
  args=(--brief "$dir/brief.txt" --docs "$dir/docs" --out "$OUT_ROOT/$demo" --unattended --resume --backend "$BACKEND")
  [ -n "$MODEL" ] && args+=(--model "$MODEL")
  [ -f "$dir/answers.json" ] && args+=(--answers "$dir/answers.json")
  echo
  echo "################ $demo ################"
  start=$(date +%s)
  # shellcheck disable=SC2086
  "$PY" -m forgeai build "${args[@]}" $FORGE_ARGS
  rc=$?
  end=$(date +%s)
  NAMES+=("$demo"); RCS+=("$rc"); SECS+=("$((end - start))")
done

echo
echo "================ wall time per demo ================"
status=0
for i in "${!NAMES[@]}"; do
  printf "%-14s %6ss   exit=%s   %s\n" "${NAMES[$i]}" "${SECS[$i]}" "${RCS[$i]}" "$OUT_ROOT/${NAMES[$i]}/report.md"
  [ "${RCS[$i]}" -ne 0 ] && status=1
done
exit $status
