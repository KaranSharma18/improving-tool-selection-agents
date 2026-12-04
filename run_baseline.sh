#!/usr/bin/env bash
# =============================================================================
# VAKRA baseline run — resumable, rate-limit friendly, with live progress.
#
#   bash run_baseline.sh [capability] [model]
#
#   SPLIT=quick PROVIDER=tamu bash run_baseline.sh 2     # 6-question end-to-end smoke test
#   SPLIT=fast  PROVIDER=tamu bash run_baseline.sh 2     # 100 fast questions
#   SPLIT=dev   PROVIDER=gemini bash run_baseline.sh 2   # 100 representative questions
#
# Check a running (or finished) run from another terminal:
#   python baseline_helpers.py status output/<run folder>
#
# What it does:
#   1. builds the split once and reuses it (fixed seed)
#        dev   : make_dev_split.py  — representative, spread over all domains
#        fast  : make_fast_split.py — only questions whose correct tool call runs
#                in < 3 s, small answers, no huge-DB domains (NOT representative)
#        quick : 6 questions from the fast pool, one per domain
#        fast500 : 500 fast questions, DISJOINT from fast + quick (held-out set)
#   2. points the official runner at it via CAPABILITY_<N>_DIR (runner option)
#   3. runs the official ReAct agent domain by domain into a FIXED output folder;
#      finished domains are skipped, so Ctrl+C and re-run is safe
#   4. retries only QUESTIONS that failed for infrastructure reasons (429/5xx/
#      connection); wrong answers, timeouts and too-large requests count
#   5. stops early when a daily quota/allowance is used up; re-run to continue
#   6. validates output, scores with the official evaluator, re-scores domains
#      where the judge itself errored
#   7. analyzes every failed question (analyze_failures.py -> failures.json:
#      the agent's calls, what each returned, main cause) and writes report.md
#
# Env (all optional):
#   SPLIT=dev|fast|quick|fast500   which question set (default dev)
#   PROVIDER=gemini|tamu   gemini: Google AI Studio key in OPENAI_API_KEY
#                          tamu:   TAMU_API_KEY + TAMU_BASE_URL in .env
#   TAMU_KEY_VAR=NAME      use the key in .env variable NAME instead of TAMU_API_KEY (e.g. TAMU_API_KEY_2)
#   JUDGE_BACKEND=groq|tamu  default: tamu when PROVIDER=tamu, else groq
#   JUDGE_MODEL=...        TAMU judge model (default protected.gpt-4.1-mini)
#   AGENT_TIMEOUT_SECONDS  per question (default 300 for dev, 120 for fast/quick)
#   MAX_ITERATIONS         agent step cap (default 10 for fast/quick; unset for dev = official)
#   TEMPERATURE            agent temperature (runner's --temperature; default 0). GPT-5.x models only accept 1.
#   GEMINI_RPM=8           Gemini pacing (free tier: 250K input tokens/min; ~14K/request)
#   LLM_RPM=30             TAMU pacing (no per-minute limit observed; $20/day allowance)
#   N=100                  dev-set size (when the split is first built)
#   DOMAINS="a b"          run/score only these domains (output gets a _subset suffix)
#   OUT=path               output folder override
#   MAX_PASSES=3 WAIT_S=90 retry passes / wait between them
#   PROGRESS_EVERY=30      seconds between progress lines
#   EVAL_ONLY=1            skip running, just score + report
# =============================================================================
set -uo pipefail

CAP="${1:-1}"
PROVIDER="${PROVIDER:-gemini}"
case "$PROVIDER" in
  gemini) MODEL="${2:-gemini-3.5-flash-lite}" ;;
  tamu)   MODEL="${2:-protected.gemini-3.1-flash-lite}" ;;
  *) echo "PROVIDER must be gemini or tamu"; exit 1 ;;
esac
SPLIT="${SPLIT:-dev}"
case "$SPLIT" in
  dev)   SPLIT_DIR=dev;      DEFAULT_TIMEOUT=300; DEFAULT_MAXIT="" ;;   # official defaults
  fast)  SPLIT_DIR=dev_fast; DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10 ;;
  quick) SPLIT_DIR=quick;    DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10 ;;
  fast500) SPLIT_DIR=fast500; DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10 ;;   # held-out: disjoint from fast + quick
  capped90) SPLIT_DIR=capped90; DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10 ;; # E1: baseline questions that hit the step cap (pre-built)
  capped10) SPLIT_DIR=capped10; DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10 ;; # pilot: 10 of the capped90 (pre-built)
  *) # any other pre-built fixed subset under data/<name>/ (e.g. built by experiments/make_subset.py)
     if [[ -f "${VAKRA_DIR:-$HOME/vakra}/data/$SPLIT/manifest_capability_2_dashboard_apis.json" || -f "${VAKRA_DIR:-$HOME/vakra}/data/$SPLIT/manifest_capability_1_bi_apis.json" ]]; then
       SPLIT_DIR=$SPLIT; DEFAULT_TIMEOUT=120; DEFAULT_MAXIT=10
     else
       echo "SPLIT must be dev, fast, quick, fast500, capped90, capped10 or a pre-built subset under data/"; exit 1
     fi ;;
esac
N="${N:-100}"
MAX_PASSES="${MAX_PASSES:-3}"
WAIT_S="${WAIT_S:-90}"
DOMAINS="${DOMAINS:-}"

cd "${VAKRA_DIR:-$HOME/vakra}" || exit 1
# shellcheck disable=SC1091
source .venv/bin/activate
set -a; [[ -f .env ]] && source .env; set +a
# Optional second TAMU key (agent + judge): TAMU_KEY_VAR=TAMU_API_KEY_2 -> use $TAMU_API_KEY_2 from .env
[[ -n "${TAMU_KEY_VAR:-}" ]] && TAMU_API_KEY="${!TAMU_KEY_VAR:-}"

export CAP PROVIDER MODEL SPLIT          # read by baseline_helpers.py report
# Experiment agent variant (agents/agent_variants.py), e.g. AGENT_VARIANT=graceful. Empty = official agent.
export AGENT_VARIANT="${AGENT_VARIANT:-}"
export VAKRA_AGENT_VARIANT="$AGENT_VARIANT"   # read by benchmark_runner.py [experiment-hook]
export GEMINI_RPM="${GEMINI_RPM:-8}"
export GEMINI_MAX_RETRIES="${GEMINI_MAX_RETRIES:-2}"
export AGENT_TIMEOUT_SECONDS="${AGENT_TIMEOUT_SECONDS:-$DEFAULT_TIMEOUT}"   # read by benchmark_runner.py
# Agent step cap (runner's --max-iterations). Without it the ReAct loop can run
# 50+ tool calls until the timeout. Empty = runner default (no cap).
export MAX_ITERATIONS="${MAX_ITERATIONS-$DEFAULT_MAXIT}"
if [[ -z "${JUDGE_BACKEND:-}" ]]; then
  [[ "$PROVIDER" == tamu ]] && JUDGE_BACKEND=tamu || JUDGE_BACKEND=groq
fi
export JUDGE_BACKEND
[[ "$JUDGE_BACKEND" == tamu ]] && export JUDGE_MODEL="${JUDGE_MODEL:-protected.gpt-4.1-mini}"

if [[ "$PROVIDER" == tamu ]]; then
  # Point the runner's existing `openai` provider at the TAMU gateway, for this
  # run only (the openai SDK reads OPENAI_BASE_URL). See [tamu-patch] in agents/llm.py.
  [[ -n "${TAMU_API_KEY:-}" && -n "${TAMU_BASE_URL:-}" ]] \
    || { echo "Set TAMU_API_KEY and TAMU_BASE_URL in ~/vakra/.env"; exit 1; }
  export OPENAI_API_KEY="$TAMU_API_KEY" OPENAI_BASE_URL="$TAMU_BASE_URL"
  unset OPENAI_API_BASE GOOGLE_API_KEY
  export OPENAI_COMPAT_NO_NULL_CONTENT=1
  export LLM_RPM="${LLM_RPM:-30}" LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-2}"
fi

# The official tool wrapper reads mcp Tool.inputSchema, which mcp 2.x renamed;
# with 2.x every tool silently loses its parameter schema. Refuse to run.
python -c 'import sys, importlib.metadata as m; sys.exit(int(m.version("mcp").split(".")[0]) >= 2)' \
  || { echo "mcp $(python -c 'import importlib.metadata as m; print(m.version("mcp"))') is installed; this code needs mcp 1.x. Run: pip install 'mcp>=1.0,<2'"; exit 1; }

case "$CAP" in
  1) CAPDIR=capability_1_bi_apis;            EVALNAME=capability_bi_apis ;;
  2) CAPDIR=capability_2_dashboard_apis;     EVALNAME=capability_dashboard_apis ;;
  3) CAPDIR=capability_3_multihop_reasoning; EVALNAME=capability_multihop_reasoning ;;
  4) CAPDIR=capability_4_multiturn;          EVALNAME=capability_multiturn ;;
  *) echo "Capability must be 1-4"; exit 1 ;;
esac

DEFAULT_OUT="output/baseline_${CAPDIR}_${MODEL//[^A-Za-z0-9._-]/_}"
[[ "$SPLIT" != dev ]] && DEFAULT_OUT="${DEFAULT_OUT}_${SPLIT}"
[[ -n "$DOMAINS" ]] && DEFAULT_OUT="${DEFAULT_OUT}_subset"
OUT="${OUT:-$DEFAULT_OUT}"
DEV_ROOT="$PWD/data/$SPLIT_DIR/$CAPDIR"     # runner reads $DEV_ROOT/input/*.json
DEV_IN="$DEV_ROOT/input"
DEV_GT="$DEV_ROOT/output"
LOG="$OUT/baseline_run.log"
mkdir -p "$OUT"
read -r -a DOMAIN_ARR <<< "$DOMAINS"
# Exact token usage per agent request (TAMU/OpenAI client), for cost tracking. See [tamu-patch] in agents/llm.py.
OUT_ABS="$OUT"; [[ "$OUT" == /* ]] || OUT_ABS="$PWD/$OUT"
export LLM_USAGE_LOG="${LLM_USAGE_LOG:-$OUT_ABS/llm_usage.jsonl}"
# E2 (AGENT_VARIANT=valuehint): one JSON line per empty tool result and the values probed (only written by that variant)
export VALUEHINT_LOG="${VALUEHINT_LOG:-$OUT_ABS/value_hints.jsonl}"

say() { printf '\n==> %s\n' "$*" | tee -a "$LOG"; }
H() { python baseline_helpers.py "$@"; }
phase() { echo "$1" > "$OUT/.phase"; }

# run_one DOMAIN INPUT_ROOT OUTPUT_DIR — one official runner call for one domain
run_one() {
  echo "--- $1" | tee -a "$LOG"
  env "CAPABILITY_${CAP}_DIR=$2" python benchmark_runner.py \
      --capability_id "$CAP" --domain "$1" \
      --provider openai --model "$MODEL" --output "$3" \
      ${MAX_ITERATIONS:+--max-iterations "$MAX_ITERATIONS"} \
      ${TEMPERATURE:+--temperature "$TEMPERATURE"} >>"$LOG" 2>&1 \
    || echo "    runner exited with an error for $1 (details in $LOG)" | tee -a "$LOG"
}

quota_stop() {
  say "Daily quota / allowance looks exhausted — stopping."
  echo "Re-run the same command after it resets; finished questions are kept." | tee -a "$LOG"
  STOPPED=1
}

# Progress ticker: a status line every PROGRESS_EVERY seconds (+ OUT/status.txt)
TICKER=""
start_ticker() {
  ( while sleep "${PROGRESS_EVERY:-30}"; do H progress "$OUT"; done ) &
  TICKER=$!
}
stop_ticker() { [[ -n "$TICKER" ]] && kill "$TICKER" 2>/dev/null; TICKER=""; }
trap stop_ticker EXIT

# ---------------------------------------------------------------------------
RPM_SHOWN=$([[ "$PROVIDER" == tamu ]] && echo "$LLM_RPM" || echo "$GEMINI_RPM")
say "Baseline: capability $CAP | split $SPLIT | agent $PROVIDER / $MODEL${AGENT_VARIANT:+ [variant: $AGENT_VARIANT]} | judge $JUDGE_BACKEND${JUDGE_MODEL:+ / $JUDGE_MODEL} | timeout ${AGENT_TIMEOUT_SECONDS}s | max steps ${MAX_ITERATIONS:-none}${TEMPERATURE:+ | temperature $TEMPERATURE} | pacing ${RPM_SHOWN} req/min${DOMAINS:+ | domains: $DOMAINS}"
echo "Output: $OUT   (status from another terminal: python baseline_helpers.py status $OUT)" | tee -a "$LOG"
STOPPED=0

running=$(docker inspect -f '{{.State.Running}}' "$CAPDIR" 2>/dev/null)
[[ "$running" == "true" ]] \
  || { echo "Container $CAPDIR is not running. Start Docker Desktop, then: docker compose up -d"; exit 1; }

if [[ "${EVAL_ONLY:-0}" != "1" ]]; then
  [[ -n "${OPENAI_API_KEY:-}${GOOGLE_API_KEY:-}" ]] \
    || { echo "OPENAI_API_KEY (your Gemini key) isn't set. Add it to ~/vakra/.env or export it."; exit 1; }
  if [[ "$PROVIDER" == gemini && -n "${OPENAI_BASE_URL:-}" ]]; then
    echo "Note: OPENAI_BASE_URL is set ($OPENAI_BASE_URL) — the Gemini client ignores it." | tee -a "$LOG"
  fi
  if [[ "$MODEL" == gemini* ]] && ! grep -q "gemini-patch" agents/llm.py; then
    echo "Gemini patch not applied — run: bash ~/patch_gemini.sh"; exit 1
  fi

  say "1/5 Question set ($SPLIT)"
  if [[ "$SPLIT" == dev ]]; then
    python make_dev_split.py --capability "$CAP" --n "$N" | tee -a "$LOG"
  elif [[ "$SPLIT" == capped90 || "$SPLIT" == capped10 ]]; then
    echo "Using the fixed E1 set data/capped90 (built from the baseline's step-capped questions)." | tee -a "$LOG"
  elif [[ "$SPLIT_DIR" == "$SPLIT" && "$SPLIT" != fast500 && "$SPLIT" != quick && "$SPLIT" != dev ]]; then
    echo "Using the fixed pre-built subset data/$SPLIT_DIR." | tee -a "$LOG"
  elif [[ "$SPLIT" == fast500 ]]; then
    python make_fast_split.py --capability "$CAP" --n 500 --name fast500 --quick-n 0 \
      --exclude-manifest "data/dev_fast/manifest_$CAPDIR.json" "data/quick/manifest_$CAPDIR.json" \
      2>&1 | grep -vE '"level"|DEBUG|podman' | tee -a "$LOG"
  else
    python make_fast_split.py --capability "$CAP" --n "$N" 2>&1 | grep -vE '"level"|DEBUG|podman' | tee -a "$LOG"
  fi
  [[ -d "$DEV_IN" ]] || { echo "Question set missing: $DEV_IN"; exit 1; }

  H session-start "$OUT" "$DEV_IN" "$LOG" "${DOMAIN_ARR[@]}"
  phase running
  start_ticker

  say "2/5 Running domains"
  mapfile -t TODO < <(H todo "$OUT" "$DEV_IN" "${DOMAIN_ARR[@]}")
  echo "Domains to run: ${#TODO[@]}" | tee -a "$LOG"
  for d in "${TODO[@]}"; do
    run_one "$d" "$DEV_ROOT" "$OUT"
    H domain-stat "$OUT" "$d" | tee -a "$LOG"
    H progress "$OUT" | tee -a "$LOG"
    if H quota-hit "$OUT" "$d"; then quota_stop; break; fi
  done

  if (( ! STOPPED )); then
    for pass in $(seq 1 "$MAX_PASSES"); do
      RETRY_ROOT="$OUT/_retry"
      mapfile -t RETRY < <(H prep-retry "$OUT" "$DEV_IN" "$RETRY_ROOT" "${DOMAIN_ARR[@]}")
      (( ${#RETRY[@]} == 0 )) && { echo "No questions need an infrastructure retry." | tee -a "$LOG"; break; }
      phase "retrying (pass $pass)"
      say "3/5 Retry pass $pass of $MAX_PASSES — failed questions in: ${RETRY[*]}"
      echo "Waiting ${WAIT_S}s first..." | tee -a "$LOG"
      sleep "$WAIT_S"
      PASS_OUT="$RETRY_ROOT/pass$pass"
      rm -rf "$PASS_OUT"
      for d in "${RETRY[@]}"; do
        run_one "$d" "$RETRY_ROOT" "$PASS_OUT"
        H merge-retry "$OUT" "$PASS_OUT" "$pass" "$d" | tee -a "$LOG"
        if H quota-hit "$PASS_OUT" "$d"; then quota_stop; break 2; fi
      done
    done
  fi
  stop_ticker
fi

say "4/5 Status"
H summary "$OUT" "$DEV_IN" "${DOMAIN_ARR[@]}" | tee -a "$LOG"
SUMMARY_RC=${PIPESTATUS[0]}   # 0 = complete, 3 = questions without output, 4 = only retry-exhausted failures left
(( STOPPED )) && { phase "stopped (quota)"; exit 0; }
if (( SUMMARY_RC == 3 )) && [[ "${EVAL_ONLY:-0}" != "1" ]]; then
  phase "incomplete"
  echo "Run is not complete — scoring skipped. Re-run the same command to continue." | tee -a "$LOG"
  exit 0
fi

mapfile -t PRED_FILES < <(for f in "$OUT"/*.json; do
  b=$(basename "$f"); [[ "$b" == *_tools.json || "$b" == results.json || "$b" == failures.json ]] && continue
  if [[ -z "$DOMAINS" || " $DOMAINS " == *" ${b%.json} "* ]]; then echo "$f"; fi
done)
python validate_output.py "${PRED_FILES[@]}" 2>&1 | tail -3 | tee -a "$LOG"

if [[ "$JUDGE_BACKEND" == groq && -z "${API_KEY:-}" ]]; then
  say "5/5 Scoring skipped — no Groq judge key"
  echo "Add API_KEY=<your Groq key> to ~/vakra/.env (or use JUDGE_BACKEND=tamu), then: EVAL_ONLY=1 ... bash run_baseline.sh $CAP $MODEL" | tee -a "$LOG"
  exit 0
fi
if [[ "$JUDGE_BACKEND" == tamu && -z "${TAMU_API_KEY:-}" ]]; then
  echo "JUDGE_BACKEND=tamu needs TAMU_API_KEY in ~/vakra/.env"; exit 1
fi

[[ -f "$OUT/.session.json" ]] || H session-start "$OUT" "$DEV_IN" "$LOG" "${DOMAIN_ARR[@]}"
phase "scoring"
start_ticker
say "5/5 Scoring with the official evaluator (judge: $JUDGE_BACKEND${JUDGE_MODEL:+ / $JUDGE_MODEL})"
EVAL_ARGS=(--capability_name "$EVALNAME" --gt_root "$DEV_GT" --pred_root "$OUT" --output "$OUT/results.json")
[[ -n "$DOMAINS" ]] && EVAL_ARGS+=(--domains "${DOMAIN_ARR[@]}")
for attempt in 1 2 3; do
  python evaluator/evaluator.py "${EVAL_ARGS[@]}" >>"$LOG" 2>&1 \
    || echo "    evaluator exited with an error (details in $LOG)" | tee -a "$LOG"
  mapfile -t JERR < <(H judge-errors "$OUT/results.json")
  (( ${#JERR[@]} == 0 )) && break
  echo "Judge errors (scored 0 by the evaluator) in: ${JERR[*]}" | tee -a "$LOG"
  if (( attempt < 3 )); then
    H judge-errors "$OUT/results.json" --drop >/dev/null
    echo "Re-scoring those domains in 60s..." | tee -a "$LOG"; sleep 60
  else
    echo "WARNING: judge errors remain — the score undercounts. Re-run with EVAL_ONLY=1 later." | tee -a "$LOG"
  fi
done
stop_ticker
phase "done"
H progress "$OUT" >/dev/null   # final status.txt (the ticker stops before "done" is set)

if [[ -f "$OUT/results.json" ]]; then
  say "Failure analysis (replays the agent's calls; no LLM)"
  python analyze_failures.py "$OUT" "$DEV_ROOT" "$OUT/results.json" 2>&1 \
    | grep -vE '"level"|DEBUG|podman' | tee -a "$LOG"
  say "Report"
  H report "$OUT" "$DEV_ROOT" "$OUT/results.json" | tee -a "$LOG"
else
  echo "No results file — see $LOG" | tee -a "$LOG"
fi
echo -e "\nDone. Report: $OUT/report.md   Full log: $LOG"
