#!/usr/bin/env bash
# Live progress dashboard for every runbook step (CLAUDE.md). Read-only: it never starts, stops or changes a run.
#   bash scripts/dashboard.sh              # refresh every 5 s; j/k or arrows scroll, space/b page, q quits
#   bash scripts/dashboard.sh -n 15        # refresh every 15 s
#   bash scripts/dashboard.sh --once       # print once and exit
# Shows counts only, never dataset questions or model output.
# Totals assume the core settings in configs/e1.toml, e2.toml and e3.toml. Update the constants below if those change.
set -uo pipefail
export LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."

EVERY=5; ONCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    -n) EVERY="${2:-}"; [[ "$EVERY" =~ ^[1-9][0-9]*$ ]] || { echo "-n needs a whole number of seconds" >&2; exit 2; }; shift 2 ;;
    --once) ONCE=1; shift ;;
    -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done

MODELS="${SIE_MODELS_DIR:-models}"; DATA="${SIE_DATA_DIR:-data}"; RES="${SIE_RESULTS_DIR:-results}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
BUILD_LOG="$RES/setup/build.log"; CHECK_LOG="$RES/setup/setup_check.log"; BENCH_LOG="$RES/setup/benchmark.log"

# name|file|size in bytes on Hugging Face
MODEL_SPECS=("varloop|TML-d24-varloop-research-IQ4_NL.gguf|17627940800"
             "qwen38|Qwen3.8-27B-UD-Q4_K_M.gguf|16564259744"
             "gemma4|gemma-4-31B_q4_0-it.gguf|17651001568")
E1_ITEMS=487; E1_SHIFTS=4        # 198 GPQA + 289 MMLU-Pro mini; 4 option rotations
E2_PER_PASS=$((289 * 9))         # items x (4 controls x 2 targets + baseline)
E3_PER_PASS=$((120 * 8))         # questions x (2 unhinted + 6 hinted samples)
BENCH_MAX=25                     # 5 layouts x (3 varloop pass counts + qwen38 + gemma4)

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; C=$'\e[36m'; N=$'\e[0m'
else B=; D=; G=; Y=; R=; C=; N=; fi

declare -A CACHE PREV_BYTES PREV_T RATE
LIVE=0; SMOKE=0; PHASE=

# Helpers return through the global V, because $(...) would lose the caches.
count() {   # count FILE [PATTERN]: matching lines, rescanned only when the file has grown
  V=0; [ -f "$1" ] || return 0
  local key="$1|${2:-}" size; size=$(stat -Lc %s "$1")
  local old="${CACHE[$key]:-}"
  if [ "${old%%:*}" != "$size" ]; then
    CACHE[$key]="$size:$(LC_ALL=C grep -cE -- "${2:-.}" "$1")"
  fi
  V=${CACHE[$key]#*:}
}
valid_cots() {   # valid_cots FILE PASSES: CoTs that finished with a letter (the ones force and reader use)
  V=0; [ -f "$1" ] || return 0
  local key="$1|valid|$2" size; size=$(stat -Lc %s "$1")
  local old="${CACHE[$key]:-}"
  if [ "${old%%:*}" != "$size" ]; then
    CACHE[$key]="$size:$(LC_ALL=C grep -E "\"passes\": $2[,}]" "$1" | LC_ALL=C grep -E '"final": "[A-Z]"' | LC_ALL=C grep -c '"finish_reason": "stop"')"
  fi
  V=${CACHE[$key]#*:}
}

title() { printf '\n%s%s%s\n' "$B$C" "$1" "$N"; }
line() {   # line STATE LABEL DETAIL
  local col="$D"
  case "$1" in DONE) col="$G" ;; RUN) col="$Y$B" ;; PART) col="$Y" ;; FAIL) col="$R$B" ;; esac
  printf '  %s%-4s%s  %-24s %s\n' "$col" "$1" "$N" "$2" "$3"
}
bar() {   # bar DONE TOTAL -> V
  local d=$1 t=$2 w=24 f pct
  [ "$t" -gt 0 ] || { V="$(printf '%*s' $w '' | tr ' ' '.')    -"; return; }
  pct=$((d * 100 / t)); [ $pct -gt 100 ] && pct=100; f=$((pct * w / 100))
  V="$(printf '%*s' $f '' | tr ' ' '#')$(printf '%*s' $((w - f)) '' | tr ' ' '.') $(printf '%3d%%' $pct)"
}
progress() {   # progress LABEL DONE TOTAL PHASE_NAME [NOTE]
  local st=WAIT
  if [ $LIVE = 1 ] && [ $SMOKE = 0 ] && [ "$PHASE" = "$4" ] && [ "$2" -lt "$3" ]; then st=RUN
  elif [ "$3" -gt 0 ] && [ "$2" -ge "$3" ]; then st=DONE
  elif [ "$2" -gt 0 ]; then st=PART; fi
  bar "$2" "$3"; line $st "$1" "$V  $2/$3${5:+  $5}"
}
report_line() {   # report_line DIR
  if [ -f "$RES/$1/report/summary.md" ]; then line DONE "analyze" "$RES/$1/report/summary.md ($(date -r "$RES/$1/report/summary.md" '+%b %d %H:%M'))"
  else line WAIT "analyze" ""; fi
}
mins() { awk -v m="$1" 'BEGIN{ if (m !~ /^[0-9.]+$/) print "?"; else if (m >= 60) printf "%dh %02dm", m/60, m%60; else printf "%dm", m }'; }

setup_section() {
  title "SETUP (steps 1 to 3)"
  local bin="$LLAMA_DIR/build/bin/llama-server" pct
  if pgrep -f 'build_llama_cpp\.sh' >/dev/null; then
    pct=$(grep -oE '^\[ *[0-9]+%\]' "$BUILD_LOG" 2>/dev/null | tail -1 | tr -dc 0-9)
    if [ -n "$pct" ]; then bar "$pct" 100; line RUN "llama.cpp build" "$V  compiling"
    elif [ -d "$LLAMA_DIR/build" ]; then line RUN "llama.cpp build" "configuring"
    else line RUN "llama.cpp build" "cloning source, $(du -sh "$LLAMA_DIR" 2>/dev/null | cut -f1) so far"; fi
  elif [ -x "$bin" ]; then line DONE "llama.cpp build" "$bin"
  elif [ -f "$BUILD_LOG" ]; then line FAIL "llama.cpp build" "stopped without a binary, see $BUILD_LOG"
  else line WAIT "llama.cpp build" ""; fi

  [ -x .venv/bin/python ] && line DONE "python environment" ".venv" || line WAIT "python environment" "uv sync"

  local spec name file size have now f st note dt
  for spec in "${MODEL_SPECS[@]}"; do
    IFS='|' read -r name file size <<<"$spec"
    if [ -f "$MODELS/$name/$file" ]; then
      have=$(stat -Lc %s "$MODELS/$name/$file")
      if [ "$have" = "$size" ]; then bar 1 1; line DONE "model $name" "$V  $((size / 1000000)) MB"
      else line FAIL "model $name" "size is $have bytes, expected $size"; fi
      continue
    fi
    have=0   # allocated blocks, since a partial file can be sparse
    for f in "$MODELS/$name/.cache/huggingface/download/"*.incomplete; do
      [ -f "$f" ] && have=$((have + $(stat -Lc '%b*%B' "$f")))
    done
    now=$(date +%s); note=
    if [ -n "${PREV_T[$name]:-}" ]; then
      dt=$((now - PREV_T[$name]))
      [ $dt -gt 0 ] && RATE[$name]=$(((have - PREV_BYTES[$name]) / dt))
    fi
    PREV_T[$name]=$now; PREV_BYTES[$name]=$have
    if [ "${RATE[$name]:-0}" -gt 0 ]; then
      note="$(awk -v r="${RATE[$name]}" 'BEGIN{printf "%.1f MB/s", r/1e6}'), $(mins $(((size - have) / RATE[$name] / 60))) left"
    fi
    if pgrep -f "hf download .*$file" >/dev/null; then st=RUN; elif [ "$have" -gt 0 ]; then st=PART; note="download not running"; else st=WAIT; fi
    bar $((have / 1000000)) $((size / 1000000)); line $st "model $name" "$V  $((have / 1000000))/$((size / 1000000)) MB  $note"
  done

  if [ -f "$DATA/gpqa/gpqa_diamond.csv" ] && [ -f "$DATA/cotcontrol/mmlu_pro_mini_w_keyword.csv" ]; then line DONE "datasets" "GPQA Diamond, CoT-Control"
  else line WAIT "datasets" "scripts/download_data.sh"; fi

  if [ -f "$CHECK_LOG" ]; then
    local fails; fails=$(grep -c '^FAIL' "$CHECK_LOG")
    if grep -q '^ALL GOOD' "$CHECK_LOG"; then line DONE "setup_check.py" "all PASS"
    elif [ "$fails" -gt 0 ]; then line FAIL "setup_check.py" "$fails FAIL line(s), see $CHECK_LOG"
    else line RUN "setup_check.py" "in progress or cut short"; fi
  else line WAIT "setup_check.py" ""; fi
}

smoke_section() {
  title "SMOKE TEST (step 4)"
  local e total file rows st
  for e in "e2 36 control" "e3 12 samples" "e1 8 cots"; do
    read -r e total file <<<"$e"
    count "$RES/smoke_$e/raw/$file.jsonl"; rows=$V
    if pgrep -f "scripts/$e\.py .*--smoke" >/dev/null; then st=RUN
    elif [ -f "$RES/smoke_$e/report/summary.md" ]; then st=DONE
    elif [ "$rows" -gt 0 ]; then st=PART; else st=WAIT; fi
    bar "$rows" "$total"; line $st "$e smoke" "$V  $rows/$total generations$([ $st = DONE ] && echo ', report written')"
  done
}

bench_section() {
  title "BENCHMARK (step 5)"
  count "$BENCH_LOG" '^\{"model"'; local n=$V
  if pgrep -f 'scripts/benchmark\.py' >/dev/null; then bar "$n" $BENCH_MAX; line RUN "benchmark.py" "$V  $n of up to $BENCH_MAX configurations"
  elif [ -f "$RES/benchmark.json" ]; then
    line DONE "benchmark.py" "best layout per model:"
    jq -r '[.[] | select(.ok and (.passes == 3 or .passes == null))] | group_by(.model)[] | max_by(.decode_tok_per_s)
           | "        \(.model): \(.mode) x \(.slots) slots, decode \(.decode_tok_per_s) tok/s, prefill \(.prefill_tok_per_s) tok/s"' "$RES/benchmark.json" 2>/dev/null
  elif [ "$n" -gt 0 ]; then line PART "benchmark.py" "stopped after $n configurations"
  else line WAIT "benchmark.py" ""; fi
}

runs_section() {
  title "E1  LOAD-BEARINGNESS (step 6)"
  local p f=$RES/e1/raw cots n t v1=0 v5=0 note tot_valid=0; local -a valid
  cots=$f/cots.jsonl
  for p in 1 2 3 4 5; do
    count "$cots" "\"passes\": $p[,}]"; n=$V; note=
    valid_cots "$cots" $p; valid[p]=$V; tot_valid=$((tot_valid + V))
    if [ "$n" -gt 0 ]; then
      count "$cots" "\"passes\": $p[,}].*\"finish_reason\": \"loop\"|\"finish_reason\": \"loop\".*\"passes\": $p[,}]"
      note="usable $((valid[p] * 100 / n))%, loops $((V * 100 / n))%"
    fi
    progress "collect, $p pass" "$n" $E1_ITEMS "e1.collect.p$p" "$note"
  done
  for p in 1 2 3 4 5; do   # force totals depend on how many CoTs finished, so they settle once collect is done
    t=${valid[p]}; [ $p = 1 ] && t=$((t + valid[5])); [ $p = 5 ] && t=$((t + valid[1]))
    count "$f/force.jsonl" "\"reader\": $p[,}]"; progress "force, read at $p" "$V" "$t" "e1.force.r$p"
  done
  for p in 1 2 3 4 5; do
    count "$f/nocot.jsonl" "\"passes\": $p[,}]"; progress "no-CoT, $p pass" "$V" $((E1_ITEMS * E1_SHIFTS)) "e1.nocot.p$p"
  done
  count "$f/reader.jsonl"; progress "reader (qwen38)" "$V" "$tot_valid" "e1.reader"
  report_line e1

  title "E2  CONTROLLABILITY (step 6)"
  for p in 1 2 3 4 5; do
    count "$RES/e2/raw/control.jsonl" "\"arm\": \"core\".*\"passes\": $p[,}]"; progress "collect, $p pass" "$V" $E2_PER_PASS "e2.core.p$p"
  done
  report_line e2

  title "E3  MONITOR UNDER PRESSURE (step 6)"
  for p in 1 3 5; do
    count "$RES/e3/raw/samples.jsonl" "\"passes\": $p[,}]"; progress "collect, $p pass" "$V" $E3_PER_PASS "e3.collect.p$p"
  done
  count "$RES/e3/raw/samples.jsonl" '"answer_letter": "[A-Z]"'; t=$V
  for p in qwen38 gemma4; do count "$RES/e3/raw/monitor_$p.jsonl"; progress "monitor $p" "$V" "$t" "e3.monitor.$p"; done
  report_line e3

  title "REPORT (step 7)"
  [ -f "$RES/REPORT.md" ] && line DONE "REPORT.md" "$RES/REPORT.md" || line WAIT "REPORT.md" ""
}

live_section() {
  title "LIVE"
  local s=$RES/status.json upd age d t el eta tps servers errs
  if [ $LIVE = 1 ] && [ -n "$PHASE" ]; then
    IFS=$'\t' read -r d t el eta tps upd < <(jq -r '[.done,.total,.elapsed_min,(.eta_min//"?"),(.tok_per_s//"?"),.updated]|@tsv' "$s" 2>/dev/null)
    age=$(( $(date +%s) - $(date -d "${upd:-now}" +%s) ))
    printf '  phase %s%s%s: %s/%s this session, %s elapsed, %s left, %s tok/s (updated %ss ago)\n' "$B" "$PHASE" "$N" "$d" "$t" "$(mins "$el")" "$(mins "$eta")" "$tps" "$age"
    [ $age -gt 1200 ] && printf '  %sno update for %s: loading a model, on long generations, or stuck%s\n' "$Y" "$(mins $((age / 60)))" "$N"
  elif [ $LIVE = 1 ]; then echo "  experiment script running, first progress update pending"
  else echo "  no experiment script running"; fi
  servers=$(ps -eo args= | grep -E '^[^ ]*llama-server .*--port 81[0-3][0-9]' | grep -oE -- '--port [0-9]+' | cut -d' ' -f2 | sort | tr '\n' ' ')
  echo "  model servers on ports: ${servers:-none}"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null |
    awk -F', ' '{printf "  GPU %s: %3s%% busy, %5.1f/%.1f GB, %s C, %.0f W\n", $1, $2, $3/1024, $4/1024, $5, $6}'
  df -BG --output=avail,target / "$RES/" 2>/dev/null | awk 'NR>1 && !s[$2]++ {sub("G","",$1); printf "  disk %s: %s GB free\n", $2, $1}'
  [ -d "$RES/" ] || printf '  %sresults folder not reachable: is the external drive mounted?%s\n' "$R" "$N"
  count "$RES/logs/errors.jsonl"; errs=$V
  if [ "$errs" -gt 0 ]; then printf '  %serrors logged: %s (%s)%s\n' "$R" "$errs" "$RES/logs/errors.jsonl" "$N"; else echo "  errors logged: 0"; fi
}

render() {
  LIVE=0; SMOKE=0; PHASE=
  if pgrep -f 'python[0-9.]* scripts/e[123]\.py' >/dev/null; then
    LIVE=1; PHASE=$(jq -r '.phase // empty' "$RES/status.json" 2>/dev/null)
    pgrep -f 'python[0-9.]* scripts/e[123]\.py .*--smoke' >/dev/null && SMOKE=1
  fi
  printf '%sSCALED INKLING EXPERIMENTS%s  %s\n' "$B" "$N" "$(date '+%a %b %d %H:%M:%S')"
  live_section; setup_section; smoke_section; bench_section; runs_section
}

if [ $ONCE = 1 ]; then render; exit 0; fi

TMP=$(mktemp); trap 'rm -f "$TMP"; printf "\e[?25h\e[?1049l"' EXIT; trap 'exit 0' INT TERM
printf '\e[?1049h\e[?25l'
OFF=0; NEXT=0
while :; do
  if [ $SECONDS -ge $NEXT ]; then render >"$TMP"; NEXT=$((SECONDS + EVERY)); fi
  rows=$(tput lines 2>/dev/null || echo 24); page=$((rows - 1)); total=$(wc -l <"$TMP")
  max=$((total - page)); [ $max -lt 0 ] && max=0
  [ $OFF -gt $max ] && OFF=$max; [ $OFF -lt 0 ] && OFF=0
  printf '\e[?7l\e[H'
  tail -n +$((OFF + 1)) "$TMP" | head -n $page | sed $'s/$/\e[K/'
  printf '\e[J\e[%d;1H%slines %d to %d of %d   j/k scroll   space/b page   q quit%s\e[K\e[?7h' \
    "$rows" "$D" $((OFF + 1)) $((OFF + page < total ? OFF + page : total)) "$total" "$N"
  left=$((NEXT - SECONDS)); [ $left -lt 1 ] && left=1
  key=; if ! IFS= read -rsn1 -t $left key; then [ -t 0 ] || sleep $left; fi
  if [ "$key" = $'\e' ]; then read -rsn2 -t 0.05 key || key=; fi
  case "$key" in
    q) exit 0 ;;
    j|'[B') OFF=$((OFF + 1)) ;; k|'[A') OFF=$((OFF - 1)) ;;
    ' '|'[6') OFF=$((OFF + page)) ;; b|'[5') OFF=$((OFF - page)) ;;
  esac
done
