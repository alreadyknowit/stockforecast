#!/usr/bin/env bash
# One-time history extension: rebuild everything from grid_start in
# configs/settings.yaml (2015-01-02), in the background, without Claude.
#
# Usage (from anywhere):
#   bash scripts/extend_history_2015.sh            start in the background and return
#   bash scripts/extend_history_2015.sh --status   show whether it runs and the current step
#   bash scripts/extend_history_2015.sh --stop     stop a running extension
#
# What the background job does (expected 0.5-1 day for ~195 tickers; most of it
# is downloading 2015-2023 prices and SEC data and computing features):
#   1. refresh --no-train   fetch the older data, build features, dataset, leak-check
#   2. refresh              fetch again (retries downloads that failed in step 1),
#                           then train, evaluate, promote and score; retried once
#                           after 10 minutes if it fails
#   3. report eval --phase all-window   evaluation over every labeled week since 2016
# The Mac is kept awake (caffeinate) while it runs. Output goes to
# logs/history_2015_<local time>.log; a notification appears when it ends.
# Observations are only added, never deleted. The weekly launchd refresh waits
# out (skips) while this holds data/refresh.lock.

set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
STATE_DIR="$ROOT/logs"
PID_FILE="$STATE_DIR/history_2015.pid"
STATUS_FILE="$STATE_DIR/history_2015.status"
LOG_POINTER="$STATE_DIR/history_2015.current_log"
mkdir -p "$STATE_DIR"

running_pid() {
  [ -f "$PID_FILE" ] || return 1
  local pid
  pid="$(cat "$PID_FILE")"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo "$pid"
    return 0
  fi
  return 1
}

kill_tree() {
  local child
  for child in $(pgrep -P "$1"); do
    kill_tree "$child"
  done
  kill "$1" 2>/dev/null
}

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
set_status() { echo "$*" > "$STATUS_FILE"; say "STATUS: $*"; }

notify() {
  command -v osascript >/dev/null 2>&1 \
    && osascript -e "display notification \"$1\" with title \"stockforecast\"" >/dev/null 2>&1
  return 0
}

run_job() {
  local started rc
  started=$(date +%s)
  say "History extension started in $ROOT (pid $$)"
  "$PY" -m stockforecast window

  set_status "RUNNING step 1/3: refresh --no-train (fetch older data, features, dataset)"
  "$PY" -m stockforecast refresh --no-train
  rc=$?
  say "step 1 exit code: $rc (step 2 runs either way; it retries failed downloads)"

  set_status "RUNNING step 2/3: refresh (fetch retry, train, evaluate, promote)"
  "$PY" -m stockforecast refresh
  rc=$?
  if [ $rc -ne 0 ]; then
    say "step 2 failed (exit $rc); retrying once in 10 minutes"
    sleep 600
    set_status "RUNNING step 2/3 (retry): refresh"
    "$PY" -m stockforecast refresh
    rc=$?
  fi
  if [ $rc -ne 0 ]; then
    set_status "FAILED at step 2 (refresh exit $rc) after $(( ($(date +%s) - started) / 60 )) min; see $(cat "$LOG_POINTER")"
    notify "History extension FAILED (refresh exit $rc). See logs/."
    return $rc
  fi

  set_status "RUNNING step 3/3: report eval --phase all-window"
  "$PY" -m stockforecast report eval --phase all-window
  rc=$?
  local minutes=$(( ($(date +%s) - started) / 60 ))
  if [ $rc -ne 0 ]; then
    set_status "DONE with a warning: model trained and promoted, but the all-window eval failed (exit $rc); total $minutes min"
  else
    set_status "DONE: data from 2015, new model promoted, all-window eval written under reports/; total $minutes min"
  fi
  notify "History extension finished ($minutes min)."
  return 0
}

case "${1:-start}" in
  --run)
    trap 'rm -f "$PID_FILE"' EXIT
    run_job
    exit $?
    ;;
  --status)
    if pid="$(running_pid)"; then
      echo "Running (pid $pid)."
    else
      echo "Not running."
    fi
    [ -f "$STATUS_FILE" ] && echo "Last status: $(cat "$STATUS_FILE")"
    if [ -f "$LOG_POINTER" ] && [ -f "$(cat "$LOG_POINTER")" ]; then
      log="$(cat "$LOG_POINTER")"
      echo "Log: $log"
      step="$(grep -E '^\[[0-9]\] ' "$log" | tail -1)"
      [ -n "$step" ] && echo "Current refresh step: $step"
      echo "Last lines:"
      tail -5 "$log"
    fi
    exit 0
    ;;
  --stop)
    if pid="$(running_pid)"; then
      kill_tree "$pid"
      set_status "STOPPED by user"
      echo "Stopped (pid $pid). Running it again later continues where the data left off."
    else
      echo "Not running."
    fi
    exit 0
    ;;
  start) ;;
  *)
    echo "Usage: bash scripts/extend_history_2015.sh [--status|--stop]"
    exit 2
    ;;
esac

# ---- start: checks, then launch in the background -------------------------
if pid="$(running_pid)"; then
  echo "Already running (pid $pid). Check it with: bash scripts/extend_history_2015.sh --status"
  exit 1
fi
if ! grep -q '^grid_start: 2015-01-02' configs/settings.yaml; then
  echo "configs/settings.yaml does not have grid_start: 2015-01-02; nothing started."
  exit 1
fi
if [ -f data/refresh.lock ]; then
  lock_pid="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid", ""))' data/refresh.lock 2>/dev/null)"
  if [ -n "$lock_pid" ] && kill -0 "$lock_pid" 2>/dev/null; then
    echo "A refresh is running right now (pid $lock_pid). Start this after it finishes."
    exit 1
  fi
fi
free_gb="$(df -g . | awk 'NR==2 {print $4}')"
if [ -n "$free_gb" ] && [ "$free_gb" -lt 20 ]; then
  echo "Only ${free_gb} GB free disk; at least 20 GB is needed. Nothing started."
  exit 1
fi

LOG="$STATE_DIR/history_2015_$(date +%Y%m%d_%H%M%S).log"
echo "$LOG" > "$LOG_POINTER"
export PYTHONUNBUFFERED=1
nohup caffeinate -is bash "$0" --run > "$LOG" 2>&1 &
echo $! > "$PID_FILE"
set_status "STARTED (pid $!)" > /dev/null
echo "Started in the background (pid $!). You can close the Terminal."
echo "Log:      $LOG"
echo "Progress: bash scripts/extend_history_2015.sh --status"
echo "Stop:     bash scripts/extend_history_2015.sh --stop"
