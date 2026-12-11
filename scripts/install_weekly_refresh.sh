#!/usr/bin/env bash
# Install a weekly macOS launchd job that runs run_pipeline.sh (python -m stockforecast refresh)
# every Saturday at 10:00 local time.
#
# Usage (from anywhere):  bash scripts/install_weekly_refresh.sh [--dry-run]
#   --dry-run  print the plist and the commands, change nothing.
#
# StartCalendarInterval: if the Mac was asleep at Saturday 10:00, launchd starts the
# run when it wakes. (A Mac that was shut down does not catch up.)
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown option: $arg (only --dry-run)" >&2; exit 2 ;;
  esac
done

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.stockforecast.refresh"
AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST="$AGENTS_DIR/$LABEL.plist"
LOG_DIR="$PROJECT_DIR/logs"
DOMAIN="gui/$(id -u)"

xml_escape() {
  local value="$1"
  value="${value//&/&amp;}"
  value="${value//</&lt;}"
  value="${value//>/&gt;}"
  printf '%s' "$value"
}

P="$(xml_escape "$PROJECT_DIR")"
L="$(xml_escape "$LOG_DIR")"

PLIST_TEXT="<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$P/run_pipeline.sh</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$P</string>
  <!-- Every Saturday (Weekday 6) at 10:00 local time -->
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key>
    <integer>6</integer>
    <key>Hour</key>
    <integer>10</integer>
    <key>Minute</key>
    <integer>0</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>$L/launchd_refresh.out.log</string>
  <key>StandardErrorPath</key>
  <string>$L/launchd_refresh.err.log</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key>
  <false/>
</dict>
</plist>"

echo "Project:  $PROJECT_DIR"
echo "Schedule: every Saturday at 10:00 local time (launchd StartCalendarInterval Weekday=6 Hour=10 Minute=0)"
echo "Runs:     /bin/bash $PROJECT_DIR/run_pipeline.sh"
echo "Logs:     $LOG_DIR/launchd_refresh.out.log, $LOG_DIR/launchd_refresh.err.log,"
echo "          plus logs/refresh_<UTC time>.log/.json and pipeline_log_<time>.txt per run"
echo "Plist:    $PLIST"
echo

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY RUN: nothing is written or loaded. The plist would be:"
  echo "--------------------------------------------------------------"
  echo "$PLIST_TEXT"
  echo "--------------------------------------------------------------"
  echo "Commands that would run:"
  echo "  mkdir -p \"$AGENTS_DIR\" \"$LOG_DIR\""
  echo "  (write the plist above to $PLIST)"
  echo "  launchctl bootout $DOMAIN \"$PLIST\"   # only if already loaded"
  echo "  launchctl bootstrap $DOMAIN \"$PLIST\""
  echo
  echo "Check afterwards with:  launchctl list | grep stockforecast"
  exit 0
fi

if [ ! -x "$PROJECT_DIR/.venv/bin/python" ]; then
  echo "WARNING: $PROJECT_DIR/.venv/bin/python not found; run_pipeline.sh needs the .venv." >&2
fi

mkdir -p "$AGENTS_DIR" "$LOG_DIR"
printf '%s\n' "$PLIST_TEXT" > "$PLIST"
echo "Wrote $PLIST"
if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
  launchctl bootout "$DOMAIN" "$PLIST" || true
  echo "Unloaded the previous $LABEL job"
fi
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Loaded: launchctl bootstrap $DOMAIN $PLIST"
echo
echo "Check it with:      launchctl list | grep stockforecast"
echo "Run it now (test):  launchctl kickstart $DOMAIN/$LABEL"
echo "Remove it with:     bash scripts/uninstall_weekly_refresh.sh"
