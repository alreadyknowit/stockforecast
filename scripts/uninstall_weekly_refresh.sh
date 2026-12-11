#!/usr/bin/env bash
# Unload and remove the weekly launchd job installed by install_weekly_refresh.sh.
#
# Usage:  bash scripts/uninstall_weekly_refresh.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown option: $arg (only --dry-run)" >&2; exit 2 ;;
  esac
done

LABEL="com.stockforecast.refresh"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY RUN: nothing is unloaded or removed. Commands that would run:"
  echo "  launchctl bootout $DOMAIN \"$PLIST\"   # only if loaded"
  echo "  rm \"$PLIST\""
  if [ -f "$PLIST" ]; then echo "($PLIST exists)"; else echo "($PLIST does not exist)"; fi
  exit 0
fi

if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
  launchctl bootout "$DOMAIN" "$PLIST" 2>/dev/null || launchctl bootout "$DOMAIN/$LABEL"
  echo "Unloaded $LABEL"
else
  echo "$LABEL was not loaded"
fi
if [ -f "$PLIST" ]; then
  rm "$PLIST"
  echo "Removed $PLIST"
else
  echo "$PLIST did not exist"
fi
echo "Check: launchctl list | grep stockforecast   (no output = removed)"
