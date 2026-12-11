#!/usr/bin/env bash
# Weekly refresh: a thin wrapper around `python -m stockforecast refresh`.
# Usage (from the project root):  bash run_pipeline.sh [log_file] [refresh options...]
#   e.g. bash run_pipeline.sh
#        bash run_pipeline.sh my_log.txt --skip-fetch --no-train
# The full output also goes to log_file (default pipeline_log_<local time>.txt);
# refresh itself writes logs/refresh_<UTC time>.log and .json.
# The exit code is the refresh exit code (0 only when every step succeeded).

cd "$(dirname "$0")" || exit 1
OUT="pipeline_log_$(date +%Y%m%d_%H%M%S).txt"
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  OUT="$1"
  shift
fi
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONUNBUFFERED=1

{
  echo "Çalıştırma zamanı: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "\$ $PY -m stockforecast refresh $*"
  "$PY" -m stockforecast refresh "$@"
  rc=$?
  echo "[exit code: $rc]"
  exit $rc
} 2>&1 | tee "$OUT"
rc=${PIPESTATUS[0]}
echo
echo "Çıktı dosyaya yazıldı: $OUT"
exit "$rc"
