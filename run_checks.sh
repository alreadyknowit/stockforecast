#!/usr/bin/env bash
# Kullanım (proje kökünden):  bash run_checks.sh [cikti_dosyasi]
# Çıktı dosyası verilmezse: run_log_YYYYMMDD_HHMMSS.txt

cd "$(dirname "$0")" || exit 1

OUT="${1:-run_log_$(date +%Y%m%d_%H%M%S).txt}"

source .venv/bin/activate
export PYTHONUNBUFFERED=1   # stdout/stderr sırası dosyada karışmasın

FAILED=()

run() {
  echo "=================================================="
  echo "\$ $*"
  echo "--------------------------------------------------"
  "$@"
  local rc=$?
  echo "[exit code: $rc]"
  echo
  [ $rc -ne 0 ] && FAILED+=("$*")
}

{
  echo "Çalıştırma zamanı: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Python: $(python --version 2>&1)"
  echo

  source .venv/bin/activate
  run ruff check .
  run pytest
  run python -m stockforecast features list
  run python -m stockforecast features build --tickers AAPL
  run python -m stockforecast features show AAPL --last 5
  run python -m stockforecast features coverage --tickers AAPL
  run python -m stockforecast features explain AAPL --date 2025-06-27 --feature dcf_log_ratio
  run python -m stockforecast features explain AAPL --date 2025-06-27 --feature rev_ttm_growth_yoy
  run python -m stockforecast features leak-check AAPL --date 2025-06-27
  run python -m stockforecast features check-splits AAPL

  echo "=================================================="
  if [ ${#FAILED[@]} -eq 0 ]; then
    echo "ÖZET: Tüm komutlar başarılı."
  else
    echo "ÖZET: ${#FAILED[@]} komut hata verdi:"
    printf '  - %s\n' "${FAILED[@]}"
  fi
} 2>&1 | tee "$OUT"

echo
echo "Çıktı dosyaya yazıldı: $OUT"
