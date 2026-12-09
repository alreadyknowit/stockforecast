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

  ruff check .
  pytest
  python -m stockforecast features list
  python -m stockforecast features events-show AAPL --since 2025-06-01
  python -m stockforecast features score-news --tickers AAPL
  python -m stockforecast features score-news --tickers AAPL
  python -m stockforecast features build --tickers AAPL
  python -m stockforecast features coverage --tickers AAPL
  python -m stockforecast features explain AAPL --date 2026-11-06 --feature earnings_reaction_abn
  python -m stockforecast features explain AAPL --date 2026-11-03T21:00:00Z --feature earnings_reaction_abn
  python -m stockforecast features explain AAPL --date 2026-06-26 --feature news_tone_4w
  python -m stockforecast features explain AAPL --date 2026-01-02 --feature news_tone_4w
  python -m stockforecast features leak-check AAPL --date 2026-06-26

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
