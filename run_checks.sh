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
  python -m stockforecast refresh --dry-run
  python -m stockforecast refresh --predict AAPL,NVDA,XOM
  python -m stockforecast refresh --skip-fetch --no-train
  python -m stockforecast models list
  python -m stockforecast models prune --keep 3
  bash scripts/install_weekly_refresh.sh --dry-run
  git log --oneline -3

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
