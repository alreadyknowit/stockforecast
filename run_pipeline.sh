#!/usr/bin/env bash
# Full pipeline: fetch -> features -> dataset -> training -> evaluation.
# Usage (from the project root):  bash run_pipeline.sh [log_file]
# Stops at the first failing step, because every later step depends on the earlier ones.
# Steps that only fetch what is missing are safe to re-run after an interruption.

cd "$(dirname "$0")" || exit 1
OUT="${1:-pipeline_log_$(date +%Y%m%d_%H%M%S).txt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
SF="python -m stockforecast"

run() {
  echo "=================================================="
  echo "\$ $*   [$(date '+%H:%M:%S')]"
  echo "--------------------------------------------------"
  "$@"
  local rc=$?
  echo "[exit code: $rc]"
  echo
  if [ $rc -ne 0 ]; then
    echo "ÖZET: DURDU. Hata veren adım: $*"
    exit $rc
  fi
}

{
  echo "Çalıştırma zamanı: $(date '+%Y-%m-%d %H:%M:%S')"
  N=$(grep -c "^- ticker:" configs/tickers.yaml)
  echo "configs/tickers.yaml: $N hisse"
  if [ "$N" -lt 20 ]; then
    echo "UYARI: 20'den az hisse var. Kesitsel sonuçlar anlamsız olur."
    echo "Önerilen liste için: cp configs/tickers_proposed.yaml configs/tickers.yaml"
  fi
  echo

  # 0. Hisse listesi kontrolü (Prompt 12c uygulandıysa)
  if $SF universe check --help >/dev/null 2>&1; then
    run $SF universe check
  else
    echo "universe check henüz yok (Prompt 12c uygulanmamış), atlandı."
  fi

  # 1. Veri (eksik olanlar çekilir; yarıda kalırsa tekrar çalıştırmak güvenli)
  run $SF fetch prices
  run $SF fetch edgar
  run $SF fetch macro
  run $SF fetch fed
  run $SF fetch news
  run $SF report coverage --status ERROR

  # 2. Özellikler
  run $SF features score-news
  run $SF features build
  run $SF features build-xs

  # 3. Veri seti
  run $SF dataset build
  run $SF dataset summary
  run $SF dataset leak-check

  # 4. Eğitim
  run $SF train modules --all
  run $SF report modules
  run $SF train combine
  run $SF report combined
  run $SF train final
  run $SF models show latest

  # 5. Değerlendirme (Prompt 14 uygulandıysa)
  if $SF report eval --help >/dev/null 2>&1; then
    run $SF report eval --model latest
  else
    echo "report eval henüz yok (Prompt 14 uygulanmamış), atlandı."
  fi

  echo "=================================================="
  echo "ÖZET: Tüm adımlar başarılı."
} 2>&1 | tee "$OUT"
echo
echo "Çıktı dosyaya yazıldı: $OUT"
