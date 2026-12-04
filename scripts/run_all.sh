#!/usr/bin/env bash
# Reproduce every table and figure from the public data.
# Usage: bash scripts/run_all.sh   (set PYTHON to choose the interpreter; set OPENALEX_API_KEY to rerun the
# literature search in stage 00, which is skipped otherwise)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

stage() { echo; echo "=== $1"; shift; "$@"; }

if [ -n "${OPENALEX_API_KEY:-}" ]; then
  stage "00 literature search (OpenAlex)" "$PY" scripts/00_novelty_search.py
else
  echo "=== 00 literature search skipped (OPENALEX_API_KEY not set)"
fi
stage "01 download the IIMA releases and check their checksums" "$PY" scripts/01_fetch_iima.py
stage "02 verify the IIMA data" "$PY" scripts/02_verify_iima.py
stage "03 download India VIX and the Nifty total-return indices" "$PY" scripts/03_fetch_market.py
stage "04 estimate momentum-leg turnover" "$PY" scripts/04_turnover.py   || echo "    turnover estimate skipped (data service unavailable); configs/default.yaml pins the value used"
stage "05 download NSE derivatives and cash bhavcopies, symbol changes and corporate actions" "$PY" scripts/05_fetch_nse.py
stage "06 stock-level panels, price-adjustment factors and the stock tiers" "$PY" scripts/06_build_nse_panel.py
stage "07 forecasts, strategies and evaluation for every tier" "$PY" scripts/07_run_study.py
stage "08 original-form replication" "$PY" scripts/08_replication.py
stage "09 crash anatomy and India VIX" "$PY" scripts/09_crash_vix.py
stage "09b cash spreads from one-minute bars (licensed; skipped without KITE_1M_DIR)" "$PY" scripts/09b_cash_intraday_spreads.py
stage "09c futures spreads from one-minute bars (licensed; skipped without the Breeze bars)" "$PY" scripts/09c_futures_intraday_spreads.py
stage "10 robustness checks" "$PY" scripts/10_robustness.py
stage "11 check the adjusted stock returns against Yahoo Finance" "$PY" scripts/11_external_check.py
stage "12 further inference from the saved returns" "$PY" scripts/12_inference_extra.py
stage "12b reliability of the Sharpe-ratio tests" "$PY" scripts/12b_test_power.py
stage "13 tables and figures" "$PY" scripts/13_tables_figures.py

echo
echo "Done. Tables are in paper/tables, figures in paper/figures, numbers in results/."
