#!/bin/bash
# usage: bash fetch.sh RAW_DIR TOOLS_DIR PYTHON
set -u
R=$1; T=$2; PY=$3
CUTOFF=1783656000   # 2026-07-10 00:00 America/New_York = first holdout session; Yahoo period2 is exclusive
P1=1672531200       # 2023-01-01 UTC
UA="Mozilla/5.0 (research script)"
ETFS="SPY QQQ IWM DIA EEM XLF XLK XLE XLV XLI XLP XLY XLU XLB XLRE"
STKS="AAPL MSFT AMZN GOOG META NVDA TSLA JPM BAC WMT COST UNH JNJ XOM CVX"
for s in $ETFS $STKS; do
  ac=stocks; case " $ETFS " in *" $s "*) ac=etf;; esac
  code=$(curl -s -m 30 -A "$UA" -o "$R/tmp/y_$s.json" -w "%{http_code}" \
    "https://query1.finance.yahoo.com/v8/finance/chart/$s?period1=$P1&period2=$CUTOFF&interval=1d&events=div%7Csplit") || code="curl_err_$?"
  (cd "$T" && "$PY" -I validate.py yahoo "$s" "$code" "$R/tmp/y_$s.json" "$R/yahoo_events" "$CUTOFF")
  rm -f "$R/tmp/y_$s.json"   # raw response contains price bars: never kept
  code=$(curl -s -m 30 -A "$UA" -o "$R/tmp/n_$s.json" -w "%{http_code}" \
    "https://api.nasdaq.com/api/quote/$s/dividends?assetclass=$ac") || code="curl_err_$?"
  (cd "$T" && "$PY" -I validate.py nasdaq "$s" "$code" "$R/tmp/n_$s.json" "$R/nasdaq_events" "$CUTOFF")
  rm -f "$R/tmp/n_$s.json"
  sleep 1
done
date -u +%FT%TZ > "$R/fetched_at.txt"
