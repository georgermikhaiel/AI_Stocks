"""Validate one downloaded response and keep only corporate-action events.
usage: validate.py SOURCE SYMBOL HTTP_CODE RAW_PATH OUT_DIR CUTOFF_EPOCH
Prints one status line: SYMBOL SOURCE STATUS detail. Never writes price bars."""
import datetime as dt, json, os, sys
src, sym, code, raw, out_dir, cutoff = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
def done(status, detail="", payload=None):
    if payload is not None:
        with open(os.path.join(out_dir, f"{sym}.json"), "w") as f: json.dump(payload, f, indent=1, sort_keys=True)
    print(f"{sym:5} {src:6} {status:15} {detail}")
    sys.exit(0)
if code != "200": done("FAILED_HTTP", f"http={code}")
try: j = json.load(open(raw))
except Exception as e: done("FAILED_JSON", type(e).__name__)
if src == "yahoo":
    ch = j.get("chart") or {}
    if ch.get("error"): done("FAILED_API", str(ch["error"])[:80])
    res = (ch.get("result") or [None])[0]
    if not res: done("FAILED_API", "no result")
    ts = res.get("timestamp") or []
    if not ts: done("FAILED_EMPTY", "no bars at all (symbol or range problem)")
    late = [t for t in ts if t >= cutoff]
    if late: done("REJECT_HOLDOUT", f"{len(late)} bars >= cutoff; nothing kept")
    ev = res.get("events") or {}
    divs = sorted(({"ex_date": dt.datetime.fromtimestamp(v["date"], dt.timezone.utc).astimezone(
                    dt.timezone(dt.timedelta(hours=-5))).date().isoformat(), "amount": v["amount"]} for v in (ev.get("dividends") or {}).values()), key=lambda r: r["ex_date"])
    spl = sorted(({"ex_date": dt.datetime.fromtimestamp(v["date"], dt.timezone.utc).astimezone(
                   dt.timezone(dt.timedelta(hours=-5))).date().isoformat(), "num": v["numerator"], "den": v["denominator"]} for v in (ev.get("splits") or {}).values()), key=lambda r: r["ex_date"])
    first = dt.datetime.fromtimestamp(min(ts), dt.timezone.utc).date().isoformat()
    last = dt.datetime.fromtimestamp(max(ts), dt.timezone.utc).date().isoformat()
    meta = {"symbol": res["meta"].get("symbol"), "currency": res["meta"].get("currency"), "n_bars_seen": len(ts),
            "first_bar": first, "last_bar": last, "dividends": divs, "splits": spl}
    if meta["symbol"] != sym: done("FAILED_API", f"symbol mismatch {meta['symbol']}")
    done("OK_EVENTS" if (divs or spl) else "OK_NO_EVENTS", f"divs={len(divs)} splits={len(spl)} bars {first}..{last}", meta)
else:  # nasdaq: no price bars in this endpoint
    msg = j.get("message") or ""
    rows = (((j.get("data") or {}).get("dividends") or {}).get("rows")) if j.get("data") else None
    if rows:
        keep = [{k: r.get(k) for k in ("exOrEffDate", "type", "amount", "declarationDate", "recordDate", "paymentDate")} for r in rows]
        done("OK_EVENTS", f"rows={len(rows)}", {"symbol": sym, "rows": keep})
    if "Non-Nasdaq" in msg: done("UNSUPPORTED", "endpoint covers Nasdaq-listed symbols only")
    if "not available" in msg.lower(): done("OK_NO_HISTORY", f"'{msg[:60]}' (consistent with a non-payer; needs a second source)")
    done("FAILED_API", f"no rows, message={msg[:60]!r}")
