"""Write the E02 results document mechanically from the runner's JSON, against the frozen criteria.

Reporting only: no evaluation logic lives here, and nothing is recomputed. The validity gate comes first; if any control
fails, only the gate is written (per the pre-registration, nothing is interpreted).

  .venv/bin/python scripts/e02_report.py [RESULTS_JSON] [OUT_MD]
  defaults: docs/experiments/E02_results.json -> docs/experiments/E02_results.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("reversal_1d", "reversal_5d", "ridge", "hgb")
NOT_BLIND = ("reversal_1d", "reversal_5d")  # economics exposed in the first smoke run (pre-registration exposure record)
H1_ALPHA, BE_MIN_BP = 0.05, 5.0


def fmt_ci(lo, hi, scale=1.0, nd=4, suffix=""):
    return f"[{lo * scale:+.{nd}f}, {hi * scale:+.{nd}f}]{suffix}"


def build(d: dict, source: str) -> str:
    res = {(r["model"], int(r["horizon"])): r for r in d["results"]}
    v = d["validity"]
    L = ["# E02 — Results\n",
         f"Pre-registration: `E02_preregistration.md` (frozen at `a4bb468`). Source: `{source}`. "
         f"OOS sessions per horizon: {d['n_test_sessions']}. Development data only; holdout untouched.\n",
         "## 1. Validity gate (H = 1)\n", "| Control | Requirement | Result | Pass |", "|---|---|---|---|"]
    cr, ch, pc, sc, r1 = (res[(k, 1)] for k in ("canary_ridge", "canary_hgb", "positive_control", "shift_control", "reversal_1d"))
    L.append(f"| Canary ridge | CI includes 0 | {cr['ic_mean']:+.4f} {fmt_ci(cr['ic_lo'], cr['ic_hi'])} | {v['canary_ridge_ci_includes_0']} |")
    L.append(f"| Canary hgb | CI includes 0 | {ch['ic_mean']:+.4f} {fmt_ci(ch['ic_lo'], ch['ic_hi'])} | {v['canary_hgb_ci_includes_0']} |")
    L.append(f"| Positive control | IC > 0.2 | {pc['ic_mean']:+.4f} | {v['positive_control_ic_gt_min']} |")
    L.append(f"| Shift control | \\|IC − reversal_1d IC\\| > 0.05 | {sc['ic_mean']:+.4f} vs {r1['ic_mean']:+.4f} | {v['shift_control_changes_ic']} |")
    if not v["run_valid"]:
        L.append("\n**The run is INVALID.** Per the pre-registration nothing below the gate is interpreted; fix and re-run "
                 "under the same pre-registration.")
        return "\n".join(L) + "\n"
    L.append("\nAll controls pass: **the run is valid.**\n")

    L += ["## 2. Primary test: mean per-session rank IC (Holm over 8)\n",
          "| Model | H | IC | 95% CI | p | p (Holm) | Pass H1 | Rows |", "|---|---|---|---|---|---|---|---|"]
    passing = []
    for m in MODELS:
        for H in (1, 5):
            r = res[(m, H)]
            ok = r["p_holm"] < H1_ALPHA
            passing += [(m, H)] if ok else []
            L.append(f"| {m} | {H} | {r['ic_mean']:+.4f} | {fmt_ci(r['ic_lo'], r['ic_hi'])} | {r['p']:.4f} | {r['p_holm']:.4f} | "
                     f"{'**yes**' if ok else 'no'} | {r['n_rows']} |")
    L.append("\nHolm floor = 8 × 1/2000 = 0.004. The two reversal rules are one family of evidence.\n")

    L += ["## 3. Economics: dollar-neutral tercile portfolio (open to open, dividends as entitled cash)\n",
          "Economic results for `reversal_1d` and `reversal_5d` are **exploratory, not confirmatory**: their break-evens were seen "
          "in the first smoke run (see the pre-registration's exposure record). They cannot by themselves meet the economic "
          "criterion.\n",
          "| Model | H | Break-even 1-way (bp) [95% CI] | Turnover/day | Sharpe 0 bp | Sharpe 2.5 bp | Ann. net @2.5 bp (arith.) [95% CI] | Missing |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for H in (1, 5):
            r = res[(m, H)]
            lo, hi = r["breakeven_ci_bp"]
            c = r["ann_ret_2.5bp_ci"]
            tag = " (exploratory)" if m in NOT_BLIND else ""
            L.append(f"| {m}{tag} | {H} | {r['breakeven_oneway_bp']:.2f} [{lo:.2f}, {hi:.2f}] | {r['turnover_per_day']:.3f} | "
                     f"{r['sharpe_0bp']:+.2f} | {r['sharpe_2.5bp']:+.2f} | {r['ann_ret_2.5bp_arith'] * 100:+.1f}% "
                     f"[{c[0] * 100:+.1f}%, {c[1] * 100:+.1f}%] | {r['missing_period_returns']} |")

    econ = [(m, H) for (m, H) in passing
            if res[(m, H)]["breakeven_oneway_bp"] >= BE_MIN_BP and res[(m, H)]["ann_ret_2.5bp_ci"][0] > 0]
    hind = {(h["model"], int(h["horizon"])): h for h in d["hindsight_check"]}
    econ_ok = [k for k in econ if k in hind and hind[k]["ann_ret_2.5bp_arith"] > 0]
    paired = d["paired"]
    learned_ok = [p for p in paired if p["ci_lo"] > 0]

    L += ["\n## 4. Learned model vs the better rule (paired, same rows)\n",
          "| H | Learned | Baseline | Mean IC difference [95% CI] | p |", "|---|---|---|---|---|"]
    for p in paired:
        L.append(f"| {p['horizon']} | {p['learned']} | {p['baseline']} | {p['mean_diff']:+.4f} {fmt_ci(p['ci_lo'], p['ci_hi'])} | {p['p']:.4f} |")
    if hind:
        L += ["\n## 5. Hindsight check (NVDA, GOOG, META excluded)\n", "| Model | H | Ann. net @2.5 bp (arith.) | Break-even (bp) |", "|---|---|---|---|"]
        for (m, H), h in hind.items():
            L.append(f"| {m} | {H} | {h['ann_ret_2.5bp_arith'] * 100:+.1f}% | {h['breakeven_oneway_bp']:.2f} |")

    L += ["\n## 6. Comparison with the frozen success criteria\n", "| Criterion | Outcome |", "|---|---|"]
    L.append(f"| Signal exists (any Holm p < 0.05) | {'**Met**: ' + ', '.join(f'{m} H={H}' for m, H in passing) if passing else '**Not met**'} |")
    econ_txt = ("**Met**: " + ", ".join(f"{m} H={H}" + (" (exploratory)" if m in NOT_BLIND else "") for m, H in econ_ok)) if econ_ok else "**Not met**"
    L.append(f"| Economically interesting (H1 pass, break-even ≥ 5 bp, net CI @2.5 bp > 0, hindsight check positive) | {econ_txt} |")
    learned_txt = ("**Met**: " + ", ".join(f"{p['learned']} H={p['horizon']}" for p in learned_ok)) if learned_ok else "**Not met**"
    L.append(f"| Learned model adds value (paired CI > 0) | {learned_txt} |")

    if econ_ok and all(m in NOT_BLIND for m, _ in econ_ok):
        rec = ("Economic criterion met only by the exploratory reversal rules (economics not blind). This is not confirmatory "
               "evidence; the decision on broader data is the project owner's.")
    elif econ_ok:
        rec = "Economic criterion met and hindsight check passed: ask for a quote for broader daily data. The holdout stays locked."
    elif passing:
        rec = ("Signal exists, economic criterion fails: close daily direction research on this universe. Broader data is "
               "justified only if a break-even CI upper bound reaches 2.5 bp: " +
               (", ".join(f"{m} H={H} ({res[(m, H)]['breakeven_ci_bp'][1]:.2f} bp)" for m, H in passing
                          if res[(m, H)]["breakeven_ci_bp"][1] >= 2.5) or "none") + ".")
    else:
        rec = ("No signal: inconclusive for IC below ~0.03. Close direction research on these 30 assets. Buying broader data "
               "is a judgment call this result neither supports nor rules out.")
    L += [f"\n**Decision mapping (pre-registered):** {rec}\n"]
    return "\n".join(L) + "\n"


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/experiments/E02_results.json"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/experiments/E02_results.md"
    dst.write_text(build(json.loads(src.read_text()), src.name))
    print("wrote", dst)


if __name__ == "__main__":
    main()
