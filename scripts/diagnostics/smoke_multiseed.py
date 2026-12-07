"""False-alarm rates of the E02 validity checks under the smoke null (labels AND portfolio returns permuted).
Runs run_e02.run(smoke=True) for many seeds on development data. Reveals nothing about real signal.

  .venv/bin/python scripts/diagnostics/smoke_multiseed.py N_SEEDS
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_e02 as R
from aistocks import config
from aistocks.dataset import load_events
from aistocks.e02 import build_daily_design

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
b = R.load_dev_daily(); D = build_daily_design(b, load_events())
rows = []
for seed in range(n):
    out, _, _ = R.run(b, D, smoke=True, seed=1000 + seed)
    res = {(r["model"], r["horizon"]): r for r in out["results"]}
    rows.append({"seed": 1000 + seed, **{f"{k}_ic": res[(k, 1)]["ic_mean"] for k in ("canary_ridge", "canary_hgb", "shift_control", "reversal_1d")},
                 **{k: v for k, v in out["validity"].items()},
                 "min_p_holm": min(r["p_holm"] for r in out["results"] if r["p_holm"] is not None)})
    print(rows[-1], flush=True)
path = config.ROOT / "docs/experiments/E02_smoke_multiseed.json"
path.write_text(json.dumps(rows, indent=2, default=float))
ic = np.array([[r[f"{k}_ic"] for k in ("canary_ridge", "canary_hgb", "shift_control", "reversal_1d")] for r in rows])
print("fail rate canary_ridge", np.mean([not r["canary_ridge_ci_includes_0"] for r in rows]),
      "canary_hgb", np.mean([not r["canary_hgb_ci_includes_0"] for r in rows]),
      "run invalid", np.mean([not r["run_valid"] for r in rows]),
      "any primary Holm<0.05", np.mean([r["min_p_holm"] < 0.05 for r in rows]))
print("IC sd across seeds (ridge, hgb, shift, rev1d):", np.round(ic.std(0), 4))
print("corr across seeds:\n", np.round(np.corrcoef(ic.T), 2))
print("wrote", path)
