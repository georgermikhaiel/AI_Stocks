"""Null distribution of the smoke canaries' mean IC: fixed smoke canary scores vs fresh global label permutations.
Uses only permuted labels; reveals nothing about real signal."""
import numpy as np, sys
sys.path.insert(0, "scripts"); import run_e02 as R
from aistocks import config
from aistocks.e01 import ic_by_session
z = np.load(config.ROOT / "data/processed/E02_smoke_oos_scores.npz")
s, a, y = z["s"], z["a"], z["label_1"]
models = ["reversal_1d", "reversal_5d", "ridge", "hgb"]
oos = np.isfinite(z["score_canary_ridge_1"])
rows = oos.copy()
for m in models: rows &= np.isfinite(z[f"score_{m}_1"])
rng = np.random.default_rng(2026)
def mean_ic(sc, lab):
    ok = rows & np.isfinite(lab)
    return np.nanmean(ic_by_session(sc[ok], lab[ok], s[ok], a[ok], s[ok], 30)[1])
null = {k: [] for k in ("canary_ridge", "canary_hgb", "shift_control")}
for i in range(500):
    lab = y[rng.permutation(len(y))]
    for k in null: null[k].append(mean_ic(z[f"score_{k}_1"], lab))
obs = {"canary_ridge": -0.0165, "canary_hgb": -0.0174, "shift_control": -0.0177}
for k, v in null.items():
    v = np.array(v); print(f"{k:13} null sd={v.std():.4f}  P(mean IC <= {obs[k]}) = {(v <= obs[k]).mean():.3f}  two-sided {(np.abs(v) >= abs(obs[k])).mean():.3f}")
c = np.corrcoef([null[k] for k in null]); print("correlation of the three ICs across permutations:\n", np.round(c, 2))
