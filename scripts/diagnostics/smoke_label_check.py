import numpy as np
from aistocks import config
from aistocks.e01 import ic_by_session
z = np.load(config.ROOT / "data/processed/E02_smoke_oos_scores.npz")
s, a, y = z["s"], z["a"], z["label_1"]
smoke_lab = y[np.random.default_rng(12345).permutation(len(s))]   # exactly as run() draws it
rows = np.isfinite(z["score_canary_ridge_1"])
for m in ["reversal_1d", "reversal_5d", "ridge", "hgb"]: rows &= np.isfinite(z[f"score_{m}_1"])
ok = rows & np.isfinite(smoke_lab)
def mic(sc): return np.nanmean(ic_by_session(sc[ok], smoke_lab[ok], s[ok], a[ok], s[ok], 30)[1])
print("reproduced:", {k: round(mic(z[f'score_{k}_1']), 4) for k in ("canary_ridge", "canary_hgb", "shift_control")})
rng = np.random.default_rng(7)
noise = np.array([mic(rng.normal(size=len(s))) for _ in range(300)])
print(f"pure-noise scores vs the smoke label vector: mean IC {noise.mean():+.4f}, sd {noise.std():.4f}, frac <= -0.0165: {(noise <= -0.0165).mean():.3f}")
# per-asset structure of the smoke labels: if permuted labels carry asset-specific level (e.g. volatility), any
# score correlated with asset volatility ranks would correlate with them
lab_sd = np.array([np.nanstd(smoke_lab[ok & (a == j)]) for j in range(30)])
print("sd of smoke labels by asset (should be ~equal):", np.round(lab_sd.min(), 4), np.round(lab_sd.max(), 4))
