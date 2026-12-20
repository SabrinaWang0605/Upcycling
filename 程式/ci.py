"""Randomization-inference confidence intervals (test inversion) for the relief-exposure effect,
and a simple decomposition of the post-exit rise into common vs industry-specific parts."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR)
lab = lambda t: f"{t.year}H{1 if t.month <= 6 else 2}"
post = ["2022H2", "2023H1", "2023H2", "2024H1", "2024H2", "2025H1"]
def dpost(M):
    H = M.loc[:P("2025-06")].groupby([lab(t) for t in M.loc[:P("2025-06")].index]).mean()
    return (H.loc[post].mean() - H.loc["2021H1"]).reindex(IND).values, H.loc["2021H1"].reindex(IND).values
y_pr, base_pr = dpost(Y); y_pp, base_pp = dpost(DR)
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)
PM = perms(9)

def slope(zv, y):
    zc = zv - zv.mean(); return zc @ (y - y.mean()) / (zc @ zc)
def ci(y, zv, grid, ctrl=None):
    keep = []
    if ctrl is None:
        zc = zv - zv.mean(); Zp = zv[PM] - zv[PM].mean(1, keepdims=True)
        for tau in grid:
            yt = y - tau * zv
            b = zc @ (yt - yt.mean()) / (zc @ zc)
            bp = Zp @ (yt - yt.mean()) / (zc @ zc)
            if np.mean(np.abs(bp) >= abs(b) - 1e-12) > 0.05: keep.append(tau)
    else:
        C = np.column_stack([np.ones(9), ctrl]); M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ zv
        for tau in grid:
            e = M @ (y - tau * zv)
            b = zr @ e / (zr @ zr); bp = zr[PM] @ e / (zr @ zr)
            if np.mean(np.abs(bp) >= abs(b) - 1e-12) > 0.05: keep.append(tau)
    return (min(keep), max(keep)) if keep else (np.nan, np.nan)

pr("## Relief exposure effect per 1 SD of E1 on post-exit change (2022H2-2025H1 minus 2021H1), 95% RI CI")
g_pr = np.linspace(-0.3, 0.3, 1201); g_pp = np.linspace(-0.6, 0.6, 1201)
for nm, y, g, base in [("probit", y_pr, g_pr, base_pr), ("pp", y_pp, g_pp, base_pr)]:
    lo, hi = ci(y, z, g); pr(f"  [{nm:6s}] slope={slope(z, y):+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]   mean change={y.mean():.3f}")
    C = np.column_stack([np.ones(9), base]); M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z
    lo, hi = ci(y, z, g, ctrl=base); pr(f"  [{nm:6s}|+baseDR] slope={zr @ (M @ y) / (zr @ zr):+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]")

pr("\n## Decomposition of the post-exit change (probit) across the 9 industries")
m = y_pr.mean(); v = y_pr.var()
pr(f"  common (mean) = {m:.3f}; industry-specific sd = {np.sqrt(v):.3f}")
pr(f"  share of sum of squared changes due to common part = {m**2 / (m**2 + v):.3f}")
b = slope(z, y_pr); fit = b * z
pr(f"  share of industry-specific variance explained by E1 (R2) = {np.corrcoef(z, y_pr)[0,1]**2:.3f}")
pr(f"  E1 range in SD units: {z.min():+.2f} .. {z.max():+.2f}; implied max-min effect at CI bounds:")
lo, hi = ci(y_pr, z, g_pr)
for t in (lo, hi):
    pr(f"    tau={t:+.3f}: (max-min) effect = {t * (z.max() - z.min()):+.3f} probit vs common {m:.3f}")
