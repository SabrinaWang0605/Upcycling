"""Main relief spec controlling for each industry's pre-COVID dissolution trend (2012-2017, before the 2018-19 cleanup)."""
import sys, pathlib, runpy, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
# re-use the registry construction from pretrend.py without re-running its tests
src = open(pathlib.Path(__file__).parent / "pretrend.py", encoding="utf-8").read().split("# ---------------------------------------------------------------- fundamentals")[0]
ns = {"__file__": str(pathlib.Path(__file__).parent / "pretrend.py")}
sys.argv = [sys.argv[0], str(ROOT), "nul"]
exec(src, ns)
diss = ns["diss"]
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR); PM = perms(9)
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)
to9 = ["01", "02", "03", "04", "0506", "0506", "07", "08", "09"]
def trend(panel, a, b):
    yrs = np.arange(a, b + 1, dtype=float); Yl = panel.loc[a:b].values
    return pd.Series(((yrs - yrs.mean()) @ (Yl - Yl.mean(0))) / ((yrs - yrs.mean()) @ (yrs - yrs.mean())), index=panel.columns)
for nm, panel in [("level", diss), ("log", np.log(diss))]:
    for a, b in [(2012, 2017), (2012, 2019)]:
        c = trend(panel, a, b)[to9].values
        C = np.column_stack([np.ones(9), c]); M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr
        def pv(tau):
            e = M @ (y - tau * z); bo = zr @ e / den; return np.mean(np.abs(zr[PM] @ e / den) >= abs(bo) - 1e-12)
        keep = [t for t in np.linspace(-0.2, 0.2, 401) if pv(t) > 0.05]
        pr(f"control = {nm} dissolution trend {a}-{b}: effect={zr @ (M @ y) / den:+.3f} p={pv(0):.2f} "
           f"CI=[{min(keep):+.3f},{max(keep):+.3f}]  corr(trend, E1)={np.corrcoef(c, z)[0,1]:+.2f}  corr(trend, outcome)={np.corrcoef(c, y)[0,1]:+.2f}")
