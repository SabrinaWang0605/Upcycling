"""Main relief spec with controls measured before 2019 (avoids the 2019 jump in retail/services leverage)."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR); PM = perms(9)
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)
def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]
A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
LEV, ROA = D / A, NI / A
dr21 = DR.loc[P("2021-01"):P("2021-06")].mean().reindex(IND).values
for nm, X in [("leverage", LEV), ("ROA", ROA)]:
    for a, b in [(2015, 2018), (2016, 2018), (2017, 2019)]:
        c = X.loc[a:b].mean().values
        C = np.column_stack([np.ones(9), c]); M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr
        def pv(tau):
            e = M @ (y - tau * z); bo = zr @ e / den; return np.mean(np.abs(zr[PM] @ e / den) >= abs(bo) - 1e-12)
        keep = [t for t in np.linspace(-0.2, 0.2, 401) if pv(t) > 0.05]
        pr(f"{nm:8s} {a}-{b}: effect={zr @ (M @ y) / den:+.3f} p={pv(0):.2f} CI=[{min(keep):+.3f},{max(keep):+.3f}]  "
           f"corr(ctrl, DR2021H1)={np.corrcoef(c, dr21)[0,1]:+.2f}")
        if (nm, a) == ("leverage", 2016):
            main = (zr @ (M @ y) / den, max(keep))

# shares use the same formula as the report: 9 * effect^2 over the total (or industry-specific) sum of squares
tss, iss = y @ y, ((y - y.mean()) ** 2).sum()
pr(f"\n## Main spec (leverage 2016-2018) as shares: point {9 * main[0]**2 / tss * 100:.2f}% / CI upper "
   f"{9 * main[1]**2 / tss * 100:.2f}% of total SS; point {9 * main[0]**2 / iss * 100:.1f}% / CI upper "
   f"{9 * main[1]**2 / iss * 100:.1f}% of industry-specific SS")

# rate channel: if the 2022 rate hikes drove the rise, more leveraged industries should have risen more
pr("\n## Rate channel: corr(post-exit probit rise, pre-pandemic leverage), exact RI over 9! permutations")
for a, b in [(2015, 2018), (2016, 2018), (2017, 2019)]:
    r, p = ri_corr(LEV.loc[a:b].mean().values, y, PM)
    pr(f"  leverage {a}-{b}: r={r:+.2f} p={p:.2f}")
