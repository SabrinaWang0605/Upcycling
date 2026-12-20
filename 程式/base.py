"""Sensitivity of the relief-exposure estimate to (a) the baseline window and (b) the risk control:
in-relief default rates vs pre-COVID (2017-2019) financial fundamentals from JCIC OpenData."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 200)
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR)
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)
PM = perms(9)

def ci_slope(y, ctrl=None, grid=None):
    """slope of y on z (optionally partialling out ctrl), Freedman-Lane RI p and 95% CI by test inversion"""
    C = np.ones((9, 1)) if ctrl is None else np.column_stack([np.ones(9), ctrl])
    M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr
    b = zr @ (M @ y) / den
    def pval(tau):
        e = M @ (y - tau * z); bo = zr @ e / den; bp = zr[PM] @ e / den
        return np.mean(np.abs(bp) >= abs(bo) - 1e-12)
    keep = [t for t in grid if pval(t) > 0.05]
    return b, pval(0.0), (min(keep), max(keep)) if keep else (np.nan, np.nan)

# ---------------------------------------------------------------- pre-COVID fundamentals
def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))   # annual files switch grouping in 2019
    df = df.assign(ind=m).dropna(subset=["ind"])
    return df.groupby(["年", "ind"])[col].sum().unstack()[IND]
A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
lev = (D / A).loc[2017:2019].mean(); roa = (NI / A).loc[2017:2019].mean(); roa_sd = (NI / A).loc[2012:2019].std()
dd = (1 - lev) / roa_sd            # crude distance-to-default proxy: equity cushion / profit volatility
pre = pd.DataFrame({"E1": E1, "lev17-19": lev, "ROA17-19": roa, "sdROA12-19": roa_sd, "DDproxy": dd,
                    "DR_2021H1": DR.loc[P("2021-01"):P("2021-06")].mean()}).reindex(IND)
pr("## 1. Pre-COVID fundamentals by industry (JCIC OpenData, firms with financial statements)")
pr(pre.rename(index=SHORT).round(4).to_string())
pr("years available: " + ", ".join(map(str, A.index)))
pr("\ncorrelations (exact RI p):")
for c in ["lev17-19", "ROA17-19", "sdROA12-19", "DDproxy"]:
    r1, p1 = ri_corr(pre[c].values, pre["DR_2021H1"].values, PM)
    r2, p2 = ri_corr(pre[c].values, pre["E1"].values, PM)
    pr(f"  {c:11s} vs DR_2021H1: r={r1:+.3f} (p={p1:.3f})   vs E1: r={r2:+.3f} (p={p2:.3f})")
r, p = ri_corr(pre["E1"].values, pre["DR_2021H1"].values, PM); pr(f"  E1 vs DR_2021H1: r={r:+.3f} (p={p:.3f})")

# ---------------------------------------------------------------- baseline windows
post = Y.loc[P("2022-07"):P("2025-06")].mean().reindex(IND).values
post_pp = DR.loc[P("2022-07"):P("2025-06")].mean().reindex(IND).values
bases = {"2021/1 only": ("2021-01", "2021-01"), "2021/1-3": ("2021-01", "2021-03"),
         "2021H1": ("2021-01", "2021-06"), "2021 full year": ("2021-01", "2021-12")}
g_pr = np.linspace(-0.3, 0.3, 601); g_pp = np.linspace(-0.8, 0.8, 801)
pr("\n## 2. Effect of 1 SD relief exposure on post-exit change (post = cohorts 2022/7-2025/6); slope, p, 95% CI")
for scale, YY, P_, g in [("probit", Y, post, g_pr), ("pp", DR, post_pp, g_pp)]:
    for bn, (a, b_) in bases.items():
        base = YY.loc[P(a):P(b_)].mean().reindex(IND).values
        y = P_ - base
        b0, p0, c0 = ci_slope(y, None, g)
        base_pr = Y.loc[P(a):P(b_)].mean().reindex(IND).values
        b1, p1, c1 = ci_slope(y, base_pr, g)
        pr(f"  [{scale:6s}] base {bn:15s} no control: {b0:+.3f} p={p0:.2f} CI=[{c0[0]:+.3f},{c0[1]:+.3f}]   "
           f"+same-window DR: {b1:+.3f} p={p1:.2f} CI=[{c1[0]:+.3f},{c1[1]:+.3f}]")

pr("\n## 3. Base 2021H1 outcome, controlling for pre-COVID fundamentals instead of 2021H1 DR")
for scale, YY, P_, g in [("probit", Y, post, g_pr), ("pp", DR, post_pp, g_pp)]:
    y = P_ - YY.loc[P("2021-01"):P("2021-06")].mean().reindex(IND).values
    for c in ["lev17-19", "ROA17-19", "sdROA12-19", "DDproxy"]:
        b1, p1, c1 = ci_slope(y, pre[c].values, g)
        pr(f"  [{scale:6s}] + {c:11s}: {b1:+.3f} p={p1:.2f} CI=[{c1[0]:+.3f},{c1[1]:+.3f}]")
