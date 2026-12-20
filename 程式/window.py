"""Sensitivity of the relief-exposure estimate to the exposure window and to the years used for
pre-COVID financial controls. Outcome: probit DR, cohorts 2022/7-2025/6 minus 2021H1."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
d = load(ROOT); N, DR = d["N"], d["DR"]; Y = probit(DR)
PM = perms(9)
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
y_pp = (DR.loc[P("2022-07"):P("2025-06")].mean() - DR.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
dr21 = DR.loc[P("2021-01"):P("2021-06")].mean().reindex(IND).values

def ci_slope(zraw, yv, ctrl, grid):
    z = (zraw - zraw.mean()) / zraw.std(ddof=0)
    C = np.ones((9, 1)) if ctrl is None else np.column_stack([np.ones(9), ctrl])
    M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr
    def pval(tau):
        e = M @ (yv - tau * z); bo = zr @ e / den; bp = zr[PM] @ e / den
        return np.mean(np.abs(bp) >= abs(bo) - 1e-12)
    keep = [t for t in grid if pval(t) > 0.05]
    return zr @ (M @ yv) / den, pval(0.0), (min(keep), max(keep))

def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    # annual files switch to the new grouping already in 2019; names never collide, so map by name
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]
A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
LEV, ROA = D / A, NI / A

def E(end, pre_start="2017-12"):
    m = (P(end) - P("2019-12")).n; mp = (P("2019-12") - P(pre_start)).n
    return (np.log(N.loc[P(end)] / N.loc[P("2019-12")]) - m / mp * np.log(N.loc[P("2019-12")] / N.loc[P(pre_start)])).reindex(IND).values

g = np.linspace(-0.3, 0.3, 601); gpp = np.linspace(-0.8, 0.8, 801)
pr("## 1. Exposure window (borrower growth from 2019/12 to END, minus scaled 2017/12-2019/12 trend)")
pr("   control = leverage 2017-19 avg; outcome probit / pp; slope per 1 SD, Freedman-Lane p, 95% CI")
lev = LEV.loc[2017:2019].mean().values
for end in ["2020-06", "2020-12", "2021-06", "2021-12", "2022-06"]:
    z = E(end)
    b, p, c = ci_slope(z, y, lev, g); bp_, pp_, cp_ = ci_slope(z, y_pp, lev, gpp)
    r21 = np.corrcoef(z, dr21)[0, 1]; rE = np.corrcoef(z, E("2021-12"))[0, 1]
    pr(f"  end {end}: probit {b:+.3f} p={p:.2f} CI=[{c[0]:+.3f},{c[1]:+.3f}] | pp {bp_:+.3f} p={pp_:.2f} "
       f"| corr with DR2021H1={r21:+.2f}, with main E1={rE:+.2f}")
pr("  pre-trend from 2016/12 instead of 2017/12 (end 2021-12):")
z = E("2021-12", "2016-12"); b, p, c = ci_slope(z, y, lev, g)
pr(f"    probit {b:+.3f} p={p:.2f} CI=[{c[0]:+.3f},{c[1]:+.3f}]")

pr("\n## 2. Years used for pre-COVID controls (exposure = main E1, end 2021-12)")
z = E("2021-12")
for nm, yrs in [("2019 only", (2019, 2019)), ("2017-19", (2017, 2019)), ("2015-19", (2015, 2019)), ("2012-19", (2012, 2019))]:
    for cn, X in [("leverage", LEV), ("ROA", ROA)]:
        ctrl = X.loc[yrs[0]:yrs[1]].mean().values
        b, p, c = ci_slope(z, y, ctrl, g)
        r = np.corrcoef(ctrl, dr21)[0, 1]
        pr(f"  {nm:9s} {cn:8s}: probit {b:+.3f} p={p:.2f} CI=[{c[0]:+.3f},{c[1]:+.3f}]  corr(ctrl, DR2021H1)={r:+.2f}")
pr("\n## 3. Why not 2020-2021 fundamentals: change in leverage / ROA 2019 -> 2021 by industry")
pr(pd.DataFrame({"lev2019": LEV.loc[2019], "lev2021": LEV.loc[2021], "ROA2019": ROA.loc[2019], "ROA2021": ROA.loc[2021],
                 "E1": E("2021-12")}, index=IND).rename(index=SHORT).round(3).to_string())
