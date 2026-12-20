"""What happens if the financial controls are measured in later (post-relief / post-exit) years?"""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR); PM = perms(9)
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)

def fl(ctrl):
    C = np.column_stack([np.ones(9), ctrl]); M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr
    e = M @ y; b = zr @ e / den; bp = zr[PM] @ e / den
    return b, np.mean(np.abs(bp) >= abs(b) - 1e-12)
def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]
A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
LEV, ROA = D / A, NI / A
pr("## Control measured in year X: probit effect of 1 SD relief exposure (Freedman-Lane p); corr of control with outcome and with E1")
for yr in [2019, 2020, 2021, 2022, 2023, 2024]:
    for nm, X in [("leverage", LEV), ("ROA", ROA)]:
        c = X.loc[yr].values; b, p = fl(c)
        pr(f"  {yr} {nm:8s}: effect={b:+.3f} p={p:.2f}  corr(ctrl, outcome)={np.corrcoef(c, y)[0,1]:+.2f}  corr(ctrl, E1)={np.corrcoef(c, z)[0,1]:+.2f}")
pr("\n## Do post-exit fundamentals move with the outcome? change 2019 -> 2023")
for nm, X in [("leverage", LEV), ("ROA", ROA)]:
    ch = (X.loc[2023] - X.loc[2019]).values
    r, p = ri_corr(ch, y, PM); r2, p2 = ri_corr(ch, z, PM)
    pr(f"  d{nm} 19->23 vs outcome: r={r:+.2f} p={p:.2f};  vs E1: r={r2:+.2f} p={p2:.2f}")
pr(pd.DataFrame({"dlev19_23": (LEV.loc[2023] - LEV.loc[2019]), "dROA19_23": (ROA.loc[2023] - ROA.loc[2019]),
                 "outcome_probit": y, "E1": E1}, index=IND).rename(index=SHORT).round(3).to_string())
