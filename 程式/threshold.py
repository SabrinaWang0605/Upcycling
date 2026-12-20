"""Asymmetric-loss lending cutoff: a policy translation of the common credit cycle (report 6.1, supplement F).

A one-year loan to a firm with default probability p earns the spread r if the firm does not default and loses LGD
if it does, so lending pays only if p < p* = r / (r + LGD). Under the one-factor model the post-exit cycle shifts
every firm's probit PD by the common change mu (layer 1). Mean credit scores did not move, so a bank that keeps its
score cutoff keeps admitting the firm whose base-period PD was p*; that firm's PD is now Phi(Phi^-1(p*) + mu).
Back to break-even needs a cutoff of Phi(Phi^-1(p*) - mu) in base-period PD terms: a probit shift of -mu whatever
r and LGD are. Section 2 repeats this by industry: recalibrating every industry by the common mu leaves the
marginal firm of industry i at Phi(Phi^-1(p*) + u_i).
Main parameters (illustrative, grids in section 1): r = 1.35 pp, the 2025 average deposit-loan spread of domestic
banks (CBC); LGD = 45%, Basel II foundation IRB for senior unsecured corporate claims.
Usage: python threshold.py <project root> <output txt>"""
import sys, pathlib, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
R_MAIN, LGD_MAIN = 0.0135, 0.45

d = load(ROOT); Y = probit(d["DR"])
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND)
mu = y.mean(); u = y - mu
pstar = lambda r, L: r / (r + L)
shift = lambda p, s: norm.cdf(norm.ppf(p) + s)
profit = lambda p, r, L: (1 - p) * r - p * L          # expected one-year profit per unit lent

pr(f"## Common probit shift mu = {mu:.3f} (2022/7-2025/6 minus 2021/1-6, mean of the 9 industries)")
pr("p* = r/(r+LGD): break-even PD. profit: expected one-year profit per 100 lent to the marginal (cutoff) firm.")

pr("\n## 1. Break-even cutoff before and after the common shift (score cutoff unchanged)")
rows = []
for L in (0.30, 0.40, 0.45, 0.60):
    for r in (R_MAIN, 0.02, 0.03):
        p0 = pstar(r, L); p1 = shift(p0, mu)
        rows.append({"r_%": r * 100, "LGD_%": L * 100, "p*_%": p0 * 100, "PD_old_cutoff_%": p1 * 100,
                     "profit_per100": profit(p1, r, L) * 100, "new_cutoff_basePD_%": shift(p0, -mu) * 100})
pr(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
pr(f"probit shift of the cutoff needed to restore break-even: -{mu:.3f} for every r and LGD")

p0 = pstar(R_MAIN, LGD_MAIN)
pr(f"\n## 2. By industry: r = {R_MAIN * 100:.2f}%, LGD = {LGD_MAIN * 100:.0f}%, p* = {p0 * 100:.3f}%")
t = pd.DataFrame({
    "y": y, "u": u,
    "PD_no_recal_%": shift(p0, y) * 100, "profit_no_recal": profit(shift(p0, y), R_MAIN, LGD_MAIN) * 100,
    "PD_common_recal_%": shift(p0, u) * 100, "profit_common_recal": profit(shift(p0, u), R_MAIN, LGD_MAIN) * 100,
    "own_cutoff_basePD_%": shift(p0, -y) * 100})
t.index = [SHORT[c] for c in IND]
pr(t.to_string(formatters={c: (lambda v: f"{v:.3f}") if c in ("y", "u") else (lambda v: f"{v:.2f}") for c in t}))
pr(f"marginal-firm PD: no recalibration {t['PD_no_recal_%'].min():.2f}%..{t['PD_no_recal_%'].max():.2f}%; "
   f"common recalibration {t['PD_common_recal_%'].min():.2f}%..{t['PD_common_recal_%'].max():.2f}%")
pr(f"mean |profit| per 100 at the marginal firm: no recalibration {t['profit_no_recal'].abs().mean():.2f}; "
   f"common recalibration {t['profit_common_recal'].abs().mean():.2f}")
