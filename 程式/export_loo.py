"""Leave-one-industry-out for the layer-3 export regression (main design y; layer3.py formula): report section 5.4, supplement G5.
Exact RI over 9! (all industries) or 8! (one dropped) permutations.
Usage: python export_loo.py <project root> <output txt>
"""
import sys, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; MAIN = HERE
sys.path.insert(0, str(MAIN))
from common import *

ROOT = pathlib.Path(sys.argv[1]); OUTF = sys.argv[2]
src = open(MAIN / "topicB.py", encoding="utf-8").read().split("# ---------------------------------------------------------------- 3. QAP")[0]
argv0 = sys.argv; sys.argv = [str(MAIN / "topicB.py"), str(ROOT), "nul"]
ns = {"__file__": str(MAIN / "topicB.py"), "__name__": "topicB_io"}; exec(src, ns); sys.argv = argv0
out = open(OUTF, "w", encoding="utf-8"); pr = lambda *a: print(*a, file=out)
ex = ns["exp_"][:9] / ns["xg"][:9]; xin = ns["cus"][:, :9] @ ex
Y = probit(load(ROOT)["DR"])
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
PM9, PM8 = perms(9), perms(8)
pr("## Export regression u ~ direct + indirect export exposure, dropping one industry at a time (exact RI)")
for drop in [None] + list(range(9)):
    k = [i for i in range(9) if i != drop]
    yy, xd, xi = y[k] - y[k].mean(), ex[k] - ex[k].mean(), xin[k] - xin[k].mean()
    S = np.array([[xd @ xd, xd @ xi], [xd @ xi, xi @ xi]]); Si = np.linalg.inv(S)
    b = Si @ np.array([xd @ yy, xi @ yy])
    PM = PM9 if drop is None else PM8
    bp = np.column_stack([xd[PM] @ yy, xi[PM] @ yy]) @ Si.T
    p = np.mean(np.abs(bp[:, 1]) >= abs(b[1]) - 1e-12)
    pr(f"  drop {'none' if drop is None else SHORT[IND[drop]]:4s}: direct b {b[0]:+.3f}  indirect b {b[1]:+.2f} p={p:.3f}")
print("done")
