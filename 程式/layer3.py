"""Layer 3 (supply chain) on the same scale as layers 1-2.
Cross-section: y_i = probit DR change (cohorts 2022/7-2025/6 minus 2021/1-6), y = common mean + u_i.
  (a) spatial autoregression u = rho W u + e (ML, intercept), placebo = all 9! relabelings of W
  (b) export-demand shock through customers (indirect export exposure), exact RI
  (c) relief exposure through suppliers/customers, exact RI
Panel: 12-month probit changes, two-way FE decomposition; SAR on the residual, 20,000 placebo networks.
Shares are reported as % of the total sum of squares (same denominator as the 94% common share)."""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent   # common.py and topicB.py live next to this script
sys.path.insert(0, str(HERE))
from common import *

ROOT = pathlib.Path(sys.argv[1]); OUT = sys.argv[2]
src = open(HERE / "topicB.py", encoding="utf-8").read().split("# ---------------------------------------------------------------- 3. QAP")[0]
argv0 = sys.argv; sys.argv = [str(HERE / "topicB.py"), str(ROOT), "nul"]
ns = {"__file__": str(HERE / "topicB.py"), "__name__": "topicB_io"}; exec(src, ns); sys.argv = argv0
out = open(OUT, "w", encoding="utf-8"); pr = lambda *a: print(*a, file=out)
W_sup, W_cus, S_link, cus, exp_, xg, lab = ns["W_sup"], ns["W_cus"], ns["S_link"], ns["cus"], ns["exp_"], ns["xg"], ns["lab"]
W_sym = S_link / S_link.sum(1, keepdims=True)
NETS = {"supplier W": W_sup, "customer W": W_cus, "symmetric W": W_sym}
ex_share = exp_[:9] / xg[:9]; x_ind = cus[:, :9] @ ex_share
n = 9; PM = perms(n); rng = np.random.default_rng(20261210)

d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR)
y = (Y.loc[P("2022-07"):P("2025-06")].mean() - Y.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
m = y.mean(); u = y - m; a = u @ u; TSS = y @ y
pr(f"## Cross-section: common mean={m:.3f}, industry sd={u.std():.3f}; common share={n*m*m/TSS:.1%}, industry-specific share={a/TSS:.1%}")
pr("u by industry: " + " ".join(f"{l}:{v:+.3f}" for l, v in zip(lab, u)))

def logdet_grid(W, G=799):
    grid = np.linspace(-0.995, 0.995, G); ld = np.array([np.linalg.slogdet(np.eye(len(W)) - r * W) for r in grid])
    ok = ld[:, 0] > 0; return grid[ok], ld[ok, 1]
def sar(Ustack, WU, grid, logdet):
    """Ustack: (T, n) outcomes; WU: (K, T, n) network lags for K networks. ML rho with month intercepts."""
    T, nn = Ustack.shape
    Wc = WU - WU.mean(2, keepdims=True)
    b = np.einsum("ktn,tn->k", Wc, Ustack); c = np.einsum("ktn,ktn->k", Wc, Wc); aa = (Ustack ** 2).sum()
    SSE = aa - 2 * np.outer(b, grid) + np.outer(c, grid ** 2)
    LL = T * logdet[None, :] - nn * T / 2 * np.log(SSE / (nn * T))
    j = LL.argmax(1); return grid[j], aa - SSE[np.arange(len(j)), j]
def perm_lags(W, U, P):
    """network lags of U (T,n) under relabelings P (k,n) of W"""
    Wp = W[P[:, :, None], P[:, None, :]]
    return np.einsum("kij,tj->kti", Wp, U)

pr("\n## (a) Spatial spillover of industry-specific changes, u = rho W u + e  (placebo: all 9! relabelings of W)")
for nm, W in NETS.items():
    grid, ld = logdet_grid(W)
    rho, expl = sar(u[None, :], perm_lags(W, u[None, :], np.arange(n)[None, :]), grid, ld)
    pl = np.concatenate([sar(u[None, :], perm_lags(W, u[None, :], PM[i:i + 10000]), grid, ld)[1] for i in range(0, len(PM), 10000)])
    pr(f"  {nm:12s} rho={rho[0]:+.3f}  explains {expl[0]/a:.1%} of industry-specific = {expl[0]/TSS:.2%} of total | "
       f"placebo median {np.median(pl)/TSS:.2%}, 95th pct {np.quantile(pl, .95)/TSS:.2%} of total; p={np.mean(pl >= expl[0] - 1e-12):.3f}")

pr("\n## (b) Export-demand shock through customers: u ~ direct export share + indirect (1-step via customers' exports)")
xd = ex_share - ex_share.mean(); xi = x_ind - x_ind.mean()
S = np.array([[xd @ xd, xd @ xi], [xd @ xi, xi @ xi]]); Si = np.linalg.inv(S)
beta = Si @ np.array([xd @ u, xi @ u])
bp = (np.column_stack([xd[PM] @ u, xi[PM] @ u])) @ Si.T
part_i = beta[1] ** 2 * (S[1, 1] - S[0, 1] ** 2 / S[0, 0]); part_d = beta[0] ** 2 * (S[0, 0] - S[0, 1] ** 2 / S[1, 1])
both = beta @ S @ beta
pr(f"  direct b={beta[0]:+.3f} (p={np.mean(np.abs(bp[:,0]) >= abs(beta[0]) - 1e-12):.2f}), indirect b={beta[1]:+.3f} "
   f"(p={np.mean(np.abs(bp[:,1]) >= abs(beta[1]) - 1e-12):.2f})")
pr(f"  indirect (supply-chain) part explains {part_i/TSS:.2%} of total ({part_i/a:.1%} of industry-specific); "
   f"direct part {part_d/TSS:.2%}; both together {both/TSS:.2%} ({both/a:.1%})")
pr("  indirect export exposure: " + " ".join(f"{l}:{v:.3f}" for l, v in zip(lab, x_ind)))

pr("\n## (c) Relief exposure transmitted through the network: u ~ own E1 + W E1 (exact RI permuting E1)")
e = E1.reindex(IND).values; e = (e - e.mean()) / e.std(ddof=0)
for nm, W in [("supplier W", W_sup), ("customer W", W_cus)]:
    Ep = e[PM]; WEp = Ep @ W.T
    Ec = Ep - Ep.mean(1, keepdims=True); WEc = WEp - WEp.mean(1, keepdims=True)
    s11 = (Ec * Ec).sum(1); s12 = (Ec * WEc).sum(1); s22 = (WEc * WEc).sum(1); det = s11 * s22 - s12 ** 2
    r1 = Ec @ u; r2 = WEc @ u
    b1 = (s22 * r1 - s12 * r2) / det; b2 = (s11 * r2 - s12 * r1) / det
    k = 0  # identity permutation is PM[0]
    part = b2[k] ** 2 * (s22[k] - s12[k] ** 2 / s11[k])
    pr(f"  {nm:12s} network b={b2[k]:+.3f} (p={np.mean(np.abs(b2) >= abs(b2[k]) - 1e-12):.2f}); network part = {part/TSS:.2%} of total")

pr("\n## Panel: 12-month probit changes, months %s..%s" % (Y.index[12], Y.index[-1]))
Y12 = (Y - Y.shift(12)).dropna().values                      # T x 9
g = Y12.mean(); tfe = Y12.mean(1, keepdims=True) - g; ife = Y12.mean(0, keepdims=True) - g
Rm = Y12 - g - tfe - ife
TSSp = ((Y12) ** 2).sum()
pr(f"  shares of total SS (around 0): grand mean {Y12.size*g*g/TSSp:.1%}, month effects {(tfe**2).sum()*9/TSSp:.1%}, "
   f"industry effects {(ife**2).sum()*Rm.shape[0]/TSSp:.1%}, residual {(Rm**2).sum()/TSSp:.1%}")
Pr = np.vstack([np.arange(n), np.array([rng.permutation(n) for _ in range(20000)])])
for nm, W in NETS.items():
    grid, ld = logdet_grid(W)
    res = [sar(Rm, perm_lags(W, Rm, Pr[i:i + 4000]), grid, ld) for i in range(0, len(Pr), 4000)]
    rho = np.concatenate([r[0] for r in res]); ex = np.concatenate([r[1] for r in res])
    pr(f"  {nm:12s} rho={rho[0]:+.3f}  explains {ex[0]/(Rm**2).sum():.1%} of residual = {ex[0]/TSSp:.2%} of total | "
       f"placebo median {np.median(ex[1:])/TSSp:.2%}, 95th {np.quantile(ex[1:], .95)/TSSp:.2%}; p={np.mean(ex[1:] >= ex[0] - 1e-12):.3f}")
