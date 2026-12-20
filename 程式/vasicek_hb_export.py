"""Layer-3 export result under the Vasicek + hierarchical-Bayes model of vasicek_hb.py: report section 5.4, supplement G5.

Same model as vasicek_hb.py, with the covariates of the industry deviation swapped:
  theta_i ~ N(b_d * e_i + b_ind * x_ind_i, tau^2)
  e: direct export share, x_ind: indirect export exposure through domestic customers (as in layer3.py).
Covariates are standardised for the N(0, 1) prior; coefficients are reported per unit, as in layer3.txt.
To separate the data choice from the shrinkage, the same regression is also run by OLS + exact RI on the
non-overlapping phase data. Shares use layer3.py's formulas (indirect part = b_ind^2 * SS of x_ind net of e).
Usage: python vasicek_hb_export.py <project root> <output txt>
"""
import sys, pathlib, numpy as np
from scipy.stats import norm
HERE = pathlib.Path(__file__).resolve().parent; MAIN = HERE
sys.path.insert(0, str(MAIN))
from common import *

ROOT = pathlib.Path(sys.argv[1]); OUTF = sys.argv[2]
src = open(MAIN / "topicB.py", encoding="utf-8").read().split("# ---------------------------------------------------------------- 3. QAP")[0]
argv0 = sys.argv; sys.argv = [str(MAIN / "topicB.py"), str(ROOT), "nul"]
ns = {"__file__": str(MAIN / "topicB.py"), "__name__": "topicB_io"}; exec(src, ns); sys.argv = argv0
cus, exp_, xg, lab = ns["cus"], ns["exp_"], ns["xg"], ns["lab"]
ex_share = exp_[:9] / xg[:9]; x_ind = cus[:, :9] @ ex_share
out = open(OUTF, "w", encoding="utf-8"); pr = lambda *a: print(*a, file=out)
assert [str(s) for s in lab][:9] == [SHORT[c] for c in IND], (lab, [SHORT[c] for c in IND])

d = load(ROOT); DR, N, E1 = d["DR"], d["N"], d["E1"]
X = probit(DR); p = DR / 100
V = p * (1 - p) / (N.reindex(DR.index)[IND] * norm.pdf(norm.ppf(p)) ** 2)


def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]


lev = (annual("DEBT_AMT.csv", "負債總和[仟元]") / annual("ASSET_AMT.csv", "資產總和[仟元]")).loc[2016:2018].mean().values
sd0 = lambda a: a.std(ddof=0)
std = lambda a: (a - a.mean()) / sd0(a)
I9, YEARS, PHASES = 9, (2023, 2024, 2025), range(1, 7); K = len(YEARS)
GRID = (np.arange(300) + 0.5) * 0.001
half_cauchy = lambda sc: (lambda g: -np.log1p((g / sc) ** 2))
flat = lambda g: np.zeros_like(g)


def data(m):
    ts = [P(f"{y}-{m:02d}") for y in (2021,) + YEARS]
    return (np.concatenate([X.loc[t, IND].values for t in ts]), np.concatenate([V.loc[t, IND].values for t in ts]))


class Model:
    """x_it = a_i + C_t + theta_i * post + e;  theta ~ N(W g, tau^2 I), g ~ N(0, I); a, C ~ N(., 1)"""
    def __init__(self, W):
        self.W, q = W, W.shape[1]
        self.G0, self.T0 = I9 + K, I9 + K + q; self.NB = self.T0 + I9
        A = np.zeros((I9 * (K + 1), self.NB))
        for k in range(K + 1):
            for i in range(I9):
                r = k * I9 + i; A[r, i] = 1
                if k:
                    A[r, I9 + k - 1] = 1; A[r, self.T0 + i] = 1
        self.A = A

    def prior_cov(self, tau):
        G0, T0, W = self.G0, self.T0, self.W; S = np.zeros((self.NB, self.NB))
        S[:G0, :G0] = np.eye(G0); S[G0:T0, G0:T0] = np.eye(W.shape[1])
        S[T0:, G0:T0] = W; S[G0:T0, T0:] = W.T; S[T0:, T0:] = W @ W.T + tau ** 2 * np.eye(I9)
        return S

    def fit(self, x, v, tau_prior, s_prior, ndraw, seed):
        A, NB, rng = self.A, self.NB, np.random.default_rng(seed)
        m0 = np.zeros(NB); m0[:I9] = x[:I9].mean(); r = x - A @ m0
        L = np.empty((len(GRID), len(GRID))); keep = []
        for a, tau in enumerate(GRID):
            Sb = self.prior_cov(tau); lam, Q = np.linalg.eigh(A @ Sb @ A.T + np.diag(v)); q = Q.T @ r
            ev = lam[None, :] + GRID[:, None] ** 2
            L[a] = -0.5 * (np.log(ev).sum(1) + (q ** 2 / ev).sum(1)); keep.append((Sb, lam, Q))
        L += tau_prior(GRID)[:, None] + s_prior(GRID)[None, :]
        w = np.exp(L - L.max()); w /= w.sum()
        cells, counts = np.unique(rng.choice(w.size, ndraw, p=w.ravel()), return_counts=True); res = []
        for c, n in zip(cells, counts):
            a, b = divmod(c, len(GRID)); Sb, lam, Q = keep[a]
            Sinv = (Q / (lam + GRID[b] ** 2)) @ Q.T; B = Sb @ A.T
            mean = m0 + B @ Sinv @ r; cov = Sb - B @ Sinv @ B.T
            e, U = np.linalg.eigh((cov + cov.T) / 2)
            res.append(np.column_stack([np.full(n, GRID[a]), mean + (rng.standard_normal((n, NB)) * np.sqrt(np.clip(e, 0, None))) @ U.T]))
        D = np.vstack(res); b = D[:, 1:]
        C, g, th = b[:, I9:self.G0], b[:, self.G0:self.T0], b[:, self.T0:]
        yb = C.mean(1, keepdims=True) + th; mu = yb.mean(1); u = yb - mu[:, None]
        return dict(tau=D[:, 0], g=g, mu=mu, u=u, tss=(yb ** 2).sum(1), iss=(u ** 2).sum(1))

    def run(self, tau_prior=half_cauchy(0.1), s_prior=half_cauchy(0.1), ndraw=4000, seed0=100):
        per = [self.fit(*data(m), tau_prior, s_prior, ndraw, seed0 + m) for m in PHASES]
        return {k: np.concatenate([q[k] for q in per]) for k in per[0]}


ci = lambda a, f="+.3f": f"{np.median(a):{f}} [{np.percentile(a, 2.5):{f}}, {np.percentile(a, 97.5):{f}}]"

# ---------------------------------------------------------------- 0. sanity: relief model reproduces vasicek_hb.txt
R = Model(np.column_stack([std(E1.reindex(IND).values), std(lev)])).run()
pr("## 0. Check: relief model (E1, leverage) through this code")
pr(f"  beta {ci(R['g'][:, 0])}, P(beta>0) {np.mean(R['g'][:, 0] > 0):.2f}  (vasicek_hb.txt: -0.010 [-0.057, +0.040], 0.32)")

# ---------------------------------------------------------------- 1. OLS + exact RI (layer3 formula) on three data versions
xd, xi = ex_share - ex_share.mean(), x_ind - x_ind.mean()
S = np.array([[xd @ xd, xd @ xi], [xd @ xi, xi @ xi]]); Si = np.linalg.inv(S); PM = perms(9)
ssr_i = S[1, 1] - S[0, 1] ** 2 / S[0, 0]; ssr_d = S[0, 0] - S[0, 1] ** 2 / S[1, 1]


def ols_ri(y):
    u = y - y.mean(); beta = Si @ np.array([xd @ u, xi @ u])
    bp = np.column_stack([xd[PM] @ u, xi[PM] @ u]) @ Si.T
    p_ind = np.mean(np.abs(bp[:, 1]) >= abs(beta[1]) - 1e-12)
    tss, iss = y @ y, u @ u
    return beta, p_ind, beta[1] ** 2 * ssr_i / tss, beta @ S @ beta / tss, beta[1] ** 2 * ssr_i / iss


y_main = (X.loc[P("2022-07"):P("2025-06")].mean() - X.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
y_phase = {m: (lambda x: x[I9:].reshape(K, I9).mean(0) - x[:I9])(data(m)[0]) for m in PHASES}
y_pavg = np.mean(list(y_phase.values()), 0)
pr("\n## 1. Export regression u ~ direct + indirect, OLS with exact RI (layer3.py formula)")
for nm, y in [("main design (layer3.txt)", y_main), ("phase average (raw, no shrinkage)", y_pavg)]:
    b, pv, si, sb, sii = ols_ri(y)
    pr(f"  {nm:34s} direct {b[0]:+.3f}  indirect {b[1]:+.3f} (p={pv:.3f})  indirect share {si * 100:.2f}% of total "
       f"({sii * 100:.1f}% of industry-specific); both {sb * 100:.2f}%")
pr("  by phase (indirect b, p): " + "  ".join(f"m={m}: {ols_ri(y_phase[m])[0][1]:+.2f} ({ols_ri(y_phase[m])[1]:.2f})" for m in PHASES))

# ---------------------------------------------------------------- 2. hierarchical Bayes with export covariates
sdx = np.array([sd0(ex_share), sd0(x_ind)])
E = Model(np.column_stack([std(ex_share), std(x_ind)]))


def report(M, tag):
    b = M["g"] / sdx                                  # per unit, as in layer3
    part_i = b[:, 1] ** 2 * ssr_i; both = np.einsum("nk,kl,nl->n", b, S, b)
    bi_pt, bi_hi = np.median(b[:, 1]), np.percentile(b[:, 1], 97.5); t, i = np.median(M["tss"]), np.median(M["iss"])
    pr(f"  [{tag}] indirect b {ci(b[:, 1], '+.2f')}; P(b>0) {np.mean(b[:, 1] > 0):.2f}; direct b {ci(b[:, 0], '+.3f')}; tau {np.median(M['tau']):.3f}")
    pr(f"      indirect share: point {bi_pt ** 2 * ssr_i / t * 100:.2f}% / upper {bi_hi ** 2 * ssr_i / t * 100:.2f}% of total; "
       f"point {bi_pt ** 2 * ssr_i / i * 100:.1f}% of industry-specific; both (per-draw median) {np.median(both / M['tss']) * 100:.2f}%")
    return b


pr("\n## 2. Vasicek + hierarchical Bayes, theta_i ~ N(b_d e_i + b_ind x_ind_i, tau^2)  (median [95% interval])")
M = E.run(); b = report(M, "main prior")
report(E.run(tau_prior=flat, ndraw=2000, seed0=900), "tau uniform")
report(E.run(tau_prior=half_cauchy(0.025), ndraw=2000, seed0=900), "tau half-Cauchy(0.025)")

pr("\n## 3. Industry deviations: raw (phase average) vs shrunk, with indirect export exposure")
u = M["u"]
pr(f"  {'':4s} {'x_ind':>6s} {'raw u':>7s} {'shrunk u':>9s} {'main u':>7s}")
for k, c in enumerate(IND):
    pr(f"  {SHORT[c]:4s} {x_ind[k]:6.3f} {y_pavg[k] - y_pavg.mean():+7.3f} {u[:, k].mean():+9.3f} {y_main[k] - y_main.mean():+7.3f}")
pr(f"  corr(x_ind, u): raw phase {np.corrcoef(x_ind, y_pavg - y_pavg.mean())[0, 1]:+.2f}, shrunk {np.corrcoef(x_ind, u.mean(0))[0, 1]:+.2f}, "
   f"main {np.corrcoef(x_ind, y_main - y_main.mean())[0, 1]:+.2f}")
print("done")
