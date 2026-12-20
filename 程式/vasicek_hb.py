"""Vasicek structure estimated by hierarchical Bayes: report equation (6), sections 3.5, 5.2, 5.5; supplement G1-G4, G6.

Vasicek single-factor model: given the systematic factor, firms default independently; with a common asset
correlation the probit of an industry's conditional default rate is a_i + C_t (a_i: industry PD level, C_t: common
factor shift with the same loading for every industry). The relief question adds an industry-specific deviation:

  x_it = probit(DR_it) = a_i + C_t + theta_i * post_t + e_it
  theta_i ~ N(beta * z_i + gamma * l_i, tau^2)     z: relief exposure E1, l: 2016-18 leverage (both standardised)
  e_it    ~ N(0, v_it + s^2)   v_it: binomial sampling variance of the probit default rate given the factors
                               (borrower count from OpenData as the number of scored firms); s^2: extra noise
  C_base = 0; priors a_i, C_t ~ N(., 1), beta, gamma ~ N(0, 1), tau, s ~ half-Cauchy(0, 0.1)

Data: default windows must not overlap, so each phase uses scored months 12 apart: base 2021/m (window ends by
2022/06, before the exit) and post 2023/m, 2024/m, 2025/m, for m = 1..6; 2022/m is dropped (its window straddles
the 2022/07 exit). The six phases share most default events, so their draws are pooled as an average, not as more data.

Estimation: given (tau, s) the model is linear Gaussian, so the marginal likelihood is exact. (tau, s) are drawn from
their grid posterior and everything else exactly from the conditional normal: no MCMC, nothing to converge.
Shares use the report's formula: common 9*mu^2 / sum(ybar^2), relief 9*beta^2 / sum(ybar^2), where
ybar_i = mean_t C_t + theta_i is industry i's persistent post-exit change (sampling noise excluded).
Usage: python vasicek_hb.py <project root> <output txt>
"""
import sys, pathlib, numpy as np, pandas as pd
from scipy.stats import norm
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 200)
d = load(ROOT); DR, N, E1 = d["DR"], d["N"], d["E1"]
X = probit(DR); p = DR / 100
V = p * (1 - p) / (N.reindex(DR.index)[IND] * norm.pdf(norm.ppf(p)) ** 2)


def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]


lev = (annual("DEBT_AMT.csv", "負債總和[仟元]") / annual("ASSET_AMT.csv", "資產總和[仟元]")).loc[2016:2018].mean().values
std = lambda a: (a - a.mean()) / a.std(ddof=0)
z, l = std(E1.reindex(IND).values), std(lev)
W = np.column_stack([z, l])
I9, YEARS, PHASES = 9, (2023, 2024, 2025), range(1, 7)
K = len(YEARS); G0 = I9 + K; T0 = G0 + 2; NB = T0 + I9      # a | C | beta, gamma | theta

A = np.zeros((I9 * (K + 1), NB))
for k in range(K + 1):
    for i in range(I9):
        r = k * I9 + i; A[r, i] = 1
        if k:
            A[r, I9 + k - 1] = 1; A[r, T0 + i] = 1


def prior_cov(tau):
    S = np.zeros((NB, NB))
    S[:G0, :G0] = np.eye(G0)
    S[G0:T0, G0:T0] = np.eye(2)
    S[T0:, G0:T0] = W; S[G0:T0, T0:] = W.T
    S[T0:, T0:] = W @ W.T + tau ** 2 * np.eye(I9)
    return S


GRID = (np.arange(300) + 0.5) * 0.001          # tau and s: 0.0005 ... 0.2995
half_cauchy = lambda sc: (lambda g: -np.log1p((g / sc) ** 2))
flat = lambda g: np.zeros_like(g)


def fit(x, v, tau_prior, s_prior, ndraw, seed):
    rng = np.random.default_rng(seed)
    m0 = np.zeros(NB); m0[:I9] = x[:I9].mean(); r = x - A @ m0
    L = np.empty((len(GRID), len(GRID))); keep = []
    for a, tau in enumerate(GRID):
        Sb = prior_cov(tau); lam, Q = np.linalg.eigh(A @ Sb @ A.T + np.diag(v)); q = Q.T @ r
        ev = lam[None, :] + GRID[:, None] ** 2
        L[a] = -0.5 * (np.log(ev).sum(1) + (q ** 2 / ev).sum(1))
        keep.append((Sb, lam, Q))
    L += tau_prior(GRID)[:, None] + s_prior(GRID)[None, :]
    w = np.exp(L - L.max()); w /= w.sum()
    cells, counts = np.unique(rng.choice(w.size, ndraw, p=w.ravel()), return_counts=True)
    out_ = []
    for c, n in zip(cells, counts):
        a, b = divmod(c, len(GRID)); Sb, lam, Q = keep[a]
        Sinv = (Q / (lam + GRID[b] ** 2)) @ Q.T; B = Sb @ A.T
        mean = m0 + B @ Sinv @ r; cov = Sb - B @ Sinv @ B.T
        e, U = np.linalg.eigh((cov + cov.T) / 2)
        dr = mean + (rng.standard_normal((n, NB)) * np.sqrt(np.clip(e, 0, None))) @ U.T
        out_.append(np.column_stack([np.full(n, GRID[a]), np.full(n, GRID[b]), dr]))
    return np.vstack(out_), w


def derive(D):
    b = D[:, 2:]; C = b[:, I9:G0]; g = b[:, G0:T0]; th = b[:, T0:]
    yb = C.mean(1, keepdims=True) + th; mu = yb.mean(1); u = yb - mu[:, None]
    tss, iss = (yb ** 2).sum(1), (u ** 2).sum(1)
    return dict(tau=D[:, 0], s=D[:, 1], C=C, beta=g[:, 0], gamma=g[:, 1], mu=mu, u=u, tss=tss, iss=iss,
                common=9 * mu ** 2 / tss, ind_sd=np.sqrt(iss / 9))


def relief_shares(R):
    # as in the report (ctrl18.py): 9 * effect^2 over the total / industry-specific SS, at the point estimate
    # (posterior median of beta) and at the positive upper end (97.5th percentile of beta); SS at their medians
    g_pt, g_hi = np.median(R["beta"]), np.percentile(R["beta"], 97.5)
    t, i = np.median(R["tss"]), np.median(R["iss"])
    return 9 * g_pt ** 2 / t, 9 * g_hi ** 2 / t, 9 * g_pt ** 2 / i, 9 * g_hi ** 2 / i


def data(m, binom=True):
    ts = [P(f"{y}-{m:02d}") for y in (2021,) + YEARS]
    x = np.concatenate([X.loc[t, IND].values for t in ts])
    v = np.concatenate([V.loc[t, IND].values for t in ts]) if binom else np.zeros(I9 * (K + 1))
    return x, v


def run(tau_prior, s_prior, binom, ndraw, seed0):
    per = {m: derive(fit(*data(m, binom), tau_prior, s_prior, ndraw, seed0 + m)[0]) for m in PHASES}
    pooled = {k: np.concatenate([per[m][k] for m in PHASES]) for k in per[1]}
    return pooled, per


ci = lambda a, f="+.3f": f"{np.median(a):{f}} [{np.percentile(a, 2.5):{f}}, {np.percentile(a, 97.5):{f}}]"
pc = lambda a: f"{np.median(a) * 100:.1f}% [{np.percentile(a, 2.5) * 100:.1f}%, {np.percentile(a, 97.5) * 100:.1f}%]"

# ---------------------------------------------------------------- 0. data
y_main = (X.loc[P("2022-07"):P("2025-06")].mean() - X.loc[P("2021-01"):P("2021-06")].mean()).reindex(IND).values
y_ph = np.mean([(lambda x: x[I9:].reshape(K, I9).mean(0) - x[:I9])(data(m)[0]) for m in PHASES], 0)
sd_b = np.sqrt(np.mean([data(m)[1] for m in PHASES], 0).reshape(K + 1, I9).mean(0))
pr("## 0. Data: probit change post minus base, main design vs the non-overlapping phases (raw, noise included)")
pr(pd.DataFrame({"y_main": y_main, "y_phases": y_ph, "binomial_sd": sd_b}, index=[SHORT[c] for c in IND]).round(3).to_string())
pr(f"mean: main {y_main.mean():.3f}, phases {y_ph.mean():.3f}; corr {np.corrcoef(y_main, y_ph)[0, 1]:.2f}; "
   f"common share (report formula): main {9 * y_main.mean() ** 2 / (y_main @ y_main) * 100:.1f}%, "
   f"phases {9 * y_ph.mean() ** 2 / (y_ph @ y_ph) * 100:.1f}%")
Cm = np.column_stack([np.ones(9), z, l]); bo = np.linalg.lstsq(Cm, y_ph, rcond=None)[0]
pr(f"OLS on the phase-average y: beta (per SD of E1, leverage 2016-18 controlled) {bo[1]:+.3f}, gamma {bo[2]:+.3f}")

# ---------------------------------------------------------------- 1-5. main model
M, per = run(half_cauchy(0.1), half_cauchy(0.1), True, 4000, 100)
pr("\n## 1. Hyperparameters (6 phases pooled; median [95% interval])")
pr(f"tau (industry-specific SD, probit) {ci(M['tau'])}; s (extra noise) {ci(M['s'])}; P(tau > 0.25) {np.mean(M['tau'] > 0.25):.3f}")
pr("\n## 2. Common factor (Vasicek single factor, same loading for all industries)")
for k, y in enumerate(YEARS):
    pr(f"  C_{y} (probit change vs 2021): {ci(M['C'][:, k])}")
pr(f"  mu (mean persistent change) {ci(M['mu'])}; industry SD {ci(M['ind_sd'])}")
pr(f"  common share {pc(M['common'])}; P(common share > 90%) {np.mean(M['common'] > 0.9):.2f}")
pr("\n## 3. Relief and leverage")
pr(f"  beta (relief, per SD of E1) {ci(M['beta'])}; P(beta > 0) {np.mean(M['beta'] > 0):.2f}")
rs = relief_shares(M)
pr(f"  relief as shares (report formula): point {rs[0] * 100:.2f}% / upper {rs[1] * 100:.2f}% of total SS; "
   f"point {rs[2] * 100:.1f}% / upper {rs[3] * 100:.1f}% of industry-specific SS")
pr("  (main design, ctrl18.txt: effect -0.008, CI [-0.047, +0.031]; shares 0.15% / 2.25% and 2.4% / 35.7%)")
pr(f"  gamma (leverage 2016-18, per SD) {ci(M['gamma'])}; P(gamma > 0) {np.mean(M['gamma'] > 0):.2f}")
pr("\n## 4. Industry-specific deviation u_i = ybar_i - mu (shrunk)")
u = M["u"]
tab = pd.DataFrame({"post_mean": u.mean(0), "lo90": np.percentile(u, 5, 0), "hi90": np.percentile(u, 95, 0),
                    "P(u>0)": (u > 0).mean(0), "raw_phases": y_ph - y_ph.mean(), "main_design": y_main - y_main.mean()},
                   index=[SHORT[c] for c in IND])
pr(tab.round(3).to_string())
pr("\n## 5. By phase (base month 2021/m; median)")
for m in PHASES:
    q = per[m]
    pr(f"  m={m}: common {np.median(q['common']) * 100:.1f}%  beta {np.median(q['beta']):+.3f}  "
       f"P(beta>0) {np.mean(q['beta'] > 0):.2f}  tau {np.median(q['tau']):.3f}  s {np.median(q['s']):.3f}")

# ---------------------------------------------------------------- 6. sensitivity
pr("\n## 6. Sensitivity (pooled)")
for name, tp, sp, bn in [("tau uniform", flat, half_cauchy(0.1), True),
                         ("tau half-Cauchy(0.025)", half_cauchy(0.025), half_cauchy(0.1), True),
                         ("no binomial variance", half_cauchy(0.1), half_cauchy(0.1), False)]:
    S, _ = run(tp, sp, bn, 2000, 900)
    pr(f"  {name:24s} common {pc(S['common'])}  beta {ci(S['beta'])}  P(beta>0) {np.mean(S['beta'] > 0):.2f}  "
       f"relief share upper {relief_shares(S)[1] * 100:.2f}%  tau {np.median(S['tau']):.3f}")

# ---------------------------------------------------------------- 7. Vasicek reading of the common shift
pd_base = norm.cdf(np.mean([data(m)[0][:I9].mean() for m in PHASES]))
k_ = (1 - np.exp(-50 * pd_base)) / (1 - np.exp(-50))
rho_b = 0.12 * k_ + 0.24 * (1 - k_)
pr(f"\n## 7. Vasicek reading: base PD {pd_base * 100:.2f}%, Basel corporate rho at that PD {rho_b:.3f}")
pr("  common probit shift mu = sqrt(rho)/sqrt(1-rho) * (fall of the systematic factor, in SD)")
for rho in (0.12, rho_b, 0.24):
    dz = M["mu"] * np.sqrt(1 - rho) / np.sqrt(rho)
    pr(f"  rho {rho:.3f}: systematic factor fell by {ci(dz, '.2f')} SD")
print("done")
