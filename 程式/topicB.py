"""Topic B: supply-chain network. Build 9x9 IO weights from DGBAS 110 (2021) 63-sector tables, then
QAP test of residual default co-movement, shock-propagation tests and placebo-network lag regressions."""
import sys, pathlib, xml.etree.ElementTree as ET, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
rng = np.random.default_rng(20261210)

def readxml(p):
    rows = [(o.findtext("INPUT_IO"), o.findtext("OUTPUT_IO"), float(o.findtext("ItemValue") or 0))
            for o in ET.parse(p).getroot().iter("OBS")]
    return pd.DataFrame(rows, columns=["row", "col", "v"]).pivot_table(index="row", columns="col", values="v", aggfunc="sum")

TR = readxml(ROOT / "經濟部指數" / "f110c16.xml")     # producer-price transactions (imports CIF), NT$ million
LD = readxml(ROOT / "經濟部指數" / "f110c23.xml")     # domestic Leontief inverse (I-D)
sec = sorted([c for c in TR.index if c[:2].isdigit() and "_" in c and "~" not in c], key=lambda s: int(s[:2]))
assert len(sec) == 63, len(sec)
Ztot = TR.loc[sec, sec].values
x = TR.loc[sec, "S1_國內生產總額"].values
x_chk = TR.loc["01~P5_投入合計", sec].values
pr(f"## 0. Table checks: max |output row - input col| / output = {np.max(np.abs(x - x_chk) / x):.2e}")
L = LD.loc[sec, sec].values
Ad = np.eye(63) - np.linalg.inv(L)
Ad[np.abs(Ad) < 1e-12] = 0
pr(f"min domestic coefficient = {Ad.min():.2e} (should be ~0); total intermediate use 2021 = {Ztot.sum()/1e6:.1f} 兆元")
Zd = Ad * x[None, :]
pr(f"domestic share of intermediate inputs = {Zd.sum() / Ztot.sum():.3f}; cells where Zd > Ztot*1.01: {(Zd > Ztot * 1.01 + 1).sum()}")

MAP = {}
for k, g in [((6, 7, 8, 9, 10, 11, 29, 30), "01民生必需品製造業"), ((21, 22), "02金屬製造業"),
             ((12, 13, 14, 15, 16, 17, 18, 19, 20), "03非金屬製造業"), ((25, 26, 27, 28), "04器械業"),
             ((36,), "05批發業"), ((37,), "06零售業"), ((23, 24), "07電子製造業"),
             ((34, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 53, 54, 55, 57, 58, 59, 60, 61, 63), "08服務業"),
             ((35, 51), "09營建業")]:
    for i in k: MAP[i] = g
grp = [MAP.get(int(s[:2]), "99其他") for s in sec]
NODES = IND + ["99其他"]
G = pd.get_dummies(pd.Series(grp)).reindex(columns=NODES, fill_value=0).values.astype(float)   # 63 x 10
Zg = G.T @ Zd @ G; Ztg = G.T @ Ztot @ G; xg = G.T @ x
exp_ = TR.loc[sec, "C5_商品及服務輸出"].values @ G
C1 = TR.loc[sec, "C1_民間消費"].values @ G; C3 = TR.loc[sec, "C3_固定資本形成"].values @ G
inp_tot = Ztot.sum(0) @ G                          # all intermediate inputs (domestic + imported) of each group
lab = [n[2:4] if n != "99其他" else "其他" for n in NODES]
pr("\n## 1. Group totals (2021, NT$ 兆)")
info = pd.DataFrame({"output": xg / 1e6, "export/output": exp_ / xg, "privcons/output": C1 / xg, "GFCF/output": C3 / xg,
                     "domestic_input/output": Zg.sum(0) / xg, "imported_input/output": (inp_tot - Zg.sum(0)) / xg},
                    index=lab)
pr(info.round(3).to_string())
pr("63-sector members of 99其他: " + ", ".join(s for s, g in zip(sec, grp) if g == "99其他"))

n9 = 9
Z9 = Zg[:n9, :n9].copy(); np.fill_diagonal(Z9, 0)
sup = Zg[:, :n9] / inp_tot[None, :n9]      # share of j's total intermediate inputs bought domestically from i (rows: supplier i incl. 其他)
cus = Zg[:n9, :] / xg[:n9, None]           # share of i's output sold to j as intermediate (cols: customer j incl. 其他)
pr("\n## 2a. Supplier matrix: % of column-industry's intermediate inputs bought from row-industry (domestic only)")
pr(pd.DataFrame(sup * 100, index=lab, columns=lab[:n9]).round(1).to_string())
pr("\n## 2b. Customer matrix: % of row-industry's output sold to column-industry as intermediate input")
cdf = pd.DataFrame(cus * 100, index=lab[:n9], columns=lab).round(1)
cdf["final+exp"] = (100 - cus.sum(1) * 100).round(1)
pr(cdf.to_string())
links = []
for i in range(n9):
    for j in range(n9):
        if i != j:
            links.append((lab[i], lab[j], Zg[i, j] / 1e3, sup[i, j] * 100, cus[i, j] * 100))
lk = pd.DataFrame(links, columns=["supplier", "customer", "flow_億x10", "%cust_inputs", "%supp_output"]).sort_values("flow_億x10", ascending=False)
pr("\n## 2c. Top 15 off-diagonal domestic flows among the 9 JCIC industries (flow in NT$ 10億)")
pr(lk.head(15).round(2).to_string(index=False))

# row-normalised network weights (off-diagonal, 9 nodes)
W_sup = Z9.T / Z9.T.sum(1, keepdims=True)    # W_sup[j, i]: weight of supplier i for industry j
W_cus = Z9 / Z9.sum(1, keepdims=True)        # W_cus[i, j]: weight of customer j for industry i
S_link = (Z9 + Z9.T) / (xg[:n9, None] + xg[None, :n9])   # symmetric link intensity
S_max = np.maximum(np.maximum(sup[:n9, :n9], sup[:n9, :n9].T), np.maximum(cus[:, :n9], cus[:, :n9].T)); np.fill_diagonal(S_max, 0)

# ---------------------------------------------------------------- 3. QAP: residual default co-movement vs IO links
d = load(ROOT); DR = d["DR"]; Y = probit(DR)
def twoway(Y):
    return Y.sub(Y.mean(0), axis=1).sub(Y.mean(1), axis=0) + Y.values.mean()
R_lev = twoway(Y).corr().values
Y12 = (Y - Y.shift(12)).dropna()
R_chg = twoway(Y12).corr().values
iu = np.triu_indices(n9, 1)
PM = perms(n9)
def qap_mats(Mx):
    """all 9! simultaneous row/col relabelings of Mx, upper triangle -> (M, 36)"""
    return Mx[PM[:, :, None], PM[:, None, :]][:, iu[0], iu[1]]
def corr_rows(A, b):
    Ac = A - A.mean(1, keepdims=True); bc = b - b.mean()
    return (Ac @ bc) / (np.sqrt((Ac ** 2).sum(1)) * np.sqrt((bc ** 2).sum()))
ex_share = exp_[:n9] / xg[:n9]; pc_share = C1[:n9] / xg[:n9]
X_exp = -np.abs(ex_share[:, None] - ex_share[None, :])      # export-orientation similarity
X_pc = -np.abs(pc_share[:, None] - pc_share[None, :])        # consumer-demand similarity
pr("\n## 3. QAP (all 9! node relabelings): corr of residual default correlations with pair characteristics")
for rn, R in [("levels", R_lev), ("12m changes", R_chg)]:
    r_ = R[iu]
    for xn, Mx in [("IO link (sym flow/output)", S_link), ("IO link (max share)", S_max),
                   ("export similarity", X_exp), ("consumer-demand similarity", X_pc)]:
        obs = np.corrcoef(Mx[iu], r_)[0, 1]
        dist = corr_rows(qap_mats(Mx), r_)
        pr(f"  [{rn:11s}] {xn:28s} r={obs:+.3f}  QAP p={np.mean(np.abs(dist) >= abs(obs) - 1e-12):.3f}")
    # partial: IO link controlling export similarity (Freedman-Lane style: residualise R on control, permute IO)
    for xn, Mx in [("IO link (sym) | export sim", S_link), ("IO link (max) | export sim", S_max)]:
        C = np.column_stack([np.ones(36), X_exp[iu]]); Mp = np.eye(36) - C @ np.linalg.pinv(C)
        e_r = Mp @ r_; e_s = Mp @ Mx[iu]
        obs = np.corrcoef(e_s, e_r)[0, 1]
        A = qap_mats(Mx) @ Mp.T
        dist = corr_rows(A, e_r)
        pr(f"  [{rn:11s}] {xn:28s} partial r={obs:+.3f}  QAP p={np.mean(np.abs(dist) >= abs(obs) - 1e-12):.3f}")

# ---------------------------------------------------------------- 4. shock propagation (cross-section, exact RI)
pr("\n## 4. Shock propagation: own exposure vs network exposure (exact RI permuting the shock across industries)")
E1 = d["E1"].values
lab_h = lambda t: f"{t.year}H{1 if t.month <= 6 else 2}"
H = Y.loc[:P("2025-06")].groupby([lab_h(t) for t in Y.loc[:P("2025-06")].index]).mean()
Hpp = DR.loc[:P("2025-06")].groupby([lab_h(t) for t in DR.loc[:P("2025-06")].index]).mean()
post = ["2022H2", "2023H1", "2023H2", "2024H1", "2024H2", "2025H1"]
dpost_pr = (H.loc[post].mean() - H.loc["2021H1"]).values
dpost_pp = (Hpp.loc[post].mean() - Hpp.loc["2021H1"]).values
def two_reg(own, net, y):
    X = np.column_stack([np.ones(len(y)), own, net]); return np.linalg.lstsq(X, y, rcond=None)[0]
def prop_test(shock, Wm, y, name):
    b = two_reg(shock, Wm @ shock, y)
    bs = np.array([two_reg(shock[p], Wm @ shock[p], y) for p in PM])
    p_own = np.mean(np.abs(bs[:, 1]) >= abs(b[1]) - 1e-12); p_net = np.mean(np.abs(bs[:, 2]) >= abs(b[2]) - 1e-12)
    r_net = np.corrcoef(shock, Wm @ shock)[0, 1]
    pr(f"  {name:48s} own={b[1]:+.3f}(p={p_own:.2f})  network={b[2]:+.3f}(p={p_net:.2f})  corr(own,net)={r_net:+.2f}")
for yn, y in [("dPOST probit", dpost_pr), ("dPOST pp", dpost_pp)]:
    prop_test(E1, W_sup, y, f"relief E1 via suppliers -> {yn}")
    prop_test(E1, W_cus, y, f"relief E1 via customers -> {yn}")
pr("  network exposure values (E1 via suppliers / via customers):")
pr("  " + "  ".join(f"{l}:{a:+.3f}/{b:+.3f}" for l, a, b in zip(lab, W_sup @ E1, W_cus @ E1)))

# export-demand exposure: direct export share vs indirect (via domestic customers that export)
ind_exp = cus[:, :n9] @ ex_share                           # share of own output that ends up in customers' exports (1 step)
win = {"2022H2-23 export slump": (["2022H2", "2023H1"], ["2021H1", "2021H2"]),
       "2025 tariff (cohorts 25/4-6 vs 23H2-24H1)": None}
Ym = Y.copy()
tariff = (Ym.loc[P("2025-04"):P("2025-07")].mean() - Ym.loc[P("2023-07"):P("2024-03")].mean()).values
slump = (H.loc[["2022H2", "2023H1"]].mean() - H.loc[["2021H1", "2021H2"]].mean()).values
pr("\n  export exposure: direct export share / indirect (1-step via customers' exports)")
pr("  " + "  ".join(f"{l}:{a:.2f}/{b:.3f}" for l, a, b in zip(lab, ex_share, ind_exp)))
for yn, y in [("export slump (22H2-23H1 vs 21)", slump), ("2025 tariff (25/4-7 vs 23/7-24/3)", tariff)]:
    b = two_reg(ex_share, ind_exp, y)
    bs = np.array([two_reg(ex_share[p], ind_exp[p], y) for p in PM])
    pr(f"  {yn:36s} direct={b[1]:+.3f}(p={np.mean(np.abs(bs[:,1]) >= abs(b[1]) - 1e-12):.2f})  "
       f"indirect={b[2]:+.3f}(p={np.mean(np.abs(bs[:,2]) >= abs(b[2]) - 1e-12):.2f})  y=" +
       " ".join(f"{l}:{v:+.3f}" for l, v in zip(lab, y)))

# ---------------------------------------------------------------- 5. lagged network regression vs placebo networks
pr("\n## 5. y_jt = a_j + g_t + rho*y_j,t-12 + beta*(W y)_j,t-12 ; placebo = 20,000 random relabelings of W")
Yv = Y.values                                        # T x 9
T = Yv.shape[0]; k = 12
def fit(Wm):
    WY = Yv @ Wm.T                                   # (W y)_t for all t
    yy, yl, wl = Yv[k:], Yv[:-k], WY[:-k]
    def dm(A):
        return A - A.mean(0) - A.mean(1, keepdims=True) + A.mean()
    yy, yl, wl = dm(yy).ravel(), dm(yl).ravel(), dm(wl).ravel()
    X = np.column_stack([yl, wl]); b = np.linalg.lstsq(X, yy, rcond=None)[0]
    return b
for wn, Wm in [("supplier W (upstream distress -> downstream)", W_sup), ("customer W (downstream distress -> upstream)", W_cus)]:
    b = fit(Wm)
    pl = np.array([fit(Wm[p][:, p]) for p in (rng.permutation(n9) for _ in range(20000))])
    pr(f"  {wn:46s} rho={b[0]:+.3f} beta={b[1]:+.3f}  placebo p(|beta|)={np.mean(np.abs(pl[:,1]) >= abs(b[1])):.3f}  "
       f"placebo beta mean={pl[:,1].mean():+.3f} sd={pl[:,1].std():.3f}")
pr(f"  obs per industry = {T-k}; months {Y.index[k]}..{Y.index[-1]}")
