"""Topic A: relief exit. Corrected exit measures + event study with exact RI."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
d = load(ROOT); N, DR, Q1, E1 = d["N"], d["DR"], d["Q1"], d["E1"]
S = lambda s: s.rename(index=SHORT)
PM9 = perms(9); PM8 = perms(8)

# ---------------------------------------------------------------- 1. exit decomposition
pr("## 1. Borrower-stock exit decomposition (2022/7 -> 2025/7)")
peak = N.loc[P("2020-01"):P("2025-07")].idxmax()
N22, N25 = N.loc[P("2022-07")], N.loc[P("2025-07")]
dflt = sum(N.loc[P(t)] * DR.loc[P(t)] / 100 for t in ("2022-07", "2023-07", "2024-07"))
tab = pd.DataFrame({"peak": peak.astype(str), "N_2022/7": N22, "N_2025/7": N25,
                    "net_exit%": (N22 - N25) / N22 * 100, "default_exit%": dflt / N22 * 100})
tab["nondefault_net_exit%"] = tab["net_exit%"] - tab["default_exit%"]
tab["E1"] = E1
pr(S(tab).round(2).to_string())

# ---------------------------------------------------------------- 2. registration (company dissolutions)
REG = {}
for k in ["食品製造業", "飲料製造業", "菸草製造業", "紡織業", "成衣及服飾品製造業", "皮革、毛皮及其製品製造業",
          "木竹製品製造業", "家具製造業", "其他製造業"]: REG[k] = "01"
for k in ["基本金屬製造業", "金屬製品製造業"]: REG[k] = "02"
for k in ["紙漿、紙及紙製品製造業", "印刷及資料儲存媒體複製業", "石油及煤製品製造業", "化學材料製造業", "化學製品製造業",
          "藥品製造業", "藥品及醫用化學製品製造業", "橡膠製品製造業", "塑膠製品製造業", "非金屬礦物製品製造業"]: REG[k] = "03"
for k in ["電力設備製造業", "機械設備製造業", "汽車及其零件製造業", "其他運輸工具製造業", "其他運輸工具及其零件製造業",
          "產業用機械設備維修及安裝業"]: REG[k] = "04"
REG["批發及零售業"] = "0506"
for k in ["電子零組件製造業", "電腦、電子產品及光學製品製造業"]: REG[k] = "07"
for k in ["運輸及倉儲業", "住宿及餐飲業", "資訊及通訊傳播業", "出版、影音製作、傳播及資通訊服務業", "出版影音及資通訊業",
          "專業、科學及技術服務業", "支援服務業", "教育服務業", "教育業", "醫療保健及社會工作服務業",
          "藝術、娛樂及休閒服務業", "其他服務業", "用水供應及污染整治業"]: REG[k] = "08"
for k in ["營造業", "營建工程業", "不動產業"]: REG[k] = "09"
rows = []
for f in sorted((ROOT / "公司登記家數及實收資本額異動─按行業別分").glob("*.csv")):
    df = rd(f); df["行業別"] = df["行業別"].astype(str).str.strip()
    df["g"] = df["行業別"].map(REG); df = df.dropna(subset=["g"])
    for c in ["上月底家數", "新設立家數", "解散撤銷及廢止家數"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    agg = df.groupby("g")[["上月底家數", "新設立家數", "解散撤銷及廢止家數"]].sum()
    agg["t"] = P(f"{f.stem[:4]}-{f.stem[4:]}"); rows.append(agg.reset_index())
R = pd.concat(rows)
G8 = ["01", "02", "03", "04", "0506", "07", "08", "09"]
def rate(col, a, b):
    s = R[(R.t >= P(a)) & (R.t <= P(b))].groupby("g")[[col, "上月底家數"]].sum()
    return (s[col] / s["上月底家數"] * 1200).reindex(G8)   # annualised, % of stock
reg = pd.DataFrame({"diss_pre(17-19)": rate("解散撤銷及廢止家數", "2017-01", "2019-12"),
                    "diss_relief(20/4-22/6)": rate("解散撤銷及廢止家數", "2020-04", "2022-06"),
                    "diss_post(22/7-25/6)": rate("解散撤銷及廢止家數", "2022-07", "2025-06"),
                    "new_pre": rate("新設立家數", "2017-01", "2019-12"),
                    "new_relief": rate("新設立家數", "2020-04", "2022-06")})
reg["suppress"] = reg["diss_relief(20/4-22/6)"] - reg["diss_pre(17-19)"]
reg["catchup"] = reg["diss_post(22/7-25/6)"] - reg["diss_pre(17-19)"]
reg["excess_new"] = reg["new_relief"] - reg["new_pre"]
pr("\n## 2. Company registry (annualised % of company stock), 批發+零售 combined")
pr(reg.round(2).to_string())
pr("monthly total dissolutions, 6-month sums (all mapped groups):")
tot = R.groupby("t")["解散撤銷及廢止家數"].sum()
pr(tot.groupby(tot.index.year).sum().loc[2016:].to_string())

# 8-group versions of JCIC measures (combine 05+06 with borrower weights)
def to8(s, w=None):
    s = S(s); s.index = ["01", "02", "03", "04", "05", "06", "07", "08", "09"]
    if w is None:
        v = s.copy(); v["0506"] = np.nan
    else:
        w = S(w); w.index = s.index; v = s.copy(); v["0506"] = (s["05"] * w["05"] + s["06"] * w["06"]) / (w["05"] + w["06"])
    return v.drop(["05", "06"]).reindex(G8)
N8 = N.copy(); N8["0506"] = N8["05批發業"] + N8["06零售業"]
E1_8 = to8(E1); E1_8["0506"] = (np.log(N8["0506"][P("2021-12")] / N8["0506"][P("2019-12")])
                               - np.log(N8["0506"][P("2019-12")] / N8["0506"][P("2017-12")]))

# ---------------------------------------------------------------- 3. composition tests
pr("\n## 3. Composition: exit vs change in score Q1 (exact RI, two-sided)")
dQ1a = Q1.loc[P("2025-07")] - Q1.loc[P("2022-07")]
dQ1b = Q1.loc[P("2025-07")] - Q1.loc[P("2021-01")]
for nm, x in [("net_exit%", tab["net_exit%"]), ("default_exit%", tab["default_exit%"]),
              ("nondefault_net_exit%", tab["nondefault_net_exit%"]), ("E1", E1)]:
    for qn, q in [("dQ1 22/7->25/7", dQ1a), ("dQ1 21/1->25/7", dQ1b)]:
        r, p = ri_corr(x.values, q.values, PM9); pr(f"  {nm:22s} vs {qn}: r={r:+.3f} p={p:.3f}")
w = N.loc[P("2022-07")]
for nm, x in [("catchup(reg)", reg["catchup"]), ("suppress(reg)", reg["suppress"]), ("excess_new(reg)", reg["excess_new"])]:
    q = to8(dQ1a, w); r, p = ri_corr(x.values, q.values, PM8); pr(f"  {nm:22s} vs dQ1 22/7->25/7 (8 grp): r={r:+.3f} p={p:.3f}")
for nm, x in [("suppress(reg)", reg["suppress"]), ("catchup(reg)", reg["catchup"]), ("excess_new(reg)", reg["excess_new"])]:
    r, p = ri_corr(E1_8.values, x.values, PM8); pr(f"  E1 vs {nm:18s} (8 grp): r={r:+.3f} p={p:.3f}")

# ---------------------------------------------------------------- 4. event study
pr("\n## 4. Event study: slope of (half-year mean DR - 2021H1 mean) on standardised E1; exact RI p")
DRp = probit(DR)
lab = lambda t: f"{t.year}H{1 if t.month <= 6 else 2}"
# control = pre-determined baseline risk level (2021H1 mean probit DR); activity index is 0 for 服務/營建 so not usable
ctrl = DRp.loc[P("2021-01"):P("2021-06")].mean().reindex(IND).values

def es(Y, keep):
    H = Y.loc[:P("2025-06")].groupby([lab(t) for t in Y.loc[:P("2025-06")].index]).mean()
    D = (H - H.loc["2021H1"]).drop("2021H1")
    post = (H.loc[["2022H2", "2023H1", "2023H2", "2024H1", "2024H2", "2025H1"]].mean() - H.loc["2021H1"]).rename("POST")
    D = pd.concat([D, post.to_frame().T])
    cols = [c for c in IND if c in keep]
    z = E1[cols].values; z = (z - z.mean()) / z.std(ddof=0)
    Dm = D[cols].T.values
    PM = PM9 if len(cols) == 9 else PM8
    b, p = ri_slope_paths(z, Dm, PM)
    return D.index, b, p, z, Dm, PM

def es_ctrl(z, Dm, c, PM):
    C = np.column_stack([np.ones_like(c), c]); M = np.eye(len(c)) - C @ np.linalg.pinv(C)
    # Freedman-Lane: permute residuals of the reduced model D ~ 1 + c (robust when z and c are collinear)
    zr = M @ z; b = zr @ Dm / (zr @ zr)
    Eres = M @ Dm
    bp = zr[PM] @ Eres / (zr @ zr)
    return b, (np.abs(bp) >= np.abs(b) - 1e-12).mean(0)

for scale, Y in [("pp", DR), ("probit", DRp)]:
    for samp, keep in [("all 9", IND), ("ex 營建", IND[:-1])]:
        idx, b, p, z, Dm, PM = es(Y, keep)
        line = "  ".join(f"{k}:{bb:+.3f}({pp:.2f})" for k, bb, pp in zip(idx, b, p))
        pr(f"[{scale:6s}|{samp}] {line}")
        if samp == "all 9":
            bc, pc = es_ctrl(z, Dm, ctrl, PM)
            line = "  ".join(f"{k}:{bb:+.3f}({pp:.2f})" for k, bb, pp in zip(idx, bc, pc))
            pr(f"[{scale:6s}|+baseDR] {line}")
pr("\nbaseline DR 2021H1 (pp) and POST change by industry:")
H = DR.loc[:P("2025-06")].groupby([lab(t) for t in DR.loc[:P("2025-06")].index]).mean()
Hp = DRp.loc[:P("2025-06")].groupby([lab(t) for t in DRp.loc[:P("2025-06")].index]).mean()
post_rows = ["2022H2", "2023H1", "2023H2", "2024H1", "2024H2", "2025H1"]
bt = pd.DataFrame({"E1": E1, "DR_2021H1": H.loc["2021H1"], "dPOST_pp": H.loc[post_rows].mean() - H.loc["2021H1"],
                   "ratio": H.loc[post_rows].mean() / H.loc["2021H1"], "dPOST_probit": Hp.loc[post_rows].mean() - Hp.loc["2021H1"],
                   })
pr(S(bt).round(3).to_string())
r, p = ri_corr(bt["DR_2021H1"].values, bt["dPOST_pp"].values, PM9); pr(f"baseline DR vs dPOST_pp: r={r:+.3f} p={p:.3f}")
r, p = ri_corr(bt["E1"].values, bt["DR_2021H1"].values, PM9); pr(f"E1 vs baseline DR: r={r:+.3f} p={p:.3f}")
# common-factor share of the post increase
dp = bt["dPOST_probit"]; pr(f"probit POST change: mean={dp.mean():.3f} sd={dp.std(ddof=0):.3f} min={dp.min():.3f} max={dp.max():.3f}")

pr("\n## 5. Single-factor benchmark: one common probit shift for all industries")
base_p = Hp.loc["2021H1"]; post_p = Hp.loc[post_rows].mean()
post_pp = H.loc[post_rows].mean()
grid = np.linspace(0, 0.5, 5001)
sse = [((norm.cdf(base_p + g) * 100 - post_pp) ** 2).sum() for g in grid]
delta = grid[int(np.argmin(sse))]
pred = norm.cdf(base_p + delta) * 100 - H.loc["2021H1"]
act_ = post_pp - H.loc["2021H1"]
bench = pd.DataFrame({"E1": E1, "actual_dpp": act_, "pred_common_shift": pred, "resid": act_ - pred})
pr(f"best common probit shift delta={delta:.3f}; R2 of predicted vs actual pp change across industries = "
   f"{1 - ((act_ - pred) ** 2).sum() / ((act_ - act_.mean()) ** 2).sum():.3f}")
pr(S(bench).round(3).to_string())
r, p = ri_corr(bench["E1"].values, bench["resid"].values, PM9); pr(f"E1 vs residual (all 9): r={r:+.3f} p={p:.3f}")
r, p = ri_corr(bench["E1"].values[:-1], bench["resid"].values[:-1], PM8); pr(f"E1 vs residual (ex 營建): r={r:+.3f} p={p:.3f}")
r, p = ri_corr(bench["pred_common_shift"].values, bench["actual_dpp"].values, PM9); pr(f"pred vs actual: r={r:+.3f} p={p:.3f}")
