"""Pre-trend tests for the relief-exposure design using series that exist before 2021:
(1) company dissolution rate by industry group (MOEA registry, 2012-2025, 8 groups: 批發+零售 combined)
(2) industry ROA and leverage (JCIC OpenData, 2012-2024, 9 industries).
Year-by-year slopes on standardised exposure relative to base year 2019, exact RI p and 95% CI,
plus joint pre-period tests."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
d = load(ROOT); N, E1 = d["N"], d["E1"]

# ---------------------------------------------------------------- exposures
def e1(n):
    return np.log(n[P("2021-12")] / n[P("2019-12")]) - np.log(n[P("2019-12")] / n[P("2017-12")])
G8 = ["01", "02", "03", "04", "0506", "07", "08", "09"]
code = dict(zip(IND, ["01", "02", "03", "04", "05", "06", "07", "08", "09"]))
N8 = N.rename(columns=code); N8["0506"] = N8["05"] + N8["06"]; N8 = N8[G8]
E8 = pd.Series({g: e1(N8[g]) for g in G8})
std = lambda v: (v - v.mean()) / v.std(ddof=0)

# ---------------------------------------------------------------- registry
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
    df = rd(f); df["行業別"] = df["行業別"].astype(str).str.strip(); df["g"] = df["行業別"].map(REG)
    df = df.dropna(subset=["g"])
    for c in ["上月底家數", "解散撤銷及廢止家數", "新設立家數"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    a = df.groupby("g")[["上月底家數", "解散撤銷及廢止家數", "新設立家數"]].sum()
    a["year"] = int(f.stem[:4]); rows.append(a.reset_index())
R = pd.concat(rows); R = R[(R.year >= 2012) & (R.year <= 2025)]
yr = R.groupby(["year", "g"]).agg(stock=("上月底家數", "mean"), diss=("解散撤銷及廢止家數", "sum"),
                                  new=("新設立家數", "sum"), n=("上月底家數", "size"))
diss = (yr["diss"] / yr["stock"] * 12 / yr["n"] * 100).unstack()[G8]     # % of stock per year
new = (yr["new"] / yr["stock"] * 12 / yr["n"] * 100).unstack()[G8]

# ---------------------------------------------------------------- fundamentals
def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]
A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
ROA, LEV = NI / A * 100, D / A * 100

# ---------------------------------------------------------------- tools
BASE = int(sys.argv[3]) if len(sys.argv) > 3 else 2019
def event(panel, expo, base=BASE, pre=None, grid=np.linspace(-3, 3, 1201)):
    pre = [t for t in range(2012, 2020) if t != base] if pre is None else list(pre)
    """panel: years x units; expo: units. slope of (y_t - y_base) on std(expo) per year, RI p, 95% CI; joint pre tests"""
    z = std(expo.reindex(panel.columns).values.astype(float)); n = len(z)
    PM = perms(n); zc = z - z.mean(); den = zc @ zc; Zp = z[PM] - z[PM].mean(1, keepdims=True)
    Dy = panel.sub(panel.loc[base], axis=1)
    res = {}
    for t in panel.index:
        if t == base: continue
        y = Dy.loc[t].values
        b = zc @ (y - y.mean()) / den; bp = Zp @ (y - y.mean()) / den
        p = np.mean(np.abs(bp) >= abs(b) - 1e-12)
        keep = []
        for tau in grid:
            yt = y - tau * z; bo = zc @ (yt - yt.mean()) / den; bq = Zp @ (yt - yt.mean()) / den
            if np.mean(np.abs(bq) >= abs(bo) - 1e-12) > 0.05: keep.append(tau)
        res[t] = (b, p, min(keep) if keep else np.nan, max(keep) if keep else np.nan)
    tab = pd.DataFrame(res, index=["slope", "p", "lo", "hi"]).T
    # joint test: sum of squared pre-period slopes
    pre = [t for t in pre if t in panel.index]
    Ypre = Dy.loc[pre].values.T                         # units x years
    B = zc @ (Ypre - Ypre.mean(0)) / den; Bp = Zp @ (Ypre - Ypre.mean(0)) / den
    p_joint = np.mean((Bp ** 2).sum(1) >= (B ** 2).sum() - 1e-12)
    # linear pre-trend: unit-specific OLS slope over pre years + base, correlated with exposure
    yrs = np.array(pre + [base], float); Yl = panel.loc[pre + [base]].values
    tr = ((yrs - yrs.mean()) @ (Yl - Yl.mean(0))) / ((yrs - yrs.mean()) @ (yrs - yrs.mean()))
    r, p_tr = ri_corr(z, tr, PM)
    return tab, p_joint, r, p_tr

def show(name, panel, expo, unit_lab, **kw):
    tab, pj, r, ptr = event(panel, expo, **kw)
    pr(f"\n### {name}")
    pr("levels by year:"); pr(panel.rename(columns=unit_lab).round(2).to_string())
    pr("slope on 1 SD exposure, relative to base year (exact RI p, 95% CI):")
    pr(tab.round(3).to_string())
    pr(f"joint pre-period test (sum of squared slopes, pre years): p={pj:.3f};  "
       f"unit linear pre-trend vs exposure: r={r:+.3f} p={ptr:.3f}")

lab8 = {"01": "民生", "02": "金屬", "03": "非金", "04": "器械", "0506": "批零", "07": "電子", "08": "服務", "09": "營建"}
pr("## Exposure E1 (8 groups, 批發+零售 combined):")
pr(E8.rename(index=lab8).round(3).to_string())
show("A1. Company dissolution rate (% of stock / yr), 8 groups", diss, E8, lab8)
show("A2. log dissolution rate, 8 groups", np.log(diss), E8, lab8, grid=np.linspace(-1, 1, 801))
show("A3. New company formation rate (% of stock / yr), 8 groups", new, E8, lab8)
# grid widened from +/-3 (2026-12-13): the 2021-2024 ROA CIs were truncated at +3.000; same 0.005 step
show("B1. Industry ROA (%), 9 industries", ROA, E1, SHORT, grid=np.linspace(-8, 8, 3201))
show("B2. Industry leverage (debt/asset, %), 9 industries", LEV, E1, SHORT, grid=np.linspace(-10, 10, 801))
