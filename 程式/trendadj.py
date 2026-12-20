"""Long-run company-registry outcome for the relief question (2012-2026, 8 groups).
Event study of dissolution rates on relief exposure, relative to base year 2017 (before the 2018-19
zombie-company cleanup), with and without an exposure-specific linear pre-trend; exact RI over 8! relabelings.
The trend is re-estimated inside every permutation, so the p-values account for the detrending step."""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent   # common.py and pretrend.py live next to this script
sys.path.insert(0, str(HERE))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

# ---- registry mapping (same as pretrend.py)
src = open(HERE / "pretrend.py", encoding="utf-8").read()
ns = {}; exec("REG = {}" + src.split("REG = {}")[1].split("rows = []")[0], ns); REG = ns["REG"]
G8 = ["01", "02", "03", "04", "0506", "07", "08", "09"]
lab8 = {"01": "民生", "02": "金屬", "03": "非金", "04": "器械", "0506": "批零", "07": "電子", "08": "服務", "09": "營建"}
rows = []
for f in sorted((ROOT / "公司登記家數及實收資本額異動─按行業別分").glob("*.csv")):
    df = rd(f); df["行業別"] = df["行業別"].astype(str).str.strip(); df["g"] = df["行業別"].map(REG)
    df = df.dropna(subset=["g"])
    for c in ["上月底家數", "解散撤銷及廢止家數"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    a = df.groupby("g")[["上月底家數", "解散撤銷及廢止家數"]].sum(); a["year"] = int(f.stem[:4]); rows.append(a.reset_index())
R = pd.concat(rows); R = R[R.year >= 2012]
yr = R.groupby(["year", "g"]).agg(stock=("上月底家數", "mean"), diss=("解散撤銷及廢止家數", "sum"), n=("上月底家數", "size"))
diss = (yr["diss"] / yr["stock"] * 12 / yr["n"] * 100).unstack()[G8]
pr(f"months in last year ({diss.index[-1]}): {int(yr['n'].unstack().iloc[-1].iloc[0])}")

# ---- exposure (8 groups, 批發+零售 combined)
d = load(ROOT); N = d["N"]
code = dict(zip(IND, ["01", "02", "03", "04", "05", "06", "07", "08", "09"]))
N8 = N.rename(columns=code); N8["0506"] = N8["05"] + N8["06"]; N8 = N8[G8]
E8 = np.log(N8.loc[P("2021-12")] / N8.loc[P("2019-12")]) - np.log(N8.loc[P("2019-12")] / N8.loc[P("2017-12")])
z = E8.values.astype(float); z = (z - z.mean()) / z.std(ddof=0)
PM = perms(8); zc = z - z.mean(); den = zc @ zc; Zp = z[PM] - z[PM].mean(1, keepdims=True)

WIN = {"cleanup 2018-19": [2018, 2019], "relief 2020-21": [2020, 2021], "exit year 2022": [2022],
       "post 2023-25": [2023, 2024, 2025], "2026 (Jan-Oct)": [2026]}

def es(panel, base=2017, trend_years=None):
    years = list(panel.index); Dl = panel.sub(panel.loc[base], axis=1)
    Y = Dl.values                                         # T x 8
    Yc = Y - Y.mean(1, keepdims=True)
    B = Yc @ zc / den                                     # T
    Bp = Yc @ Zp.T / den                                  # T x M
    if trend_years:
        idx = [years.index(t) for t in trend_years]; s = np.array([t - base for t in trend_years], float)
        delta = B[idx] @ s / (s @ s); deltap = s @ Bp[idx] / (s @ s)
    else:
        delta, deltap = 0.0, np.zeros(Bp.shape[1])
    off = np.array([t - base for t in years], float)
    A = B - delta * off; Ap = Bp - np.outer(off, deltap)
    p = (np.abs(Ap) >= np.abs(A)[:, None] - 1e-12).mean(1)
    tab = pd.DataFrame({"slope": A, "p": p}, index=years)
    w = {}
    for k, ys in WIN.items():
        ii = [years.index(t) for t in ys if t in years]
        a = A[ii].mean(); ap = Ap[ii].mean(0); w[k] = (a, np.mean(np.abs(ap) >= abs(a) - 1e-12))
    return tab, pd.DataFrame(w, index=["slope", "p"]).T, delta

pr("## Exposure (8 groups):", " ".join(f"{lab8[g]}:{v:+.3f}" for g, v in zip(G8, E8.values)))
pr("\n## log dissolution rate by group (rate in % of company stock per year)")
pr(np.log(diss).rename(columns=lab8).round(3).to_string())
for scale, panel in [("log", np.log(diss)), ("level (pp)", diss)]:
    pr(f"\n================ {scale}: slope on 1 SD relief exposure, base 2017 ================")
    specs = [("A. no trend", None),
             ("B. exposure trend fit 2012-2017", [2012, 2013, 2014, 2015, 2016]),
             ("C. exposure trend fit 2012-2019 (incl. cleanup)", [2012, 2013, 2014, 2015, 2016, 2018, 2019]),
             ("D. exposure trend fit 2014-2017 (recent only)", [2014, 2015, 2016])]
    yearly = {}
    for nm, ty in specs:
        tab, win, delta = es(panel, 2017, ty)
        yearly[nm[:1]] = tab
        pr(f"\n-- {nm}: trend per year per 1 SD = {delta:+.4f}")
        pr(win.round(3).to_string())
    pr("\nyear-by-year slopes (p):")
    yy = pd.DataFrame({k: [f"{s:+.3f} ({p:.2f})" for s, p in zip(v['slope'], v['p'])] for k, v in yearly.items()}, index=yearly["A"].index)
    pr(yy.to_string())
