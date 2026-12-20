"""Descriptive table for the merged topic (research design sections 1.1, 2.2, 4.2, 4.3).
Per industry: 2021H1 and post-exit (2022/7-2025/6) default rates, their ratio, the probit change y_i,
relief exposure E1, borrower counts, and pre-COVID (2016-18) leverage and ROA from the annual OpenData files.
Also: correlations of the pre-COVID controls with E1 and with 2021H1 DR, overall default rate by year,
and the overall mean credit score range.
Usage: python desc.py <project root> <output txt>"""
import sys, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *

ROOT = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
pr = lambda *a: print(*a, file=out)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

d = load(ROOT); DR, N, E1 = d["DR"], d["N"], d["E1"]; Y = probit(DR)
pre, post = slice(P("2021-01"), P("2021-06")), slice(P("2022-07"), P("2025-06"))


def annual(fname, col):
    """Dec values by industry. The annual files switch to the new industry codes in 2019, so map by name."""
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    ind = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=ind).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]


A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]"); NI = annual("NI_AMT.csv", "淨利總和[仟元]")
lev = (D / A).loc[2016:2018].mean() * 100; roa = (NI / A).loc[2016:2018].mean() * 100

t = pd.DataFrame({
    "DR21H1_pct": DR.loc[pre].mean(), "DRpost_pct": DR.loc[post].mean(),
    "ratio": DR.loc[post].mean() / DR.loc[pre].mean(),
    "dprobit": Y.loc[post].mean() - Y.loc[pre].mean(),
    "E1": E1, "N_2019/12": N.loc[P("2019-12")], "N_2021/12": N.loc[P("2021-12")],
    "lev16_18": lev, "ROA16_18": roa}).reindex(IND)
t.index = [SHORT[c] for c in IND]
pr(t.round(3).to_string())
c = lambda a, b: np.corrcoef(a.reindex(IND), b.reindex(IND))[0, 1]
pr(f"corr(lev16_18, DR21H1)={c(lev, DR.loc[pre].mean()):+.3f}  corr(lev16_18, E1)={c(lev, E1):+.3f}  "
   f"corr(ROA16_18, E1)={c(roa, E1):+.3f}")
pr("borrowers during the relief wave, 2020-04 -> 2020-10: "
   + "  ".join(f"{SHORT[k]} {N.loc[P('2020-04'), k]:,.0f}->{N.loc[P('2020-10'), k]:,.0f}" for k in IND))

o = rd(ROOT / "企業金融之整體及各產業別違約率及信用評分統計數據" / "ban_default.CSV"); o["t"] = T(o)
s = o.set_index("t")["企業違約率"] * 100
pr(f"overall DR by year (%): {s.groupby(s.index.year).mean().round(3).to_dict()}  max: {s.idxmax()} {s.max():.4f}")
pr(f"months: {s.index.min()} {s.index.max()}")
sc = rd(ROOT / "企業金融之整體及各產業別違約率及信用評分統計數據" / "ban_score.CSV"); sc["t"] = T(sc)
m = sc.set_index("t")["企業信用評分平均數"]
pr(f"overall mean score: min {m.min():.1f} max {m.max():.1f}  ({m.index.min()} to {m.index.max()})")

# JCIC's reply to the team: in 2022/08 the definition of the risk factors behind the score was adjusted slightly,
# which raised scores; the relative assessment across industries is unaffected. Jump = the 2022/08 change minus the
# mean of the 2022/07 and 2022/09 changes (same rule as the climate study's build_panel.py), removed from 2022/08 on.
J8 = P("2022-08"); m = m.sort_index(); dm = m.diff()
jump = dm[J8] - (dm[J8 - 1] + dm[J8 + 1]) / 2
other = dm.drop(J8).dropna()
adj = m - np.where(m.index >= J8, jump, 0.0)
pr(f"\n2022/08 score redefinition: overall mean jump {jump:.2f} (other monthly changes: sd {other.std():.2f}, "
   f"max |change| {other.abs().max():.2f})")
pr(f"overall mean score without the jump: min {adj.min():.1f} max {adj.max():.1f}; "
   f"annual {adj.groupby(adj.index.year).mean().round(1).to_dict()}")
si = rd(ROOT / "企業金融之整體及各產業別違約率及信用評分統計數據" / "ban_score_industry.CSV"); si["t"] = T(si)
q = si.pivot(index="t", columns="產業別", values="企業產業信用評分平均數")[IND].sort_index(); dq = q.diff()
jq = (dq.loc[J8] - (dq.loc[J8 - 1] + dq.loc[J8 + 1]) / 2).rename(index=SHORT)
pr(f"industry mean-score jumps: {jq.round(1).to_dict()}; rank corr of industry mean scores 2022/07 vs 2022/08: "
   f"{q.loc[J8 - 1].rank().corr(q.loc[J8].rank()):.3f}")
