"""Shared loaders for the two topic analyses (relief exit / network spillover)."""
import itertools, pathlib, numpy as np, pandas as pd
from scipy.stats import norm

IND = ["01民生必需品製造業", "02金屬製造業", "03非金屬製造業", "04器械業", "05批發業",
       "06零售業", "07電子製造業", "08服務業", "09營建業"]
SHORT = {c: c[2:4] for c in IND}
OLD = {"01民生必需品製造業": "01民生必需品製造業", "02金屬製造業": "02金屬製造業", "03非金屬製造業": "03非金屬製造業",
       "04紙印刷業": "03非金屬製造業", "05器械業": "04器械業", "06批發業": "05批發業", "07零售業": "06零售業",
       "08電子製造業": "07電子製造業", "09服務業": "08服務業", "10營建業": "09營建業"}
P = lambda s: pd.Period(s, "M")


def rd(p):
    for e in ("utf-8-sig", "cp950"):
        try:
            return pd.read_csv(p, encoding=e)
        except Exception:
            pass
    raise IOError(p)


def T(df):
    return pd.PeriodIndex(pd.to_datetime(dict(year=df["年"].astype(int), month=df["月"].astype(int), day=1)), freq="M")


def harmonize(df, valcols):
    df = df.copy(); df["t"] = T(df)
    df = df[df["t"] >= P("2016-07")]
    old = df["t"] < P("2020-07")
    df.loc[old, "ind"] = df.loc[old, "產業別"].map(OLD)
    df.loc[~old, "ind"] = df.loc[~old, "產業別"].where(df.loc[~old, "產業別"].isin(IND))
    df = df.dropna(subset=["ind"])
    return df.groupby(["t", "ind"])[valcols].sum().reset_index()


JCIC = "企業金融之整體及各產業別違約率及信用評分統計數據"     # non-public JCIC files (see that folder's README)


class _Loaded(dict):
    """load() result; asking for DR / Q1 without the non-public JCIC files gives a clear error, so the
    public-data analyses (borrower counts, exposure, pre-trend tests) still run without them"""
    def __missing__(self, k):
        raise FileNotFoundError(f"'{k}' needs the non-public JCIC files ban_default_industry.CSV / "
                                f"ban_score_industry.CSV in {JCIC}\\ (see the README there)")


def load(root):
    J = pathlib.Path(root) / JCIC
    O = pathlib.Path(root) / "OpenData"
    cl = harmonize(rd(O / "corporate_loan_industry.csv"), ["企業產業貸款總家數", "企業產業貸款總金額[仟元]"])
    N = cl.pivot(index="t", columns="ind", values="企業產業貸款總家數")[IND]
    E1 = np.log(N.loc[P("2021-12")] / N.loc[P("2019-12")]) - np.log(N.loc[P("2019-12")] / N.loc[P("2017-12")])
    out = _Loaded(N=N, E1=E1)
    if (J / "ban_default_industry.CSV").exists():
        di = rd(J / "ban_default_industry.CSV"); di["t"] = T(di)
        out["DR"] = di.pivot(index="t", columns="產業別", values="企業產業違約率")[IND] * 100
    if (J / "ban_score_industry.CSV").exists():
        si = rd(J / "ban_score_industry.CSV"); si["t"] = T(si)
        out["Q1"] = si.pivot(index="t", columns="產業別", values="企業產業信用評分第1四分位數")[IND]
    return out


def probit(df):
    return pd.DataFrame(norm.ppf(df / 100), index=df.index, columns=df.columns)


def perms(n):
    return np.array(list(itertools.permutations(range(n))))


def ri_corr(x, y, PM=None):
    """exact randomization inference for Pearson r between two length-n vectors"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    PM = perms(len(x)) if PM is None else PM
    obs = np.corrcoef(x, y)[0, 1]
    yy = y[PM]; xc = x - x.mean(); yc = yy - yy.mean(1, keepdims=True)
    r = (yc @ xc) / (np.sqrt((yc ** 2).sum(1)) * np.sqrt((xc ** 2).sum()))
    return obs, float((np.abs(r) >= abs(obs) - 1e-12).mean())


def ri_slope_paths(z, D, PM=None):
    """z: exposure (n,), D: (n, K) outcomes per period. returns slopes (K,) and exact two-sided p (K,)"""
    z = np.asarray(z, float); D = np.asarray(D, float)
    PM = perms(len(z)) if PM is None else PM
    zc = z - z.mean()
    obs = zc @ (D - D.mean(0)) / (zc @ zc)
    Zp = zc[PM]                                   # (M, n)
    sl = Zp @ (D - D.mean(0)) / (zc @ zc)         # (M, K)
    p = (np.abs(sl) >= np.abs(obs) - 1e-12).mean(0)
    return obs, p
