"""Report figures for the merged topic (common cycle / relief exit / supply chain).
Usage: python figures.py <project root> <output dir> [<analysis output dir>]
Data come from common.py; reported p-values, CIs and network shares are read from the analysis
outputs (default 輸出/*.txt next to this script; run run_all.ps1 first). Every estimate this script recomputes is checked
against those files, so the figures cannot silently drift from the tables.
Writes fig1..fig6 and figD1 (supplement D) as PNG (300 dpi) and SVG, plus figures_log.txt.
The figures contain numbers derived from the non-public JCIC data; JCIC agreed to their release in the replication package."""
import sys, re, pathlib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *

ROOT = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
TXT = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "輸出"
LOG = open(OUT / "figures_log.txt", "w", encoding="utf-8")
log = lambda *a: print(*a, file=LOG, flush=True)

# ---------------------------------------------------------------- style (reference palette, light mode, print)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, GRAY, SHADE, SHADE2 = "#257de0", "#b4b4b4", "#f0f0f0", "#f7f7f7"
DIV = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#d63b3c"])
W = 6.3   # full text width (16 cm), inches
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"], "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.unicode_minus": False, "savefig.dpi": 300, "svg.fonttype": "path", "figure.dpi": 100})


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig); log(f"saved {name}")


def read(name):
    return (TXT / f"{name}.txt").read_text(encoding="utf-8")


def grab(pattern, text, n=None):
    """first match (n=None) or all matches; fails loudly when the output format changed"""
    found = re.findall(pattern, text)
    assert found, f"pattern not found: {pattern}"
    return found if n is None else found[n]


def check(label, mine, reported, tol):
    ok = abs(mine - reported) <= tol
    log(f"check {label}: recomputed {mine:+.4f} vs reported {reported:+.4f} -> {'OK' if ok else 'MISMATCH'}")
    assert ok, label


def place_labels(ax, xs, ys, texts, size=7.5, avoid=()):
    """greedy direct labels: first candidate offset that overlaps no marker, no earlier label, no artist in
    `avoid` (e.g. the statistics text), and stays inside the axes"""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    xs, ys, texts = list(xs), list(ys), list(texts)
    allpts = ax.transData.transform(np.column_stack([xs, ys]))
    # points that nearly coincide (< 8 px apart) share one label, e.g. "非金、器械"
    groups, used = [], set()
    for i in range(len(xs)):
        if i in used: continue
        g = [i] + [j for j in range(i + 1, len(xs)) if j not in used and np.hypot(*(allpts[i] - allpts[j])) < 8]
        used.update(g); groups.append(g)
    xs = [np.mean([xs[j] for j in g]) for g in groups]; ys = [np.mean([ys[j] for j in g]) for g in groups]
    names = ["、".join(texts[j] for j in g) for g in groups]
    texts = names
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    taken = [Bbox.from_extents(px - 5, py - 5, px + 5, py + 5) for px, py in pts]
    taken += [a.get_window_extent(r).expanded(1.02, 1.05) for a in avoid]
    axbb = ax.get_window_extent(r)
    cands = [((5, 3), "left", "bottom"), ((5, -3), "left", "top"), ((-5, 3), "right", "bottom"),
             ((-5, -3), "right", "top"), ((0, 7), "center", "bottom"), ((0, -7), "center", "top"),
             ((9, 0), "left", "center"), ((-9, 0), "right", "center"),
             ((10, 9), "left", "bottom"), ((-10, 9), "right", "bottom"), ((10, -9), "left", "top"),
             ((-10, -9), "right", "top"), ((0, 12), "center", "bottom"), ((0, -12), "center", "top"),
             ((14, 0), "left", "center"), ((-14, 0), "right", "center")]
    # fallback: farther out with a thin leader line, which makes the link unambiguous
    leaders = [((20, 14), "left", "bottom"), ((-20, 14), "right", "bottom"), ((20, -14), "left", "top"),
               ((-20, -14), "right", "top"), ((0, 22), "center", "bottom"), ((0, -22), "center", "top")]
    cands = [(c, False) for c in cands] + [(c, True) for c in leaders]
    def gap(px, py, bb):      # distance from a point to a label box (display pixels)
        return np.hypot(max(bb.x0 - px, 0, px - bb.x1), max(bb.y0 - py, 0, py - bb.y1))
    # crowded points first, so they get the best spots
    crowd = [(np.hypot(*(pts - p).T) < 40).sum() for p in pts]
    for i in sorted(range(len(texts)), key=lambda i: -crowd[i]):
        best = None
        for k, (((dx, dy), ha, va), lead) in enumerate(cands):
            a = ax.annotate(texts[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=size, color=INK)
            bb = a.get_window_extent(r).expanded(1.04, 1.08); a.remove()
            inside = axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1
            own = gap(*pts[i], bb); cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            own_c = np.hypot(pts[i][0] - cx, pts[i][1] - cy)
            # a label that sits closer to another point than to its own would be read as that point's label;
            # "closer" by either the edge distance or the label-centre distance
            others = [(gap(*pts[j], bb), np.hypot(pts[j][0] - cx, pts[j][1] - cy)) for j in range(len(pts)) if j != i]
            closer = sum(g < own or c < own_c for g, c in others)
            tie = sum(own <= g < own + 5 for g, _ in others)
            cost = 1000 * (not inside) + 100 * sum(bb.overlaps(o) for o in taken) + k
            cost += 25 if lead else 60 * closer + 10 * tie
            if best is None or cost < best[0]:
                best = (cost, (dx, dy), ha, va, bb, lead)
        cost, (dx, dy), ha, va, bb, lead = best
        ax.annotate(texts[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=4) if lead else None)
        taken.append(bb)
        if lead:
            log(f"  label '{texts[i]}': leader line")
            continue
        near = texts[int(np.argmin([gap(*p, bb) for p in pts]))]
        log(f"  label '{texts[i]}': nearest point = '{near}'" + ("" if near == texts[i] else "  <-- CHECK")
            + (f"  cost {cost}" if cost >= 10 else ""))


def manual_labels(ax, xs, ys, names, offsets, size=6.5):
    """direct labels at hand-picked offsets (points); names joined by '、' share one label at their mean"""
    for key, (dx, dy) in offsets.items():
        idx = [names.index(n) for n in key.split("、")]
        x, y = np.mean([xs[i] for i in idx]), np.mean([ys[i] for i in idx])
        ha = "left" if dx > 0 else "right" if dx < 0 else "center"
        va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
        ax.annotate(key.replace("、", "、\n"), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=INK, zorder=4, linespacing=1.05, multialignment=ha if ha != "center" else "center",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    assert sorted(n for k in offsets for n in k.split("、")) == sorted(names), "every point needs a label"


def dots(ax, x, y, color=BLUE, s=30, **kw):
    ax.scatter(x, y, s=s, color=color, edgecolor="white", linewidth=1.2, zorder=3, **kw)


# ---------------------------------------------------------------- data
d = load(ROOT); DR, E1 = d["DR"], d["E1"]; Y = probit(DR); PM = perms(9)
NAMES = [SHORT[c] for c in IND]
B0, POST = slice(P("2021-01"), P("2021-06")), slice(P("2022-07"), P("2025-06"))
y = (Y.loc[POST].mean() - Y.loc[B0].mean()).reindex(IND).values
ypp = (DR.loc[POST].mean() - DR.loc[B0].mean()).reindex(IND).values
z = E1.reindex(IND).values; z = (z - z.mean()) / z.std(ddof=0)


def annual(fname, col):
    df = rd(ROOT / "OpenData" / fname); df = df[df["月"] == 12]
    m = df["產業別"].map(lambda s: s if s in IND else OLD.get(s))
    return df.assign(ind=m).dropna(subset=["ind"]).groupby(["年", "ind"])[col].sum().unstack()[IND]


A = annual("ASSET_AMT.csv", "資產總和[仟元]"); D = annual("DEBT_AMT.csv", "負債總和[仟元]")
lev = (D / A).loc[2016:2018].mean().reindex(IND).values
ONE = np.ones((9, 1)); CLEV = np.column_stack([np.ones(9), lev])


def fl(yv, C, grid):
    """slope on z controlling for C, Freedman-Lane exact RI p and test-inversion 95% CI (same as ctrl18.py)"""
    M = np.eye(9) - C @ np.linalg.pinv(C); zr = M @ z; den = zr @ zr; ZP = zr[PM] / den
    def pv(tau):
        e = M @ (yv - tau * z); return np.mean(np.abs(ZP @ e) >= abs(zr @ e / den) - 1e-12)
    keep = [t for t in grid if pv(t) > 0.05]
    return dict(b=zr @ (M @ yv) / den, p=pv(0), lo=min(keep), hi=max(keep), x=zr, y=M @ yv)


G_PROBIT, G_PP = np.linspace(-0.2, 0.2, 401), np.linspace(-0.5, 0.5, 1001)
r_pp, r_pr, r_lev = fl(ypp, ONE, G_PP), fl(y, ONE, G_PROBIT), fl(y, CLEV, G_PROBIT)
base_txt, ctrl_txt = read("base"), read("ctrl18")
for lab, r, pat in [("pp no control", r_pp, r"\[pp    \] base 2021H1\s+no control: ([-+\d.]+) p=([\d.]+) CI=\[([-+\d.]+),([-+\d.]+)\]"),
                    ("probit no control", r_pr, r"\[probit\] base 2021H1\s+no control: ([-+\d.]+) p=([\d.]+) CI=\[([-+\d.]+),([-+\d.]+)\]"),
                    ("probit + leverage 2016-18", r_lev, r"leverage 2016-2018: effect=([-+\d.]+) p=([\d.]+) CI=\[([-+\d.]+),([-+\d.]+)\]")]:
    rep = [float(v) for v in grab(pat, base_txt if "leverage" not in lab else ctrl_txt, 0)]
    for k, key, tol in [(0, "b", 0.0006), (1, "p", 0.006), (2, "lo", 0.0015), (3, "hi", 0.0015)]:
        check(f"{lab} {key}", r[key], rep[k], tol)

# ---------------------------------------------------------------- Figure 1: monthly default rates, probit scale
FULL = {"民生": "民生", "金屬": "金屬", "非金": "非金屬", "器械": "器械", "批發": "批發", "零售": "零售",
        "電子": "電子", "服務": "服務", "營建": "營建"}


# one fixed color per industry: the 8 reference categorical hues plus a dark neutral. Assigned so that industries
# whose lines run close together get the most distinguishable colors (scratch script assign_colors.py, 2026-12-13):
# every pair of lines with mean probit gap < 0.15 has OKLab dE >= 15 in normal vision; the 14 closest pairs keep
# dE >= 10 under protan/deutan/tritan simulation. Line-end labels are the second cue for the remaining pairs.
IND_COLOR = {"民生": "#f2a600", "金屬": "#ee7fac", "非金": "#008a17", "器械": "#4d4d4d", "批發": "#257de0",
             "零售": "#f47230", "電子": "#6a4ce2", "服務": "#00b894", "營建": "#ec4647"}


def spread(px, gap, lo, hi):
    """label positions (display px) at least `gap` apart, each crowded group centred on its members' targets
    (merge overlapping groups until none overlap), then kept inside [lo, hi]"""
    px = np.asarray(px, float); order = np.argsort(px); tgt = px[order]
    groups = [[i] for i in range(len(tgt))]
    pos = lambda g: tgt[g].mean() + (np.arange(len(g)) - (len(g) - 1) / 2) * gap
    merged = True
    while merged:
        merged = False
        for k in range(len(groups) - 1):
            if pos(groups[k])[-1] + gap > pos(groups[k + 1])[0]:
                groups[k] += groups.pop(k + 1); merged = True; break
    v = np.concatenate([pos(g) for g in groups])
    v += max(0, lo - v[0]) - max(0, v[-1] - hi)
    out = np.empty_like(v); out[order] = v
    return out


def fig1():
    Ym = Y.loc[P("2021-01"):]; t = Ym.index.to_timestamp(); mean = Ym.mean(1)
    ratio = DR.loc[POST].mean() / DR.loc[B0].mean()
    desc = read("desc")
    for c in IND:
        check(f"fig1 ratio {SHORT[c]}", ratio[c], float(grab(rf"(?m)^{SHORT[c]}\s+[\d.]+\s+[\d.]+\s+([\d.]+)", desc, 0)), 0.0006)
    ts = lambda s: pd.Period(s, "M").to_timestamp()
    fig, ax = plt.subplots(figsize=(W, 3.3))
    for c in IND:
        ax.plot(t, Ym[c], color=IND_COLOR[SHORT[c]], lw=1.4, zorder=3)
    # the mean: same width as the industry lines, told apart by ink colour and dashes, drawn on top so it is never
    # cut by crossing lines (a wide light band looked uneven where lines crossed it and at its end)
    ax.plot(t, mean, color=INK, lw=1.4, ls=(0, (4, 2)), zorder=4)
    ticks = [0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
    lo, hi = Ym.min().min() - 0.03, Ym.max().max() + 0.07
    ax.set_yticks([norm.ppf(v / 100) for v in ticks]); ax.set_yticklabels([f"{v:g}%" for v in ticks])
    ax.set_ylim(lo, hi)
    ax.axvspan(ts("2021-01"), ts("2021-07"), color=SHADE, zorder=0, lw=0)
    ax.axvspan(ts("2022-07"), ts("2025-07"), color=SHADE2, zorder=0, lw=0)
    ax.axvline(ts("2022-07"), color=INK2, lw=0.8, zorder=1)
    yt = hi - 0.015
    ax.text(ts("2021-04"), yt, "基期\n2021/1–6", ha="center", va="top", fontsize=7.5, color=INK2)
    ax.text(ts("2022-08"), yt, "紓困退場後（2022/7–2025/6）", ha="left", va="top", fontsize=7.5, color=INK2)
    ax.set_xlim(t[0] - pd.Timedelta(days=10), t[-1] + pd.Timedelta(days=165))
    ax.set_ylabel("未來 12 個月違約率（probit 刻度）")
    ax.set_xlabel("評分月份")
    ax.grid(axis="x", visible=False)
    # line-end labels: text in ink, identity carried by a short leader in the series color
    fig.canvas.draw()
    keys = [SHORT[c] for c in IND] + ["平均"]
    ends = np.array([Ym[c].iloc[-1] for c in IND] + [mean.iloc[-1]])
    xe = matplotlib.dates.date2num(t[-1])
    pix = ax.transData.transform(np.column_stack([np.full(len(ends), xe), ends]))[:, 1]
    bb = ax.get_window_extent()
    lab = spread(pix, gap=7.8 * fig.dpi / 72 * 1.2, lo=bb.y0 + 6, hi=bb.y1 - 6)
    ylab = ax.transData.inverted().transform(np.column_stack([np.zeros(len(lab)), lab]))[:, 1]
    x1, x2 = t[-1] + pd.Timedelta(days=10), t[-1] + pd.Timedelta(days=55)
    for k, ye, yl in zip(keys, ends, ylab):
        col = INK if k == "平均" else IND_COLOR[k]
        ax.plot([t[-1], x1, x2], [ye, ye, yl], color=col, lw=1.4, zorder=3, clip_on=False,
                ls=(0, (4, 2)) if k == "平均" else "-")     # leader continues its line: same width and dashes
        ax.text(x2 + pd.Timedelta(days=6), yl, "9 產業平均" if k == "平均" else FULL[k], va="center", ha="left",
                fontsize=7.8, color=INK)
    log("fig1: end-of-sample order (high to low): " + ", ".join(k for k, _ in sorted(zip(keys, ends), key=lambda p: -p[1]))
        + f"; mean probit {mean.iloc[0]:.3f} -> {mean.iloc[-1]:.3f}")
    save(fig, "fig1_產業違約率走勢")


# ---------------------------------------------------------------- Figure 2: three-layer decomposition
def fig2():
    l3 = read("layer3"); TSS = y @ y
    common = float(grab(r"common share=([\d.]+)%", l3, 0))
    check("common share", 9 * y.mean() ** 2 / TSS * 100, common, 0.06)
    rel_pt = 9 * r_lev["b"] ** 2 / TSS * 100; rel_up = 9 * r_lev["hi"] ** 2 / TSS * 100
    sar = grab(r"(supplier|customer|symmetric) W\s+rho=([-\d.]+)\s+explains [\d.]+% of industry-specific = ([\d.]+)% of total \| placebo median ([\d.]+)%.*?p=([\d.]+)", l3)
    sar_v = [float(s[2]) for s in sar]; sar_med = [float(s[3]) for s in sar]; sar_p = [float(s[4]) for s in sar]
    exp_b, exp_p = map(float, grab(r"indirect b=\+?([-\d.]+) \(p=([\d.]+)\)", l3, 0))
    exp_share = float(grab(r"indirect \(supply-chain\) part explains ([\d.]+)% of total", l3, 0))
    net = grab(r"(supplier|customer) W\s+network b=([-+\d.]+) \(p=([\d.]+)\); network part = ([\d.]+)% of total", l3)
    net_v = [float(s[3]) for s in net]; net_p = [float(s[2]) for s in net]
    log(f"fig2: common {common}%, relief point {rel_pt:.2f}% upper {rel_up:.2f}%, SAR {sar_v} (median {sar_med}, p {sar_p}), "
        f"export {exp_share}% p={exp_p}, relief via network {net_v} p {net_p}")

    fig = plt.figure(figsize=(W, 3.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.5, 2.6], hspace=0.42)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1])
    a0.barh(0, common, color=BLUE, height=0.7, edgecolor="white", linewidth=1.5)
    a0.barh(0, 100 - common, left=common, color=GRAY, height=0.7, edgecolor="white", linewidth=1.5)
    a0.text(2, 0, f"共同信用循環 {common:.1f}%", color="white", va="center", fontsize=8.5)
    a0.text(100, 0.42, f"產業差異 {100 - common:.1f}%（下圖放大）", ha="right", va="bottom", fontsize=8, color=INK)
    a0.set_xlim(0, 100); a0.set_ylim(-0.5, 0.5); a0.axis("off")
    a0.set_title("退場後 probit 違約上升的總平方和（9 產業）", pad=14)

    rows = [("紓困暴露（主規格）", "relief"), ("紓困經上下游傳遞", "net"),
            ("產業衝擊沿上下游外溢", "sar"), ("出口衝擊經客戶往上游傳遞", "export")]
    ypos = np.arange(len(rows))[::-1]
    for (lab, key), yy in zip(rows, ypos):
        if key == "relief":
            a1.plot([0, rel_up], [yy, yy], color=GRAY, lw=1.5, solid_capstyle="round")
            dots(a1, [rel_pt], [yy], color=GRAY)
            txt = f"點估計 {rel_pt:.2f}%；正向效果 95% 上限 {rel_up:.2f}%（p = {r_lev['p']:.2f}）"; xt = rel_up
        elif key == "net":
            a1.plot([min(net_v), max(net_v)], [yy, yy], color=GRAY, lw=1.5, solid_capstyle="round")
            dots(a1, net_v, [yy] * len(net_v), color=GRAY)
            txt = f"供應商、客戶兩種權重（p = {min(net_p):.2f}–{max(net_p):.2f}）"; xt = max(net_v)
        elif key == "sar":
            a1.plot([min(sar_v), max(sar_v)], [yy, yy], color=GRAY, lw=1.5, solid_capstyle="round")
            dots(a1, sar_v, [yy] * 3, color=GRAY)
            yb = yy - 0.3
            a1.plot([min(sar_med), max(sar_med)], [yb, yb], color=AXIS, lw=1, solid_capstyle="round")
            a1.scatter(sar_med, [yb] * 3, s=16, facecolor="white", edgecolor=INK2, linewidth=0.9, zorder=3)
            a1.text(max(sar_med) + 0.15, yb, "隨機打亂的假網絡（中位數）", va="center", fontsize=6.5, color=INK2)
            txt = f"真實網絡，三種權重（p = {min(sar_p):.2f}–{max(sar_p):.2f}）"; xt = max(sar_v)
        else:
            dots(a1, [exp_share], [yy], color=BLUE, s=40)
            txt = f"p = {exp_p:.2f}；與中國產能過剩衝擊無法區分"; xt = exp_share
        a1.text(xt + 0.15, yy, txt, va="center", fontsize=7.5, color=INK)
    a1.axvline(100 - common, color=INK2, lw=0.8)
    a1.text(100 - common - 0.08, ypos[0] + 0.62, f"產業差異合計 {100 - common:.1f}%", ha="right", va="center",
            fontsize=7.5, color=INK2)
    a1.set_yticks(ypos); a1.set_yticklabels([r[0] for r in rows], color=INK)
    a1.set_ylim(-0.6, len(rows) - 0.25); a1.set_xlim(0, 7.2)
    a1.set_xlabel("占總平方和的比例（%）"); a1.grid(axis="y", visible=False)
    a1.set_title("產業差異中，各管道可解釋的部分（各項分別估計，不可相加）")
    save(fig, "fig2_三層分解")


# ---------------------------------------------------------------- Figure 3: relief exposure vs default rise
# hand-placed labels for Figure 3 (offsets in points); checked against the rendered figure
FIG3_LABELS = [
    {"民生": (-4, 0), "金屬": (0, 4), "非金、器械": (-4, 0), "批發": (3, 3), "零售": (4, 0), "電子": (-3, -3),
     "服務": (0, 4), "營建": (4, 0)},
    {"民生": (4, 0), "金屬": (4, 0), "非金": (-4, 0), "器械": (-4, 0), "批發": (3, -3), "零售": (4, 0),
     "電子": (3, -3), "服務": (-4, 0), "營建": (4, 0)},
    {"民生": (4, 0), "金屬": (4, 0), "非金": (-3, 3), "器械": (4, 0), "批發": (0, 4), "零售": (4, 0),
     "電子": (4, 0), "服務": (-4, 0), "營建": (-4, 0)}]


def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.6))
    specs = [(axs[0], z, ypp, r_pp, "(a) 百分點變化", "違約率上升（百分點）", "紓困暴露度（標準化）", ypp.mean()),
             (axs[1], z, y, r_pr, "(b) probit 變化", "probit 違約率上升", "紓困暴露度（標準化）", y.mean()),
             (axs[2], r_lev["x"], r_lev["y"], r_lev, "(c) probit，控制疫情前負債比", "probit 上升（扣除負債比）",
              "紓困暴露度（扣除負債比）", 0.0)]
    for (ax, xv, yv, r, title, ylab, xlab, a), offs in zip(specs, FIG3_LABELS):
        xx = np.array([xv.min() - 0.2, xv.max() + 0.2])
        ax.plot(xx, a + r["b"] * xx, color=INK2, lw=1)
        dots(ax, xv, yv)
        pad = (yv.max() - yv.min()) * 0.12
        ax.set_ylim(yv.min() - pad, yv.max() + pad * 3.2); ax.set_xlim(xx[0] - 0.75, xx[1] + 0.45)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_title(title); ax.set_ylabel(ylab); ax.set_xlabel(xlab)
        st = ax.text(0.03, 0.97, f"每 1 個標準差 {r['b']:+.3f}\np = {r['p']:.2f}\n95% CI [{r['lo']:+.3f}, {r['hi']:+.3f}]",
                     transform=ax.transAxes, va="top", ha="left", fontsize=7, color=INK, linespacing=1.3)
        manual_labels(ax, xv, yv, NAMES, offs)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_紓困暴露與違約上升")


# ---------------------------------------------------------------- Supplement Figure B1 (file fig4): relief effect by half-year cohort
def fig4():
    halves = [(f"{yr}H{h}", f"{yr}-{1 if h == 1 else 7:02d}", f"{yr}-{6 if h == 1 else 12:02d}")
              for yr in range(2021, 2026) for h in (1, 2)][1:-1]          # 2021H2 .. 2025H1
    rows = []
    for lab, a, b in halves:
        yv = (Y.loc[P(a):P(b)].mean() - Y.loc[B0].mean()).reindex(IND).values
        r = fl(yv, CLEV, G_PROBIT); rows.append((lab, r["b"], r["p"], r["lo"], r["hi"]))
    rows.append(("退場後合併", r_lev["b"], r_lev["p"], r_lev["lo"], r_lev["hi"]))
    tab = pd.DataFrame(rows, columns=["period", "b", "p", "lo", "hi"]); log("fig4:\n" + tab.round(3).to_string())
    x = np.r_[np.arange(len(halves)), len(halves) + 0.8]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvspan(-0.5, 1.5, color=SHADE, lw=0, zorder=0)
    ax.axvline(1.5, color=INK2, lw=0.8)
    for xi, (_, row) in zip(x, tab.iterrows()):
        last = xi == x[-1]
        ax.plot([xi, xi], [row.lo, row.hi], color=INK if last else BLUE, lw=1.5, solid_capstyle="round", zorder=2)
        if last:
            ax.scatter([xi], [row.b], s=40, marker="D", color=INK, edgecolor="white", linewidth=1.2, zorder=3)
        else:
            dots(ax, [xi], [row.b])
    ax.set_xticks(x); ax.set_xticklabels(tab.period.str.replace("H", " H"))
    ax.get_xticklabels()[-1].set_color(INK)
    top = tab.hi.max() + 0.02
    ax.text(0.5, top, "窗口跨越退場", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.text(1.6, top, "紓困退場（2022 年中）後", ha="left", va="bottom", fontsize=7.5, color=INK2)
    ax.set_ylim(tab.lo.min() - 0.02, top + 0.035); ax.set_xlim(-0.5, x[-1] + 0.6)
    ax.set_ylabel("暴露度每 1 個標準差的效果\n（probit，相對 2021 H1）")
    ax.set_xlabel("評分期間（半年）；控制 2016–18 年負債比；95% 信賴區間為精確隨機化推論")
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_紓困效果逐半年")


# ---------------------------------------------------------------- Supplement Figure C1 (file fig5): pre-COVID trend tests (base 2017)
def parse_event(text, header):
    sec = text.split(f"### {header}")[1].split("###")[0]
    body = sec.split("slope on 1 SD exposure")[1].split("joint pre-period")[0].strip().splitlines()[2:]
    tab = pd.DataFrame([[float(v) for v in l.split()] for l in body], columns=["year", "slope", "p", "lo", "hi"])
    pj = float(grab(r"joint pre-period test \(sum of squared slopes, pre years\): p=([\d.]+)", sec, 0))
    return tab.set_index(tab.year.astype(int)), pj


def fig5():
    txt = read("pretrend_b2017")
    panels = [("B1. Industry ROA", "(a) ROA（百分點，9 產業）"), ("B2. Industry leverage", "(b) 負債比（百分點，9 產業）"),
              ("A3. New company formation", "(c) 新設立公司比率（百分點，8 群組）"),
              ("A2. log dissolution rate", "(d) 公司解散率（對數，8 群組）")]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True)
    for ax, (hdr, title) in zip(axs.flat, panels):
        tab, pj = parse_event(txt, hdr)
        assert (tab.hi.abs() < 7.9).all() and (tab.lo.abs() < 7.9).all(), f"CI at grid edge: {hdr}"
        if "8 群組" in title:
            ax.axvspan(2017.5, 2019.5, color=SHADE2, lw=0, zorder=0)
        ax.axvspan(2019.5, 2021.5, color=SHADE, lw=0, zorder=0)
        ax.axvline(2022, color=INK2, lw=0.8, zorder=1)
        ax.axhline(0, color=AXIS, lw=0.8)
        for yr, row in tab.iterrows():
            ax.plot([yr, yr], [row.lo, row.hi], color=BLUE, lw=1.3, solid_capstyle="round", zorder=2)
        dots(ax, tab.index, tab.slope, s=24)
        ax.scatter([2017], [0], s=24, facecolor="white", edgecolor=BLUE, linewidth=1.2, zorder=3)
        lo, hi = tab.lo.min(), tab.hi.max(); span = hi - lo
        ax.set_ylim(lo - 0.04 * span, hi + 0.30 * span)
        ax.set_title(title, fontsize=8.5)
        ax.text(0.02, 0.97, f"聯合檢定 p = {pj:.3f}", transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.grid(axis="x", visible=False)
        log(f"fig5 {hdr}: joint p={pj}")
    for ax in axs.flat:
        yhi = ax.get_ylim()[1]
        ax.text(2020.5, yhi, "紓困", ha="center", va="top", fontsize=7, color=INK2)
        ax.text(2022.15, yhi, "退場", ha="left", va="top", fontsize=7, color=INK2)
    for ax in axs[1]:
        ylo, yhi = ax.get_ylim()
        ax.text(2018.5, yhi, "清查殭屍\n公司", ha="center", va="top", fontsize=7, color=INK2, linespacing=1.1)
    for ax in axs[1]:
        ax.set_xticks(range(2012, 2026, 2)); ax.set_xlabel("年")
    fig.supylabel("暴露度每 1 個標準差，相對 2017 年的差距", fontsize=8.5, color=INK2, x=0.0)
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    save(fig, "fig5_疫情前趨勢檢定")


# ---------------------------------------------------------------- Figure 4 (file fig6): supply-chain network and export shock
def io_objects():
    src = open(HERE / "topicB.py", encoding="utf-8").read().split("# ---------------------------------------------------------------- 3. QAP")[0]
    argv0 = sys.argv; sys.argv = [str(HERE / "topicB.py"), str(ROOT), "nul"]
    ns = {"__file__": str(HERE / "topicB.py"), "__name__": "topicB_io"}; exec(src, ns); sys.argv = argv0
    return ns


def fig6():
    ns = io_objects(); sup, cus, exp_, xg, lab = ns["sup"], ns["cus"], ns["exp_"], ns["xg"], ns["lab"]
    assert lab[:9] == NAMES, (lab, NAMES)
    u = y - y.mean()
    e = exp_[:9] / xg[:9]; xind = cus[:, :9] @ e
    l3 = read("layer3")
    exp_b, exp_p = map(float, grab(r"indirect b=\+?([-\d.]+) \(p=([\d.]+)\)", l3, 0))
    C = np.column_stack([np.ones(9), e]); M = np.eye(9) - C @ np.linalg.pinv(C)
    rx, ru = M @ xind, M @ u; b = rx @ ru / (rx @ rx)
    check("indirect export slope", b, exp_b, 0.0006)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(W, 3.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    pos = {"金屬": (0, 1.1), "非金": (0, -0.8), "器械": (1.6, 1.9), "營建": (1.6, 0.35), "服務": (1.6, -1.2),
           "零售": (3.2, 1.1), "批發": (3.2, -0.4), "民生": (0, -2.45), "電子": (1.0, -2.45)}
    norm_u = Normalize(-0.1, 0.1); R = 0.42
    circles = {}
    for i, n in enumerate(NAMES):
        col = DIV(norm_u(u[i])); c = Circle(pos[n], R, facecolor=col, edgecolor="white", linewidth=1.5, zorder=3)
        a0.add_patch(c); circles[n] = c
        lum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]
        ink = "white" if lum < 0.5 else INK
        a0.text(pos[n][0], pos[n][1] + 0.11, n, ha="center", va="center", fontsize=7.5, color=ink, zorder=4)
        a0.text(pos[n][0], pos[n][1] - 0.17, f"{u[i]:+.3f}", ha="center", va="center", fontsize=6, color=ink, zorder=4)
    edges = [(NAMES[i], NAMES[j], sup[i, j]) for i in range(9) for j in range(9) if i != j and sup[i, j] >= 0.10]
    log("fig6 edges (supplier -> user, share of user's inputs): " + ", ".join(f"{a}->{b_} {s:.3f}" for a, b_, s in edges))
    width = lambda s: 0.5 + 9 * s
    for a, b_, s in edges:
        a0.add_patch(FancyArrowPatch(pos[a], pos[b_], patchA=circles[a], patchB=circles[b_], arrowstyle="-|>",
                                     mutation_scale=7 + 6 * s, lw=width(s), color="#8c8c8c",
                                     connectionstyle="arc3,rad=0.08", zorder=2, shrinkA=1, shrinkB=1))
    a0.set_xlim(-0.5, 3.7); a0.set_ylim(-3.0, 2.45); a0.set_aspect("equal"); a0.axis("off")
    a0.set_title("(a) 上下游連結與產業別違約變動")
    a0.text(1.55, -2.45, "與其他產業沒有\n10% 以上的連結", ha="left", va="center", fontsize=6.5, color=INK2)
    a0.plot([-0.45, 3.65], [-1.85, -1.85], color=GRID, lw=0.8)
    smin, smax = min(s for *_, s in edges), max(s for *_, s in edges)
    a0.text(2.15, 2.45, f"箭頭：供應方 → 使用方\n寬度：占使用方國內\n中間投入 {smin:.0%}–{smax:.0%}", ha="left",
            va="top", fontsize=6.5, color=INK2, linespacing=1.25)
    sm = plt.cm.ScalarMappable(norm=norm_u, cmap=DIV)
    cb = fig.colorbar(sm, ax=a0, orientation="horizontal", fraction=0.045, pad=0.02, aspect=30, shrink=0.55,
                      anchor=(0.0, 1.0))
    cb.set_label("u：相對 9 產業共同上升的差距（probit）", fontsize=6.5, color=INK2)
    cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)

    xx = np.array([rx.min() - 0.01, rx.max() + 0.01])
    a1.plot(xx, b * xx, color=INK2, lw=1)
    dots(a1, rx, ru)
    pad = (ru.max() - ru.min()) * 0.12
    a1.set_ylim(ru.min() - pad, ru.max() + pad * 3); a1.set_xlim(xx[0] - 0.01, xx[1] + 0.02)
    st = a1.text(0.03, 0.97, f"b = {b:+.2f}，p = {exp_p:.2f}", transform=a1.transAxes, va="top", fontsize=7.5, color=INK)
    a1.set_title("(b) 間接出口曝險與違約變動")
    a1.set_xlabel("間接出口曝險（扣除直接出口比例）"); a1.set_ylabel("u（扣除直接出口比例）")
    place_labels(a1, rx, ru, NAMES, size=7, avoid=[st])
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_供應鏈網絡與出口衝擊")


# ---------------------------------------------------------------- Figure D1 (supplement): long-run dissolution vs trend
def figD1():
    txt = read("trendadj"); log_part = txt.split("================ level (pp)")[0]
    trend = float(grab(r"B\. exposure trend fit 2012-2017: trend per year per 1 SD = \+?([-\d.]+)", log_part, 0))
    post = grab(r"-- B\. exposure trend fit 2012-2017.*?post 2023-25\s+([-\d.]+)\s+([\d.]+)", log_part.replace("\n", " "), 0)
    raw_post = grab(r"-- A\. no trend.*?post 2023-25\s+([-\d.]+)\s+([\d.]+)", log_part.replace("\n", " "), 0)
    yby = [l for l in log_part.split("year-by-year slopes (p):")[1].splitlines() if re.match(r"^\d{4}\s", l)]
    A_ = pd.Series({int(l.split()[0]): float(l.split()[1]) for l in yby})
    assert A_.index.min() == 2012 and A_.index.max() == 2026, A_.index
    log(f"figD1: trend {trend}, post (trend-adjusted) {post}, post (raw) {raw_post}")
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.axvspan(2017.5, 2019.5, color=SHADE2, lw=0, zorder=0)
    ax.axvspan(2019.5, 2021.5, color=SHADE, lw=0, zorder=0)
    ax.axvspan(2022.5, 2025.5, color=SHADE2, lw=0, zorder=0)
    ax.axhline(0, color=AXIS, lw=0.8)
    t1 = np.array([2012, 2017]); t2 = np.array([2017, 2026])
    ax.plot(t1, trend * (t1 - 2017), color=INK2, lw=1.2)
    ax.plot(t2, trend * (t2 - 2017), color=INK2, lw=1.2, ls=(0, (4, 3)))
    dots(ax, A_.index, A_.values, s=26)
    ax.scatter([2017], [0], s=26, facecolor="white", edgecolor=BLUE, linewidth=1.2, zorder=4)
    yhi = max(A_.max(), trend * 9) + 0.05
    for xm, s in [(2018.5, "清查殭屍公司"), (2020.5, "紓困"), (2024, "退場後 2023–25")]:
        ax.text(xm, yhi, s, ha="center", va="top", fontsize=7, color=INK2)
    ax.text(2012.1, 0.035, f"疫情前趨勢（2012–17 配適，每年 {trend:+.4f}）", ha="left", va="bottom",
            fontsize=7, color=INK2)
    ax.text(2026.2, trend * 9, "趨勢外推", va="center", fontsize=7, color=INK2)
    ax.annotate(f"退場後（2023–25）相對趨勢 {float(post[0]):+.3f}（p = {float(post[1]):.3f}）；"
                f"不扣趨勢 {float(raw_post[0]):+.3f}（p = {float(raw_post[1]):.2f}）。2026 年只有 1–10 月。",
                (0, 0), xycoords="axes fraction", xytext=(0, -40), textcoords="offset points", fontsize=7, color=INK)
    ax.set_ylim(min(A_.min(), -0.12) - 0.04, yhi + 0.01); ax.set_xlim(2011.5, 2027.3)
    ax.set_xticks(range(2012, 2027, 2)); ax.grid(axis="x", visible=False)
    ax.set_ylabel("對數解散率，暴露度每 1 SD\n相對 2017 年的差距"); ax.set_xlabel("年（8 群組）")
    save(fig, "figD1_長期解散率與疫情前趨勢")


for f in (fig1, fig2, fig3, fig4, fig5, fig6, figD1):
    f()
log("done")
