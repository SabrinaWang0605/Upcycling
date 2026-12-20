import sys, pathlib, pandas as pd, collections
d = pathlib.Path(sys.argv[1]); out = open(sys.argv[2], "w", encoding="utf-8")
names = collections.OrderedDict()
cols = set()
for f in sorted(d.glob("*.csv")):
    for enc in ("utf-8-sig", "cp950"):
        try:
            df = pd.read_csv(f, encoding=enc); break
        except Exception:
            df = None
    if df is None:
        print("unreadable", f.name, file=out); continue
    cols.add(tuple(df.columns))
    for n in df["行業別"].astype(str):
        k = n.strip()
        names.setdefault(k, []).append(f.stem)
for k, v in names.items():
    print(f"{k}\t{len(v)}\t{v[0]}..{v[-1]}", file=out)
print("column variants:", len(cols), file=out)
