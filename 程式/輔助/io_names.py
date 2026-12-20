import sys, re, xml.etree.ElementTree as ET
out = open(sys.argv[3], "w", encoding="utf-8")
for path in sys.argv[1:3]:
    root = ET.parse(path).getroot()
    outs = []
    for obs in root.iter("OBS"):
        o = obs.findtext("OUTPUT_IO")
        if o not in outs:
            outs.append(o)
    ins = []
    for obs in root.iter("OBS"):
        i = obs.findtext("INPUT_IO")
        if i not in ins:
            ins.append(i)
    print(f"## {path}: title={root.attrib.get('title')} n_output={len(outs)} n_input={len(ins)}", file=out)
    print("OUTPUT_IO:", " | ".join(outs), file=out)
    if ins != outs:
        print("INPUT_IO differs:", " | ".join(ins), file=out)
