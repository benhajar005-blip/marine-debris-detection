import json

p = r"C:\Users\LENOVO\AppData\Local\Temp\opencode\kag\notebook1af7f18652.ipynb"
nb = json.load(open(p, encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    head = src.strip().splitlines()[0][:80] if src.strip() else "(vide)"
    print(f"\n[{i}] {c['cell_type']:8} {head}")
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            print("    !! ERROR:", o.get("ename"), "-", str(o.get("evalue"))[:180])
        elif o.get("output_type") == "stream":
            t = "".join(o.get("text", [])).strip().splitlines()
            if t:
                print("    out:", t[-1][:170])
