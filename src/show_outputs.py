"""Print the text outputs of an executed notebook (stdout, tables as plain text, errors).

Usage: python -I src/show_outputs.py <executed_ipynb> [max_chars_per_output]
"""
import json
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
for k, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code" or not c.get("outputs"):
        continue
    first = "".join(c["source"]).strip().splitlines()[0][:80]
    print(f"\n=== cell {k}: {first}")
    for o in c["outputs"]:
        if o["output_type"] == "stream":
            print("".join(o["text"])[:limit])
        elif o["output_type"] in ("execute_result", "display_data"):
            d = o.get("data", {})
            if "text/plain" in d and "image/png" not in d:
                print("".join(d["text/plain"])[:limit])
            elif "image/png" in d:
                print("[figure]")
        elif o["output_type"] == "error":
            print("ERROR:", o["ename"], o["evalue"])
