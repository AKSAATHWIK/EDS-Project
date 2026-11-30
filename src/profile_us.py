"""Profile the US CPSC recall file: date range, barcode/model coverage, joint recalls, origin countries.

Usage: python -I src/profile_us.py data/raw/cpsc/recalls_all.json data/raw/canada/HCRSAMOpenData.json
"""
import json
import sys
from collections import Counter

us_path, ca_path = sys.argv[1], sys.argv[2]
with open(us_path, encoding="utf-8-sig") as f:
    us = json.load(f)

years = Counter(r["RecallDate"][:4] for r in us)
print("US recalls:", len(us))
print("US by year (2010+):", {y: years[y] for y in sorted(years) if y >= "2010"})
print("US earliest:", min(r["RecallDate"] for r in us)[:10], "latest:", max(r["RecallDate"] for r in us)[:10])

has_upc = [r for r in us if r["ProductUPCs"]]
has_model = [r for r in us if any((p.get("Model") or "").strip() for p in r["Products"])]
print(f"\nwith >=1 UPC: {len(has_upc)} ({len(has_upc)/len(us):.1%})")
print(f"with >=1 model field: {len(has_model)} ({len(has_model)/len(us):.1%})")
recent = [r for r in us if r["RecallDate"] >= "2015"]
print(f"2015+: {len(recent)}; with UPC {sum(1 for r in recent if r['ProductUPCs'])/len(recent):.1%}; "
      f"with model {sum(1 for r in recent if any((p.get('Model') or '').strip() for p in r['Products']))/len(recent):.1%}")

print("\nSample UPC entries:", [r["ProductUPCs"][:2] for r in has_upc[:3]])

inc = Counter()
for r in us:
    for i in r["Inconjunctions"]:
        inc[json.dumps(i, sort_keys=True)[:120]] += 1
print("\nInconjunctions (joint recall) values, top 15:")
for k, v in inc.most_common(15):
    print(f"  {v:5d}  {k}")
n_joint = sum(1 for r in us if r["Inconjunctions"])
print(f"recalls with any joint partner: {n_joint} ({n_joint/len(us):.1%})")

origin = Counter(c["Country"] for r in recent for c in r["ManufacturerCountries"])
print("\nManufacturer countries 2015+ (top 10):", origin.most_common(10))

with open(ca_path, encoding="utf-8-sig") as f:
    ca = json.load(f)
cons = [r for r in ca if r["Organization"] == "Consumer product safety"]
cy = Counter(r["Last updated"][:4] for r in cons)
print("\nCanada consumer notices:", len(cons))
print("Canada consumer by 'Last updated' year:", dict(sorted(cy.items())))
print("Archived among consumer:", Counter(r["Archived"] for r in cons))
