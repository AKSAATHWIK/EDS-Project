"""Dump full record text for every annotated pair, for careful verification of the hand labels.

Usage: python -I src/annotation_details.py <dataset_dir> <out_txt>
"""
import sys
import textwrap

import pandas as pd

ds, out = sys.argv[1], sys.argv[2]
us = pd.read_csv(f"{ds}/processed/us_recalls.csv", dtype=str).fillna("")
ca = pd.read_csv(f"{ds}/processed/canada_recalls.csv", dtype=str).fillna("")
eu = pd.read_csv(f"{ds}/processed/eu_alerts.csv", dtype=str).fillna("")
us_by_url = us.set_index("us_url")
ca_by_url = ca.set_index("ca_url")
us_by_title = us.drop_duplicates("us_title").set_index("us_title")
ca_by_title = ca.drop_duplicates("ca_title").set_index("ca_title")
eu_by_url = eu.drop_duplicates("alert_url").set_index("alert_url")


def w(s, n=600):
    return textwrap.shorten(" ".join(str(s).split()), n, placeholder=" ...")


lines = []
a = pd.read_csv(f"{ds}/annotations/annotation_labelled.csv", dtype=str).fillna("")
lines.append("=" * 30 + " US-CANADA " + "=" * 30)
for k, r in a.iterrows():
    u = us_by_url.loc[r.us_url] if r.us_url in us_by_url.index else None
    c = ca_by_url.loc[r.ca_url] if r.ca_url in ca_by_url.index else None
    lines.append(f"\n#{k} [{r.bin} p={float(r.p):.2f} lag={r.lag_days}] first-pass label={r.label_same_product} {r.note}")
    lines.append(f"  US {r.us_date}: {r.us_title}")
    if u is not None:
        lines.append(f"     company={u.us_company} | models={u.us_models} | upcs={u.us_upcs} | origin={u.us_origin}")
        lines.append(f"     desc: {w(u.us_desc)}")
    lines.append(f"  CA {r.ca_date}: {r.ca_title}")
    if c is not None:
        lines.append(f"     brands={c.ca_brands} | companies={w(c.ca_companies, 160)} | models={c.ca_models} | upcs={c.ca_upcs}")
        lines.append(f"     affected: {w(c.ca_affected)}")

b = pd.read_csv(f"{ds}/annotations/annotation_labelled_eu.csv", dtype=str).fillna("")
lines.append("\n" + "=" * 30 + " NORTH AMERICA-EU " + "=" * 30)
for k, r in b.iterrows():
    e = eu_by_url.loc[r.eu_url] if r.eu_url in eu_by_url.index else None
    lines.append(f"\n#{k} [{r.left_register} p={float(r.p):.2f} lag={r.lag_days}] first-pass label={r.label_same_product} {r.note}")
    lines.append(f"  {r.left_register} {r.left_date}: {r.left_title}")
    if r.left_register == "US" and r.left_title in us_by_title.index:
        u = us_by_title.loc[r.left_title]
        lines.append(f"     company={u.us_company} | models={u.us_models} | desc: {w(u.us_desc, 450)}")
    elif r.left_title in ca_by_title.index:
        c = ca_by_title.loc[r.left_title]
        lines.append(f"     brands={c.ca_brands} | models={c.ca_models} | affected: {w(c.ca_affected, 450)}")
    lines.append(f"  EU {r.eu_date}: {r.eu_title}")
    if e is not None:
        lines.append(f"     brand={e.brand} | name={e['name']} | model={w(e.model, 160)} | barcode={w(e.barcode, 80)} | "
                     f"case={e.case_number} | notifier={e.notifying_country}")
        lines.append(f"     desc: {w(e.description, 300)} | danger: {w(e.danger, 200)}")

with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"wrote {out}: {len(a)} US-CA pairs, {len(b)} EU pairs")
