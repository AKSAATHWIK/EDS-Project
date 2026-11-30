"""Inspect a Safety Gate XML export: element structure, record count, and which fields hold dates.

Usage: python -I src/inspect_eu_xml.py <xml_file>
"""
import re
import sys
from collections import Counter

from defusedxml import ElementTree as ET  # safe parser for downloaded XML

root = ET.parse(sys.argv[1]).getroot()


def strip(tag):
    return tag.split("}")[-1]


print("root:", strip(root.tag), "children:", len(root))
child_tags = Counter(strip(c.tag) for c in root)
print("child tags:", child_tags.most_common(5))
rec_tag = child_tags.most_common(1)[0][0]
records = [c for c in root if strip(c.tag) == rec_tag]
if len(records) < 10:  # records may be nested one level deeper
    inner = Counter(strip(g.tag) for c in root for g in c)
    print("grandchild tags:", inner.most_common(5))
    rec_tag = inner.most_common(1)[0][0]
    records = [g for c in root for g in c if strip(g.tag) == rec_tag]
print(f"record tag: {rec_tag}, records: {len(records)}")

paths = Counter()
date_like = Counter()
for r in records:
    for el in r.iter():
        p = strip(el.tag)
        paths[p] += 1
        if el.text and re.search(r"\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2}", el.text):
            date_like[p] += 1
print("\nfields (count across records):")
for p, n in paths.most_common(80):
    print(f"  {p}: {n}")
print("\nfields containing dates:", date_like.most_common(20))


def show(el, depth=0):
    txt = (el.text or "").strip().replace("\n", " ")[:120]
    print("  " * depth + f"<{strip(el.tag)}> {txt}")
    for c in el:
        show(c, depth + 1)


print("\n--- first record ---")
show(records[0])
