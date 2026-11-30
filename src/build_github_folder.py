"""Build the github/ folder: everything to upload to the GitHub repository that the Colab notebook reads from.

Layout (upload the CONTENTS of github/ to the root of the repository):
  README.md, DATA_CARD.md
  data/raw/...            raw collected files, gzip-compressed (.gz)
  data/processed/...      processed tables, gzip-compressed CSV
  data/annotations/...    hand-annotated samples (CSV)
  notebook/recall_gap.ipynb

Usage: python -I src/build_github_folder.py <dataset_dir> <executed_notebook> <out_dir>
"""
import gzip
import os
import shutil
import sys

ds, nb, out = sys.argv[1:4]
RAW_FILES = (["cpsc/recalls_all.json", "canada/HCRSAMOpenData.json", "canada/pages_v2.jsonl", "canada/old_link_map.json"]
             + [f"eu/eu_{y}_search.xml" for y in ("2015", "2016", "2017", "2018", "2019", "2020", "2021-2022",
                                                   "2023", "2024", "2025", "2026")])
LIMIT_MB = 25


def gz(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # fixed mtime and no stored filename: identical input always gives identical .gz bytes (no spurious git diffs)
    with open(src, "rb") as f_in, open(dst, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as f_out:
        shutil.copyfileobj(f_in, f_out)
    return os.path.getsize(dst) / 1e6


for sub in ("data", "notebook"):  # keep the hand-written README.md
    if os.path.exists(os.path.join(out, sub)):
        shutil.rmtree(os.path.join(out, sub))
rows = []
for rel in RAW_FILES:
    rows.append((f"data/raw/{rel}.gz", gz(os.path.join(ds, "raw", rel), os.path.join(out, "data", "raw", rel + ".gz"))))
for name in sorted(os.listdir(os.path.join(ds, "processed"))):
    if name.endswith(".csv"):
        rows.append((f"data/processed/{name}.gz",
                     gz(os.path.join(ds, "processed", name), os.path.join(out, "data", "processed", name + ".gz"))))
os.makedirs(os.path.join(out, "data", "annotations"), exist_ok=True)
for name in sorted(os.listdir(os.path.join(ds, "annotations"))):
    shutil.copy(os.path.join(ds, "annotations", name), os.path.join(out, "data", "annotations", name))
    rows.append((f"data/annotations/{name}", os.path.getsize(os.path.join(out, "data", "annotations", name)) / 1e6))
os.makedirs(os.path.join(out, "notebook"), exist_ok=True)
shutil.copy(nb, os.path.join(out, "notebook", "recall_gap.ipynb"))
rows.append(("notebook/recall_gap.ipynb", os.path.getsize(nb) / 1e6))
shutil.copy(os.path.join(ds, "DATA_CARD.md"), os.path.join(out, "DATA_CARD.md"))

total = sum(s for _, s in rows)
for path, size in rows:
    flag = "  <-- over GitHub web-upload limit" if size > LIMIT_MB else ""
    print(f"{size:8.2f} MB  {path}{flag}")
print(f"{len(rows)} files, {total:.1f} MB total; largest {max(s for _, s in rows):.1f} MB (limit {LIMIT_MB} MB per file)")
