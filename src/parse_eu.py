"""Parse EU Safety Gate XML exports (one per publication year) into one clean CSV.

Each export comes from the Safety Gate search page (filter Year = YYYY, "Export to XML").
Notes on the source:
- The Year filter selects alerts *published or republished* that year, so an alert first notified in 2020
  can appear in the 2025 export after a corrigendum. We keep one row per case number, with the earliest
  publication date seen, and also record the case-number year and the measure dates.
- Some exports contain unescaped '&' outside CDATA (e.g. in <URLrecall>), which is invalid XML; we escape
  those before parsing. CDATA content is left untouched.

Usage: python -I src/parse_eu.py <eu_xml_dir> <out_csv>
"""
# %% eu-parser
import glob
import os
import re
import sys
from datetime import datetime

import pandas as pd
from defusedxml import ElementTree as ET

AMP = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")
CDATA = re.compile(r"(<!\[CDATA\[.*?\]\]>)", re.S)
BAD_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize(xml_text: str) -> str:
    parts = CDATA.split(xml_text)
    for k in range(0, len(parts), 2):  # even indices are outside CDATA
        parts[k] = AMP.sub("&amp;", parts[k])
    return BAD_CTRL.sub(" ", "".join(parts))


def eu_date(s, fmts=("%d-%m-%Y", "%d/%m/%Y")):
    s = (s or "").strip()
    for f in fmts:
        try:
            return datetime.strptime(s, f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


def xml_text(el, tag):
    c = el.find(tag)
    return (c.text or "").strip() if c is not None and c.text else ""


def parse_eu_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        root = ET.fromstring(sanitize(f.read()))
    rows = []
    for n in root.findall("notifications"):
        measures = xml_text(n, "measures")
        mdates = sorted({eu_date(d) for d in re.findall(r"Date of entry into force:\s*(\d{2}/\d{2}/\d{4})", measures)} - {""})
        xsi = next((v for k, v in n.attrib.items() if k.endswith("}type") or k == "type"), "")
        case = xml_text(n, "caseNumber")
        m = re.search(r"/(\d{2})$", case)
        rows.append({
            "case_number": case,
            "case_year": f"20{m.group(1)}" if m else "",
            "publication_date": eu_date(xml_text(n, "publicationDate")),
            "alert_url": xml_text(n, "reference"),
            "category": xml_text(n, "category"),
            "product": xml_text(n, "product"),
            "brand": xml_text(n, "brand"),
            "name": xml_text(n, "name"),
            "model": xml_text(n, "type_numberOfModel"),
            "batch": xml_text(n, "batchNumber"),
            "barcode": xml_text(n, "barcode"),
            "risk_type": xml_text(n, "riskType"),
            "danger": xml_text(n, "danger"),
            "measures": measures,
            "measure_dates": ";".join(mdates),
            "first_measure_date": mdates[0] if mdates else "",
            "recall_from_end_users": "Recall of the product from end users" in measures,
            "company_recall_url": xml_text(n, "URLrecall"),
            "description": xml_text(n, "description"),
            "notifying_country": xml_text(n, "notifyingCountry"),
            "country_of_origin": xml_text(n, "countryOfOrigin"),
            "type": xml_text(n, "type"),
            "level": xml_text(n, "level"),
            "online_trader": xml_text(n, "onlineTrader"),
            "record_type": xsi,
            "source_file": os.path.basename(path),
        })
    return rows


def load_eu(src_dir):
    """Parse every Safety Gate XML export in src_dir; one row per case number (earliest publication)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(src_dir, "*.xml"))):
        r = parse_eu_file(p)
        print(f"{os.path.basename(p)}: {len(r)} alerts")
        rows += r
    df = pd.DataFrame(rows)
    return df.sort_values("publication_date").drop_duplicates("case_number", keep="first").reset_index(drop=True)


# ---- CLI ----
def main():
    src_dir, out = sys.argv[1], sys.argv[2]
    df = load_eu(src_dir)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"unique alerts: {len(df)} -> {out}")
    print("publication years:", df.publication_date.str[:4].value_counts().sort_index().to_dict())
    print("case-number years:", df.case_year.value_counts().sort_index().to_dict())
    print(f"with barcode: {(df.barcode != '').mean():.1%}; brand: {(df.brand != '').mean():.1%}; "
          f"model: {(df.model != '').mean():.1%}; measure date: {(df.first_measure_date != '').mean():.1%}; "
          f"recall from end users: {df.recall_from_end_users.mean():.1%}")
    print("record types:", df.record_type.value_counts().to_dict())
    print("top categories:", df.category.value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
