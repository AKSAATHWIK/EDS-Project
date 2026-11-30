"""Pilot: match US (CPSC) and Canadian (Health Canada) consumer-product recalls and measure recall lag.

Matching signals
  1. answer key  - US recall lists a Canadian notice URL in its "Inconjunctions" field (joint recall)
  2. barcode     - shared UPC/EAN (US ProductUPCs vs 12-13 digit numbers on the Canadian page)
  3. model       - shared rare model-number token (letters+digits) within a date window
  4. text        - fuzzy similarity of "company + product" strings within a date window,
                   with thresholds calibrated on the answer key

Usage:
  python -I src/match_us_ca.py <us_json> <ca_bulk_json> <ca_pages_jsonl> <out_dir> [old_link_map_json]
"""
# %% tokens
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

import pandas as pd
from rapidfuzz import fuzz, process

SINCE = "2015-01-01"
DATE_WINDOW_DAYS = 730  # max |lag| for automated candidates

UNIT_RE = re.compile(r"^\d+(V|W|MM|CM|ML|L|OZ|LB|LBS|IN|FT|MAH|A|AH|HZ|KG|G|PC|PCS|PK|CT|QT|GAL|M|X\d+|PIECE|PIECES|PACK|PK|INCH|FOOT|FEET|YEAR|YEARS|MONTH|MONTHS)$")
GENERIC_RE = re.compile(r"^(CR|LR|SR|AG|BR)\d{2,4}$|^(AA|AAA|C|D)\d?$|^\d{1,2}[A-Z]{2,3}\d{0,2}$")  # coin/button cells, sizes
MODEL_RE = re.compile(r"\b(?=[A-Z0-9\-\./]*[A-Z])(?=[A-Z0-9\-\./]*\d)[A-Z0-9][A-Z0-9\-\./]{3,24}\b")
STOP_TOKENS = {"COVID19", "USB3", "MP3", "MP4", "H2O", "CO2", "3D", "4K", "1080P", "720P", "2IN1", "3IN1",
               "N95", "KN95", "ASTM", "F963", "16CFR", "CFR1303", "1303", "AAA", "LED"}


def norm_upc(s: str) -> str:
    d = re.sub(r"\D", "", s or "")
    return d.lstrip("0") if 11 <= len(d) <= 14 else ""


def model_tokens(text: str) -> set:
    out = set()
    for m in MODEL_RE.findall((text or "").upper()):
        t = re.sub(r"[\-\./]", "", m)
        if not (4 <= len(t) <= 20):
            continue
        if UNIT_RE.match(t) or GENERIC_RE.match(t) or t in STOP_TOKENS:
            continue
        if re.fullmatch(r"(19|20)\d\d[A-Z]?", t):  # years
            continue
        if re.fullmatch(r"\d+[A-Z]{1,2}", t) and len(t) <= 5:  # 12V, 100W-like leftovers
            continue
        out.add(t)
    return out


def clean_date(s: str) -> str:
    m = re.search(r"\d{4}-\d{2}-\d{2}", s or "")
    return m.group(0) if m else ""


def us_company_product(title: str):
    m = re.match(r"^(.*?)\s+(?:Recalls?|Announces|Expands|Reannounces|Issues)\b\s*(.*)$", title or "", re.I)
    if not m:
        return "", title or ""
    company, rest = m.group(1), m.group(2)
    product = re.split(r"\bDue to\b|\bBecause\b|;", rest, maxsplit=1, flags=re.I)[0]
    return company.strip(), product.strip()


def ca_product(title: str) -> str:
    return re.split(r"\brecall(?:ed|s)?\b|\bdue to\b", title or "", maxsplit=1, flags=re.I)[0].strip()


# %% loaders
def load_us(path):
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        d = r["RecallDate"][:10]
        if d < SINCE:
            continue
        company, product = us_company_product(r["Title"])
        names = " ".join(p.get("Name", "") for p in r["Products"])
        text = " ".join([r["Title"], r["Description"], names])
        links = [i.get("URL", "") for i in r["Inconjunctions"]]
        rows.append({
            "us_id": r["RecallNumber"], "us_date": d, "us_title": r["Title"], "us_url": r["URL"],
            "us_company": company, "us_product": product, "us_names": names,
            "us_upcs": {norm_upc(u.get("UPC", "")) for u in r["ProductUPCs"]} - {""},
            "us_models": model_tokens(r["Description"] + " " + names),
            "us_origin": ";".join(c["Country"] for c in r["ManufacturerCountries"]),
            "us_ca_links": [u for u in links if "canada.ca" in u or "healthycanadians" in u or "hc-sc" in u],
            "us_any_joint": bool(links),
            "us_type": ";".join(p.get("Type", "") for p in r["Products"]),
            "us_text": text,
            "us_desc": r["Description"] + " " + names,
            "us_hazard": r["Title"] + " " + " ".join(h.get("Name", "") for h in r["Hazards"]),
        })
    return pd.DataFrame(rows)


def load_ca(bulk_path, pages_path):
    with open(bulk_path, encoding="utf-8-sig") as f:
        bulk = {r["NID"]: r for r in json.load(f) if r["Organization"] == "Consumer product safety"}
    pages = {}
    with open(pages_path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:  # partial last line while the scraper is still writing
                continue
            if o.get("http_status") == 200:
                pages[o["NID"]] = o
    rows = []
    for nid, p in pages.items():
        b = {k: ("" if v is None else v) for k, v in bulk.get(nid, {}).items()}  # some fields are null
        p = {k: ("" if v is None else v) for k, v in p.items()}
        d = clean_date(p.get("recall_date")) or clean_date(p.get("original_published_date"))
        tables = p.get("affected_tables") or []
        table_text = " ".join(" ".join(c for c in row) for t in tables for row in t)
        upcs = set()
        for t in tables:
            if not t:
                continue
            header = [h.upper() for h in t[0]]
            cols = [i for i, h in enumerate(header) if any(k in h for k in ("UPC", "GTIN", "EAN", "BARCODE", "BAR CODE"))]
            for row in t[1:]:
                for i in cols:
                    if i < len(row):
                        for chunk in re.split(r"[,;/]| or ", row[i]):
                            u = norm_upc(chunk)
                            if u:
                                upcs.add(u)
        text = " ".join([b.get("Title", ""), b.get("Product", ""), p.get("affected_products", ""), table_text])
        for m in re.findall(r"(?<!\d)(\d[\d ]{10,16}\d)(?!\d)", text):
            u = norm_upc(m)
            if u and len(re.sub(r"\D", "", m)) in (12, 13):
                upcs.add(u)
        rows.append({
            "ca_nid": nid, "ca_date": d, "ca_title": b.get("Title", ""), "ca_url": p.get("URL", ""),
            "ca_slug": p.get("URL", "").rstrip("/").split("/")[-1],
            "ca_brands": p.get("brands", ""), "ca_companies": p.get("companies", ""),
            "ca_product": ca_product(b.get("Title", "")) or b.get("Product", ""),
            "ca_upcs": upcs, "ca_models": model_tokens(p.get("affected_products", "") + " " + table_text),
            "ca_origin": p.get("place_of_origin", ""), "ca_category": p.get("category", ""),
            "ca_previous": p.get("previous_recalls", ""),
            "ca_affected": p.get("affected_products", "") + " " + table_text,
            "ca_hazard": b.get("Title", "") + " " + p.get("issue_text", ""),
            "ca_layout": p.get("layout", ""),
            "ca_joint_us": bool(p.get("joint_with_us_cpsc")),
            "ca_mentions_us": bool(p.get("mentions_us_cpsc")),
        })
    return pd.DataFrame(rows)


# %% answer-key
def days(a, b):
    return (date.fromisoformat(a) - date.fromisoformat(b)).days


def answer_key_pairs(us, ca, old_map_path=None, verbose=True):
    """(us_index, ca_index) pairs where the US recall links to the Canadian notice (declared joint recall).
    Old healthycanadians.gc.ca links are mapped through their redirects (old numeric IDs are not NIDs)."""
    old_map = {}
    if old_map_path and os.path.exists(old_map_path):
        with open(old_map_path, encoding="utf-8") as f:
            old_map = {k: v.get("final_url", "") for k, v in json.load(f).items() if v.get("status") == 200}
    slug_to_ca = {s: i for i, s in enumerate(ca.ca_slug)}
    pairs = set()
    n_links, n_old_unmapped = 0, 0
    for i, links in enumerate(us.us_ca_links):
        for u in links:
            n_links += 1
            if "healthycanadians.gc.ca" in u:
                if u not in old_map:
                    n_old_unmapped += 1
                    continue
                u = old_map[u]
            j = slug_to_ca.get(u.rstrip("/").split("/")[-1])
            if j is not None:
                pairs.add((i, j))
    if verbose:
        print(f"Answer key: {n_links} Canadian links on US recalls since {SINCE}; resolved to a scraped "
              f"Canadian consumer recall: {len(pairs)}; old links without redirect map: {n_old_unmapped}")
    return pairs


# ---- CLI ----
def main():
    us_path, bulk_path, pages_path, out_dir = sys.argv[1:5]
    old_map_path = sys.argv[5] if len(sys.argv) > 5 else None
    os.makedirs(out_dir, exist_ok=True)
    us = load_us(us_path)
    ca = load_ca(bulk_path, pages_path)
    ca = ca[ca["ca_date"] >= SINCE].reset_index(drop=True)
    print(f"US recalls since {SINCE}: {len(us)}")
    print(f"Canadian consumer recalls scraped with date since {SINCE}: {len(ca)}")
    print(f"  US with barcode: {(us.us_upcs.str.len() > 0).mean():.1%}; CA with barcode: {(ca.ca_upcs.str.len() > 0).mean():.1%}")
    print(f"  US with model token: {(us.us_models.str.len() > 0).mean():.1%}; CA with model token: {(ca.ca_models.str.len() > 0).mean():.1%}")

    us_idx = {r: i for i, r in enumerate(us.us_id)}
    pairs = defaultdict(lambda: {"methods": set()})

    # 1. answer key from US Inconjunctions links
    print()
    for i, j in answer_key_pairs(us, ca, old_map_path):
        pairs[(i, j)]["methods"].add("answer_key")

    # 2. barcode
    upc_to_ca = defaultdict(set)
    for j, s in enumerate(ca.ca_upcs):
        for u in s:
            upc_to_ca[u].add(j)
    for i, s in enumerate(us.us_upcs):
        for u in s:
            for j in upc_to_ca.get(u, ()):
                pairs[(i, j)]["methods"].add("barcode")

    # 3. rare model tokens
    df_us = Counter(t for s in us.us_models for t in s)
    df_ca = Counter(t for s in ca.ca_models for t in s)
    tok_to_ca = defaultdict(set)
    for j, s in enumerate(ca.ca_models):
        for t in s:
            if df_ca[t] <= 3:
                tok_to_ca[t].add(j)
    for i, s in enumerate(us.us_models):
        company_tok = re.sub(r"[^A-Z0-9]", "", us.us_company[i].upper())
        for t in s:
            if df_us[t] > 3 or (company_tok and (t in company_tok or company_tok in t)):
                continue  # common token, or the token is just the company name (e.g. "Sauna360")
            for j in tok_to_ca.get(t, ()):
                if abs(days(ca.ca_date[j], us.us_date[i])) <= DATE_WINDOW_DAYS:
                    p = pairs[(i, j)]
                    p["methods"].add("model")
                    p.setdefault("shared_models", set()).add(t)

    # 4. fuzzy text: company+product strings
    us_str = (us.us_company + " " + us.us_product).str.lower().tolist()
    ca_str = (ca.ca_brands + " " + ca.ca_product).str.lower().tolist()
    sim = process.cdist(us_str, ca_str, scorer=fuzz.token_set_ratio, workers=-1, score_cutoff=70)
    comp = process.cdist(us.us_company.str.lower().tolist(),
                         (ca.ca_brands + " " + ca.ca_companies + " " + ca.ca_title).str.lower().tolist(),
                         scorer=fuzz.partial_ratio, workers=-1)
    us_dates = pd.to_datetime(us.us_date).values
    ca_dates = pd.to_datetime(ca.ca_date).values
    import numpy as np
    dd = np.abs((us_dates[:, None] - ca_dates[None, :]).astype("timedelta64[D]").astype(int))

    # calibrate on answer key: score distributions of known joint pairs
    key = [(i, j) for (i, j), p in pairs.items() if "answer_key" in p["methods"]]
    if key:
        ks = np.array([sim[i, j] for i, j in key])
        kc = np.array([comp[i, j] for i, j in key])
        print(f"Answer-key pairs: text score median {np.median(ks):.0f}, 10th pct {np.percentile(ks, 10):.0f}; "
              f"company score median {np.median(kc):.0f}, 10th pct {np.percentile(kc, 10):.0f}")
    TEXT_T, COMP_T = 85, 85
    cand = np.argwhere((sim >= TEXT_T) & (comp >= COMP_T) & (dd <= DATE_WINDOW_DAYS))
    for i, j in cand:
        pairs[(int(i), int(j))]["methods"].add("text")

    # assemble
    out = []
    for (i, j), p in pairs.items():
        u, c = us.iloc[i], ca.iloc[j]
        lag = days(c.ca_date, u.us_date)
        out.append({
            "us_id": u.us_id, "us_date": u.us_date, "ca_nid": c.ca_nid, "ca_date": c.ca_date,
            "lag_days_ca_minus_us": lag, "methods": "+".join(sorted(p["methods"])),
            "answer_key": "answer_key" in p["methods"], "barcode": "barcode" in p["methods"],
            "model": "model" in p["methods"], "text": "text" in p["methods"],
            "shared_models": " ".join(sorted(p.get("shared_models", []))),
            "text_score": float(sim[i, j]), "company_score": float(comp[i, j]),
            "us_any_joint": u.us_any_joint, "us_title": u.us_title, "ca_title": c.ca_title,
            "us_url": u.us_url, "ca_url": c.ca_url, "us_origin": u.us_origin, "ca_category": c.ca_category,
        })
    m = pd.DataFrame(out)
    # tiers:
    #   confirmed - answer key (agency-declared joint recall) or shared barcode
    #   probable  - 2+ automated signals, or 1 signal + company/brand match (>=85) within a year
    #   weak      - anything else (kept for inspection, not used for lag statistics)
    m["n_auto_signals"] = m[["barcode", "model", "text"]].sum(axis=1)
    probable = (m.n_auto_signals >= 2) | ((m.n_auto_signals == 1) & (m.company_score >= 85) & (m.lag_days_ca_minus_us.abs() <= 365))
    m["tier"] = np.select([m.answer_key | m.barcode, probable], ["confirmed", "probable"], "weak")
    tier_rank = m.tier.map({"confirmed": 0, "probable": 1, "weak": 2})
    # one-to-one: keep each US recall's best Canadian partner and vice versa
    m["_rank"] = list(zip(tier_rank, -m.n_auto_signals, -m.text_score, m.lag_days_ca_minus_us.abs()))
    m = m.sort_values("_rank")
    m["best_for_us"] = ~m.duplicated("us_id")
    m["best_for_ca"] = ~m.duplicated("ca_nid")
    m["one_to_one"] = m.best_for_us & m.best_for_ca
    m = m.drop(columns="_rank").sort_values(["tier", "us_date"])
    m.to_csv(os.path.join(out_dir, "us_ca_matches.csv"), index=False, encoding="utf-8")

    print(f"\nPairs found: {len(m)}  by tier: {m.tier.value_counts().to_dict()}")
    print("By method combination:")
    print(m.methods.value_counts().to_string())
    if key:
        auto_found = m[m.answer_key & (m.n_auto_signals > 0)]
        print(f"\nAnswer-key recall of automated matching: {len(auto_found)}/{int(m.answer_key.sum())} "
              f"= {len(auto_found)/max(1, m.answer_key.sum()):.1%}")
        for meth in ("barcode", "model", "text"):
            print(f"  {meth}: {int((m.answer_key & m[meth]).sum())}")
    used = m[m.one_to_one & m.tier.isin(["confirmed", "probable"])].copy()
    used.to_csv(os.path.join(out_dir, "us_ca_matched_products.csv"), index=False, encoding="utf-8")
    print(f"\nOne-to-one matched products (confirmed + probable): {len(used)}  "
          f"{used.tier.value_counts().to_dict()}")

    def lag_summary(df, label):
        lag = df.lag_days_ca_minus_us
        if not len(lag):
            print(f"{label}: none")
            return
        print(f"{label} (n={len(lag)}): same day {(lag == 0).mean():.1%}; |lag|<=7d {(lag.abs() <= 7).mean():.1%}; "
              f"CA later >30d {(lag > 30).mean():.1%}; US later >30d {(lag < -30).mean():.1%}; "
              f"median {lag.median():.0f}, median |lag| {lag.abs().median():.0f}, p90 |lag| {lag.abs().quantile(.9):.0f}")

    lag_summary(used, "All matched")
    lag_summary(used[used.answer_key], "Declared joint recalls")
    lag_summary(used[~used.answer_key], "Not declared joint")
    used["year"] = used.us_date.str[:4]
    print("\nMatched products per US recall year:", used.groupby("year").size().to_dict())


if __name__ == "__main__":
    main()
