"""Scrape Health Canada consumer-product recall pages for fields missing from the bulk file.

The open-data JSON gives NID, title, URL, product and "Last updated" only. Each recall page also has:
recall date, original published date, brand(s), companies, units sold, time period sold,
place of origin, and the "Affected products" text (model numbers, sometimes UPC tables).

Usage:
  python -I src/scrape_canada.py <bulk_json> <out_jsonl> [--since 2015] [--limit N] [--workers 2]

Resumable: NIDs already present in <out_jsonl> are skipped. Polite: small worker pool + delay.
"""
# %% scraper-setup
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import requests
from bs4 import BeautifulSoup

UA = "eds-recall-research-pilot/0.1 (student research; python-requests)"
DELAY = 0.6  # seconds each worker waits between requests

session_local = threading.local()


def get_session():
    if not hasattr(session_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = UA
        session_local.s = s
    return session_local.s


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def section_text(soup, heading: str) -> str:
    """Text under an <h2>/<h3> whose text equals heading, up to the next heading of same or higher level."""
    for h in soup.find_all(["h2", "h3"]):
        if clean(h.get_text()).lower() == heading.lower():
            parts = []
            for sib in h.find_next_siblings():
                if sib.name in ("h2", "h3") or (sib.name == "details"):
                    break
                parts.append(sib.get_text(" ", strip=True))
            return clean(" ".join(parts))
    return ""


DETAIL_KEYS = [
    "Original published date", "Alert / recall type", "Category", "Companies", "Published by",
    "Audience", "Recall date", "Identification number", "Number Sold", "Time Period Sold",
    "Place of Origin",
]


def parse_details(details_text: str) -> dict:
    """Split 'Key value Key value ...' text from the collapsible boxes into a dict using known keys."""
    out = {}
    pattern = "(" + "|".join(re.escape(k) for k in DETAIL_KEYS) + ")"
    pieces = re.split(pattern, details_text)
    # pieces: [pre, key1, val1, key2, val2, ...]
    for i in range(1, len(pieces) - 1, 2):
        out[pieces[i]] = clean(pieces[i + 1])
    return out


# %% scraper-parse
def to_iso(s: str) -> str:
    """'October 27, 2021' or '2021-10-27' -> '2021-10-27' ('' if unparseable)."""
    s = clean(s).rstrip(".")
    m = re.search(r"\d{4}-\d{2}-\d{2}", s)
    if m:
        return m.group(0)
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


def h4_sections(main) -> dict:
    """Legacy layout: <h4>Product description</h4> ... text until the next h2/h3/h4."""
    out = {}
    for h in main.find_all("h4"):
        parts = []
        for sib in h.find_next_siblings():
            if sib.name in ("h2", "h3", "h4"):
                break
            parts.append(sib.get_text(" ", strip=True))
        key = clean(h.get_text()).lower()
        out[key] = clean((out.get(key, "") + " " + " ".join(parts)))
    return out


def dl_pairs(main) -> dict:
    """<dt>Starting date:</dt><dd>October 27, 2021</dd> -> {'starting date': 'October 27, 2021'} (first wins)."""
    out = {}
    for dt in main.find_all("dt"):
        dd = dt.find_next_sibling("dd")
        key = clean(dt.get_text()).rstrip(":").lower()
        if dd is not None and key not in out:
            out[key] = clean(dd.get_text(" "))
    return out


def all_tables(main):
    tables = []
    for tb in main.find_all("table"):
        rows = []
        for tr in tb.find_all("tr"):
            cells = [clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def parse_page(html: str) -> dict:
    """Parse one recall page, in either the modern or the legacy layout, into a dict of fields."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup
    rec = {}
    boxes = {}
    for d in main.find_all("details"):
        summ = d.find("summary")
        key = clean(summ.get_text()) if summ else ""
        boxes[key] = clean(d.get_text(" "))
    det = {}
    for k in ("Background", "Details"):
        if k in boxes:
            det.update(parse_details(boxes[k]))
    det = {k.lower().replace(" / ", "_").replace(" ", "_"): v for k, v in det.items()}
    dl = dl_pairs(main)
    h4 = h4_sections(main)
    legacy = "starting date" in dl or "posting date" in dl
    rec["layout"] = "legacy" if legacy else "modern"
    rec["brands"] = clean(boxes.get("Brand(s)", "").replace("Brand(s)", "", 1))
    rec["recall_date"] = to_iso(det.get("recall_date", "")) or to_iso(dl.get("starting date", ""))
    rec["original_published_date"] = to_iso(det.get("original_published_date", "")) or to_iso(dl.get("posting date", ""))
    rec["category"] = det.get("category", "") or dl.get("subcategory", "")
    rec["alert_recall_type"] = det.get("alert_recall_type", "") or dl.get("type of communication", "")
    rec["identification_number"] = det.get("identification_number", "") or dl.get("identification number", "")
    rec["number_sold"] = det.get("number_sold", "") or h4.get("number sold", "")
    rec["time_period_sold"] = det.get("time_period_sold", "") or h4.get("time period sold", "")
    rec["place_of_origin"] = det.get("place_of_origin", "") or h4.get("place of origin", "")
    rec["companies"] = det.get("companies", "") or h4.get("companies", "")
    if legacy:
        names = []
        aff = next((h for h in main.find_all("h2") if clean(h.get_text()).lower() == "affected products"), None)
        if aff is not None:
            for sib in aff.find_next_siblings():
                if sib.name == "h2":
                    break
                names += [clean(x.get_text()) for x in ([sib] if sib.name == "h3" else sib.find_all("h3"))]
        rec["affected_products"] = clean(" ; ".join(names) + " " + h4.get("product description", ""))
        rec["issue_text"] = h4.get("hazard identified", "")
    else:
        rec["affected_products"] = section_text(main, "Affected products")
        rec["issue_text"] = section_text(main, "Issue")
    rec["affected_tables"] = all_tables(main)
    rec["previous_recalls"] = clean(boxes.get("Previous recalls or alerts", "").replace("Previous recalls or alerts", "", 1))
    text = clean(main.get_text(" "))
    m = re.search(r"[^.]*\bjoint recall\b[^.]*\.", text, re.I)
    rec["joint_recall_sentence"] = clean(m.group(0)) if m else ""
    rec["joint_with_us_cpsc"] = bool(m and re.search(r"Consumer Product Safety Commission|CPSC", m.group(0)))
    rec["mentions_us_cpsc"] = bool(re.search(r"Consumer Product Safety Commission|US CPSC|U\.S\. CPSC", text))
    rec["main_text"] = text
    return rec


# %% scraper-fetch
def fetch(nid: str, url: str) -> dict:
    s = get_session()
    for attempt in range(3):
        try:
            r = s.get(url, timeout=30)
            if r.status_code == 200:
                rec = parse_page(r.text)
                rec.update({"NID": nid, "URL": url, "http_status": 200})
                time.sleep(DELAY)
                return rec
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            time.sleep(DELAY)
            return {"NID": nid, "URL": url, "http_status": r.status_code}
        except requests.RequestException as e:
            time.sleep(5 * (attempt + 1))
            err = str(e)
    return {"NID": nid, "URL": url, "http_status": None, "error": err}


def scrape_pages(bulk_json, out_jsonl, since="2015", limit=0, workers=2):
    """Fetch and parse every Canadian consumer-product recall page updated since `since` (resumable)."""
    with open(bulk_json, encoding="utf-8-sig") as f:
        bulk = json.load(f)
    todo = [r for r in bulk if r["Organization"] == "Consumer product safety" and r["Last updated"] >= since]

    done = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    if o.get("http_status") == 200:
                        done.add(o["NID"])
                except json.JSONDecodeError:
                    pass
    todo = [r for r in todo if r["NID"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"to fetch: {len(todo)} (already done: {len(done)})", flush=True)

    lock = threading.Lock()
    n = 0
    t0 = time.time()
    with open(out_jsonl, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, r["NID"], r["URL"]) for r in todo]
        for fu in as_completed(futs):
            rec = fu.result()
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
                if n % 100 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)


# ---- CLI ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bulk_json")
    ap.add_argument("out_jsonl")
    ap.add_argument("--since", default="2015")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    scrape_pages(a.bulk_json, a.out_jsonl, a.since, a.limit, a.workers)


if __name__ == "__main__":
    sys.exit(main())
