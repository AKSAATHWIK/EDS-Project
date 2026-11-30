"""Resolve old healthycanadians.gc.ca recall links (found in US joint-recall fields) to current
recalls-rappels.canada.ca URLs by following redirects. The old numeric IDs are NOT the current NIDs.

Usage: python -I src/resolve_old_links.py <us_json> <out_json> [--since 2015]
Resumable: links already in <out_json> are skipped.
"""
# %% resolver
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

UA = "eds-recall-research-pilot/0.1 (student research; python-requests)"
local = threading.local()


def resolve(url):
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers["User-Agent"] = UA
    for attempt in range(3):
        try:
            r = local.s.get(url, timeout=30, allow_redirects=True)
            time.sleep(0.6)
            return url, {"status": r.status_code, "final_url": r.url}
        except requests.RequestException as e:
            time.sleep(5 * (attempt + 1))
            err = str(e)
    return url, {"status": None, "error": err}


def resolve_links(us_json, out_json, since="2015"):
    """Follow redirects of every old healthycanadians.gc.ca link cited by a US recall (resumable)."""
    with open(us_json, encoding="utf-8-sig") as f:
        us = json.load(f)
    links = sorted({i["URL"] for r in us if r["RecallDate"] >= since for i in r["Inconjunctions"]
                    if "healthycanadians.gc.ca" in i.get("URL", "")})
    done = {}
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            done = json.load(f)
    todo = [u for u in links if u not in done or done[u].get("status") != 200]
    print(f"old links: {len(links)}, to resolve: {len(todo)}", flush=True)
    with ThreadPoolExecutor(2) as ex:
        for k, (u, res) in enumerate(ex.map(resolve, todo), 1):
            done[u] = res
            if k % 50 == 0:
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(done, f, indent=0)
                print(f"{k}/{len(todo)}", flush=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=0)
    ok = sum(1 for v in done.values() if v.get("status") == 200 and "recalls-rappels.canada.ca" in v.get("final_url", ""))
    print(f"resolved to current site: {ok}/{len(done)}")


# ---- CLI ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("us_json")
    ap.add_argument("out_json")
    ap.add_argument("--since", default="2015")
    a = ap.parse_args()
    resolve_links(a.us_json, a.out_json, a.since)


if __name__ == "__main__":
    main()
