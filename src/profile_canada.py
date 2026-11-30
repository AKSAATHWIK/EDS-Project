"""Quick profile of the Health Canada bulk file: organisations, categories, archived share."""
import sys
from collections import Counter
import json

path = sys.argv[1]
with open(path, encoding="utf-8-sig") as f:
    recs = json.load(f)

org = Counter(r["Organization"] for r in recs)
print("Organization:")
for k, v in org.most_common():
    print(f"  {v:6d}  {k}")

consumer = [r for r in recs if r["Organization"] == "Consumer product safety"]
print("\nConsumer products categories (top 25):")
for k, v in Counter(r["Category"] for r in consumer).most_common(25):
    print(f"  {v:6d}  {k}")
print("\nArchived counts:", Counter(r["Archived"] for r in recs))
print("Last updated range (consumer):", min(r["Last updated"] for r in consumer), max(r["Last updated"] for r in consumer))
print("\nSample consumer NIDs:", [r["NID"] for r in consumer[:5]])
for r in consumer[:3]:
    print(r["NID"], r["Title"], "|", r["Product"])
