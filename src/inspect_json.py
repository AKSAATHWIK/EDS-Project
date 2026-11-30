"""Print the shape of a JSON file: top-level type, record count, keys and one sample record."""
import json
import sys


def main(path: str, n_samples: int = 1) -> None:
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    print("top-level type:", type(data).__name__)
    if isinstance(data, dict):
        print("top-level keys:", list(data.keys())[:30])
        # find the first list value, assume it holds the records
        for k, v in data.items():
            if isinstance(v, list):
                print(f"using list under key {k!r}")
                data = v
                break
    if isinstance(data, list):
        print("records:", len(data))
        keys = {}
        for rec in data:
            if isinstance(rec, dict):
                for k in rec:
                    keys[k] = keys.get(k, 0) + 1
        print("keys (count of records having them):")
        for k, c in sorted(keys.items(), key=lambda x: -x[1]):
            print(f"  {k}: {c}")
        for rec in data[:n_samples]:
            print("--- sample ---")
            print(json.dumps(rec, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
