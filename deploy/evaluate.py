"""Reproduce the V2 offline firewall results, without the optional cloud judge."""
import csv
from collections import Counter
from ml.firewall_engine import FirewallEngine

engine = FirewallEngine()
counts = Counter()
for split in ["test", "val"]:
    counts.clear()
    with open(f"data/processed/{split}.csv", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            result = engine.inspect_prompt(row["text"], sensitivity="balanced")
            counts[int(row["label"]), int(not result.allowed)] += 1
    print(split, "actual/predicted", counts, flush=True)
