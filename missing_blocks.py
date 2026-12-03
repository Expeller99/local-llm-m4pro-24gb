#!/usr/bin/env python3
"""Print the comma-separated bench3 blocks that have fewer rows than planned (a crashed or skipped block)."""
import json
from collections import Counter
from pathlib import Path

EXPECTED = {"mtp_prefill": 24, "mtp_tune": 40, "prefix_reuse": 18, "kv_quant": 20, "batch": 20, "ctx": 40,
            "offload": 20, "sustained": 20}
f = Path(__file__).resolve().parent / "results" / "bench2.jsonl"
rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
got = Counter(r["block"] for r in rows if r.get("kind") != "error")
print(",".join(b for b, n in EXPECTED.items() if got[b] < n))
