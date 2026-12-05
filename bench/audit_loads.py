"""Match every SDK-variant row to the llama-server load that actually served it (from LM Studio's server log).

LM Studio silently respawns the model with its default context (8192) if a load runs out of GPU memory, so the
variant label alone does not prove which context a row was measured at. Writes results/load_audit.csv.
"""
import csv, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
LOGS = sorted(Path.home().glob(".lmstudio/server-logs/*/*.log"))
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")

loads = []  # (ts, n_ctx_slot, oom_during_load)
for log in LOGS:
    cur = None
    for line in log.read_text(errors="replace").splitlines():
        m = TS.match(line)
        ts = m.group(1).replace(" ", "T") if m else None
        if "load_model: loading model" in line:
            cur = {"ts": ts, "ctx": None, "oom": False}
            loads.append(cur)
        elif cur is not None and "n_ctx_slot = " in line:
            cur["ctx"] = int(line.split("n_ctx_slot = ")[1].split(",")[0])
            cur["ready_ts"] = ts
        elif cur is not None and ("status 5" in line or "OutOfMemory" in line):
            cur["oom"] = True
loads.sort(key=lambda l: l["ts"] or "")

EXPECT = {}
for name, cfg in {**dict(A_mmap_ctx32k=32768, B_ram_ctx32k=32768, C_ram_ctx16k_kvq8=16384, D_mmap_ctx8k=8192,
                         FA_on_batch512=32768, FA_on_batch2048=32768, FA_off_batch512=32768,
                         ctx4k=4096, ctx48k=49152, ctx64k=65536, ctx64k_kvq8=65536)}.items():
    EXPECT[name] = cfg

RESDIR = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")  # e.g. results/qwen3.5-9b
rows = [json.loads(l) for l in (RESDIR / "bench2.jsonl").read_text().splitlines() if l.strip()]
out = []
for r in rows:
    if not r.get("variant") or r.get("kind") == "error" or "ts" not in r:
        continue
    # r["ts"] is written when the request ENDS, and the next variant's load can start in that same second, so only
    # loads strictly before it count. (A JIT respawn triggered by the request itself is still caught: it starts
    # seconds before the request ends.)
    served = [l for l in loads if l["ts"] and l["ts"] < r["ts"]]
    if not served:
        continue
    l = served[-1]
    exp = EXPECT.get(r["variant"])
    m_ = re.search(r"ctx(\d+)k", r["variant"])
    if exp is None and m_:
        exp = int(m_.group(1)) * 1024
    out.append({"ts": r["ts"], "block": r["block"], "variant": r["variant"], "round": r.get("round"),
                "kind": r.get("kind"), "load_ts": l["ts"], "served_ctx": l["ctx"], "expected_ctx": exp,
                "oom_at_load": l["oom"], "valid": (exp is None or l["ctx"] == exp) and not l["oom"]})
with open(RESDIR / "load_audit.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
bad = [o for o in out if not o["valid"]]
from collections import Counter
print("rows checked:", len(out), "| invalid:", len(bad))
for k, v in Counter((o["block"], o["variant"], o["served_ctx"], o["expected_ctx"], o["oom_at_load"]) for o in bad).items():
    print(" ", k, v)
print("variants without expected ctx:", sorted({o["variant"] for o in out if o["expected_ctx"] is None}))
