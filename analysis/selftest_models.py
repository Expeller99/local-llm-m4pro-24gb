#!/usr/bin/env python3
"""Synthetic test of the model table: three made-up models, no LM Studio, nothing downloaded.

1. writes a test registry (bench/models.toml + three fake entries: a MoE, a dense model, a small model without tools)
   into a temporary folder;
2. runs `bench/suite.py <key> --dry-run` for each fake model (fake server, rows go to the temporary folder);
3. builds and executes analysis_models_ru/en.ipynb on the two real models of the paper plus the three fake ones;
4. checks that no cell failed, that every model is in the tables and that the skipped blocks carry their reason.
The fake rows are not realistic (the dry run answers almost everything wrong): the test checks the plumbing, not numbers.

Run (from the repository root):
  uv run --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter \\
      python analysis/selftest_models.py [--keep]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKES = {
    "fake-moe-30b-a3b": dict(name="Fake-MoE-30B-A3B", family="fakemoe", arch="moe", params_b=30.5, active_params_b=3.3,
                             quant="Q3_K_XL", bytes=13_800_000_000),
    "fake-dense-14b": dict(name="Fake-Dense-14B", family="fakedense", params_b=14.0, quant="Q4_K_M", bytes=8_900_000_000),
    "fake-tiny-4b": dict(name="Fake-Tiny-4B", family="fakedense", params_b=4.0, quant="Q8_0", bytes=4_300_000_000,
                         template={"tools": False}),
}


def toml_entry(key: str, e: dict, out: Path) -> str:
    lines = [f'[models."{key}"]']
    for k, v in e.items():
        if k != "template":
            lines.append(f"{k} = {json.dumps(v)}")
    lines.append(f'gguf = "fake/{e["name"]}.gguf"')
    lines.append(f'results = "{out / key}"')
    for k, v in e.get("template", {}).items():
        lines += [f'[models."{key}".template]', f"{k} = {json.dumps(v)}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="models-selftest-"))
    src = (ROOT / "bench" / "models.toml").read_text()
    cut = src.rfind("\n", 0, src.index("template for a new model")) + 1
    reg = tmp / "models_test.toml"
    reg.write_text(src[:cut] + "\n" + "\n".join(toml_entry(k, e, tmp) for k, e in FAKES.items()))
    for k in FAKES:
        subprocess.run([sys.executable, str(ROOT / "bench" / "suite.py"), k, "--dry-run", "--registry", str(reg),
                        "--out", str(tmp / k)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    env = {**os.environ, "LLM_REGISTRY": str(reg)}
    subprocess.run([sys.executable, str(ROOT / "analysis" / "build_paper.py"), "--target", "models", "--execute",
                    "--out", str(tmp / "out")], cwd=ROOT, check=True, env=env)
    problems = []
    for lang in ("ru", "en"):
        nb = json.loads((tmp / "out" / f"analysis_models_{lang}.ipynb").read_text())
        outs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"]]
        problems += [f"{lang}: cell error {o['ename']}: {o['evalue']}" for o in outs if o["output_type"] == "error"]
        text = json.dumps(outs, ensure_ascii=False)
        problems += [f"{lang}: {e['name']} missing from the tables" for e in FAKES.values() if e["name"] not in text]
        tools = "модель не вызывает инструменты" if lang == "ru" else "the model does not call tools"
        if tools not in text:
            problems.append(f"{lang}: the skip reason of Fake-Tiny-4B is not shown")
        imgs = sum("image/png" in o.get("data", {}) for o in outs)
        if imgs < 5:
            problems.append(f"{lang}: {imgs} figures, expected 5")
    print("\n".join(problems) if problems else f"OK: {len(FAKES)} fake models + the paper's two, both languages, no errors")
    if "--keep" in sys.argv:
        print("kept:", tmp)
    else:
        shutil.rmtree(tmp)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
