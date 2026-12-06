#!/usr/bin/env python3
"""Builds the paper notebooks analysis_ru.ipynb and analysis_en.ipynb from paper_ru.md / paper_en.md and cells.py,
and (--target models) the model-table notebooks analysis_models_ru/en.ipynb from models_ru/en.md and cells_models.py.

In the text files:
  <!-- code: name -->   a code cell from cells.py
  {{name}}              a number from values.py (computed from the raw data at build time)
Both languages must place the same code cells in the same order; the build stops otherwise.

Run (from the repository root):
  uv run --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter \\
      python analysis/build_paper.py [--execute] [--target paper|models] [--out DIR]
--out writes the notebooks (and the model-table figures) to another folder; it is used by the synthetic test with
LLM_REGISTRY=<a test models.toml>. The paper's READMEs are written only for --target paper without --out.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import cells  # noqa: E402
import cells_models  # noqa: E402

MARK = re.compile(r"^<!-- code: (\w+) -->\s*$", re.M)
VAR = re.compile(r"\{\{(\w+)\}\}")


def parse(text: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    for m in MARK.finditer(text):
        md = text[pos:m.start()].strip("\n")
        if md.strip():
            out.append(("markdown", md))
        out.append(("code", m.group(1)))
        pos = m.end()
    tail = text[pos:].strip("\n")
    if tail.strip():
        out.append(("markdown", tail))
    return out


def fill(text: str, V: dict[str, str]) -> str:
    missing = sorted({k for k in VAR.findall(text) if k not in V})
    if missing:
        raise SystemExit(f"unknown values in text: {missing}")
    return VAR.sub(lambda m: V[m.group(1)], text)


def notebook(parts: list[tuple[str, str]], lang: str, CELLS: dict[str, str]) -> dict:
    cells = []
    for i, (kind, body) in enumerate(parts):
        if kind == "code":
            src = CELLS[body].replace("__LANG__", lang)
            cells.append({"cell_type": "code", "id": f"{lang}-{i:03d}", "metadata": {"name": body}, "source": src,
                          "execution_count": None, "outputs": []})
        else:
            cells.append({"cell_type": "markdown", "id": f"{lang}-{i:03d}", "metadata": {}, "source": body})
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def arg(name: str, default: str | None = None) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main() -> None:
    warnings.filterwarnings("ignore")
    target, out_dir = arg("--target", "paper"), arg("--out")
    dest = Path(out_dir).resolve() if out_dir else ROOT
    dest.mkdir(parents=True, exist_ok=True)
    if target == "models":
        CELLS, V, src, name = cells_models.CELLS, {}, "models_{lang}.md", "analysis_models_{lang}.ipynb"
    else:
        import values
        CELLS, V, src, name = cells.CELLS, values.compute(), "paper_{lang}.md", "analysis_{lang}.ipynb"
    texts = {lang: (HERE / src.format(lang=lang)).read_text() for lang in ("ru", "en") if (HERE / src.format(lang=lang)).exists()}
    seqs = {lang: [b for k, b in parse(t) if k == "code"] for lang, t in texts.items()}
    if len(set(map(tuple, seqs.values()))) > 1:
        raise SystemExit(f"code cells differ between languages: {seqs}")
    for lang, text in texts.items():
        unknown = [b for b in seqs[lang] if b not in CELLS]
        if unknown:
            raise SystemExit(f"unknown code cells: {unknown}")
        nb = notebook(parse(fill(text, V)), lang, CELLS)
        out = dest / name.format(lang=lang)
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        print("wrote", out.name, len(nb["cells"]), "cells")
        if "--execute" in sys.argv:
            # the kernel runs in the notebook's folder, and the cells import from analysis/: run it in the repository root
            run = out if out.parent == ROOT else ROOT / f".build_{out.name}"
            if run != out:
                out.replace(run)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            str(run), "--ExecutePreprocessor.timeout=900"], cwd=ROOT, check=True)
            if run != out:
                run.replace(out)
            figures(out, lang, dest)
    if target != "paper" or out_dir:
        return
    # README.md (English) and README.ru.md from the same values
    for lang, name in (("en", "README.md"), ("ru", "README.ru.md")):
        src = HERE / f"readme_{lang}.md"
        if src.exists():
            (ROOT / name).write_text(fill(src.read_text(), V))
            print("wrote", name)


# code cell -> assets/<lang>/<name>.png for the READMEs (the first image of the cell)
FIGURES = {"decode_ceiling": "speed", "quality_main": "quality", "lb_choice": "models"}


def figures(nb_path: Path, lang: str, dest: Path = ROOT) -> None:
    import base64
    nb = json.loads(nb_path.read_text())
    errors = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"] if o["output_type"] == "error"]
    if errors:
        raise SystemExit(f"{nb_path.name}: {len(errors)} cells failed: {[e['ename'] for e in errors]}")
    (dest / "assets" / lang).mkdir(parents=True, exist_ok=True)
    for c in nb["cells"]:
        name = FIGURES.get(c.get("metadata", {}).get("name"))
        png = next((o["data"]["image/png"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})), None)
        if name and png:
            (dest / "assets" / lang / f"{name}.png").write_bytes(base64.b64decode(png))


if __name__ == "__main__":
    main()
