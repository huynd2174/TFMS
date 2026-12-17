"""Build notebooks/00_complete_analysis.ipynb from the narrative below and the modules in src/tfms.

The notebook must run on Kaggle with nothing but the CSV dataset attached, so the toolkit
modules are copied into it as code cells. Their text is taken from src/tfms at build time,
and tests/test_notebook.py fails if the notebook and the package drift apart.

Usage:
    python scripts/build_notebook.py            # write the notebook (no outputs)
    python scripts/build_notebook.py --check    # exit 1 if the committed notebook is out of date
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "00_complete_analysis.ipynb"
NARRATIVE = ROOT / "scripts" / "notebook_cells.py"
TOOLKIT_MODULES = ["visualization", "data", "features", "models", "backtest", "garch", "metrics",
                   "strategy", "analysis", "sentiment", "pipeline", "original", "dashboard"]
SQL_FILES = sorted((ROOT / "sql").glob("*.sql"))


def toolkit_source(module: str) -> str:
    src = (ROOT / "src" / "tfms" / f"{module}.py").read_text()
    lines = []
    skipping = False
    for line in src.splitlines():
        if line.startswith("from __future__"):
            continue
        if re.match(r"^from \.\w+ import \($", line):
            skipping = True
            continue
        if skipping:
            skipping = not line.startswith(")")
            continue
        if re.match(r"^from \.\w+ import ", line):
            continue
        lines.append(line.replace("Path(__file__).resolve().parents[2]", "REPO_ROOT"))
    body = "\n".join(lines).strip("\n")
    return f"# ---- toolkit: src/tfms/{module}.py (copied by scripts/build_notebook.py) ----\n{body}\n"


def sql_cell(path: Path) -> str:
    text = path.read_text().strip()
    var = "SQL_" + path.stem.split("_", 1)[1].upper()
    return f'{var} = """\n{text}\n"""\n'


def build() -> nbformat.NotebookNode:
    sys.path.insert(0, str(ROOT / "scripts"))
    import notebook_cells  # noqa: E402

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = []
    for kind, text in notebook_cells.CELLS:
        if kind == "md":
            cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))
        elif kind == "code":
            cells.append(nbformat.v4.new_code_cell(text.strip("\n")))
        elif kind == "toolkit":
            for m in TOOLKIT_MODULES:
                cells.append(nbformat.v4.new_code_cell(toolkit_source(m).strip("\n")))
        elif kind == "sql":
            cells.append(nbformat.v4.new_code_cell("\n".join(sql_cell(p) for p in SQL_FILES).strip("\n")))
        else:
            raise ValueError(kind)
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"
    nb.cells = cells
    return nb


def sources(nb) -> list[tuple[str, str]]:
    return [(c.cell_type, c.source) for c in nb.cells]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build()
    if args.check:
        current = nbformat.read(NB_PATH, as_version=4)
        if sources(current) != sources(nb):
            print(f"{NB_PATH.relative_to(ROOT)} is out of date: run python scripts/build_notebook.py")
            return 1
        print("notebook is up to date")
        return 0
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, NB_PATH)
    print(f"wrote {NB_PATH.relative_to(ROOT)} ({len(nb.cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
