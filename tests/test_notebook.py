"""The Kaggle notebook must be valid and contain the current toolkit code."""

import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "00_complete_analysis.ipynb"


def test_notebook_is_valid_nbformat():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    headings = [line for c in nb.cells if c.cell_type == "markdown" for line in c.source.splitlines() if line.startswith("#")]
    for section in ["## 1. Project overview", "## 7. Data quality assessment", "## 11. SQL analysis",
                    "## 13. Modeling", "## 15. Key findings", "## 17. Limitations", "## 19. References"]:
        assert section in headings, section


def test_notebook_matches_src_package():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebook.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_notebook_has_no_absolute_local_paths_or_secrets():
    text = NB.read_text()
    for bad in ["C:/Users", "/home/", "/Users/"]:
        assert bad not in text, bad
    # a 32-character hex string is what the leaked NewsAPI key looked like
    assert not re.search(r"api_key\s*=\s*[\\]?['\"][0-9a-f]{20,}", text)
    assert not re.search(r"\b[0-9a-f]{32}\b", text)
