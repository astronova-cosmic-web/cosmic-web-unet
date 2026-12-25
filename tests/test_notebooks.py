"""Static checks of the notebooks (they run on Colab, not in CI): valid JSON notebooks, code that
compiles, ``cosmicweb`` imports that exist, no outputs and no data links committed."""

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


def code_cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return [("".join(c["source"]), c) for c in nb["cells"] if c["cell_type"] == "code"]


def as_python(src: str) -> str:
    """Replace IPython lines (``!cmd``, ``%magic``) with ``pass`` at the same indentation."""
    return "\n".join(re.sub(r"^(\s*)[!%].*$", r"\1pass", line) for line in src.splitlines())


def test_there_are_notebooks():
    names = {p.name for p in NOTEBOOKS}
    assert {"train.ipynb", "ps_loss.ipynb", "run_plan.ipynb", "results_tables.ipynb", "evaluate_test.ipynb",
            "figures.ipynb", "seed_comparison.ipynb", "des_gate.ipynb"} <= names


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid(path):
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.read(path, as_version=4))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_compiles_and_imports_exist(path):
    for i, (src, _) in enumerate(code_cells(path)):
        tree = compile(as_python(src), f"{path.name}[cell {i}]", "exec", ast.PyCF_ONLY_AST)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("cosmicweb"):
                pytest.importorskip("torch")
                mod = importlib.import_module(node.module)
                missing = [a.name for a in node.names if not hasattr(mod, a.name)]
                assert not missing, f"{path.name} cell {i}: {node.module} has no {missing}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_outputs_and_no_data_links(path):
    text = path.read_text(encoding="utf-8")
    assert "drive.google.com" not in text, "never put Drive links in the public repository"
    assert not re.search(r"hf_[A-Za-z0-9]{30,}", text), "looks like a Hugging Face token"
    for src, cell in code_cells(path):
        assert not cell.get("outputs"), f"{path.name}: clear the outputs before committing"
        if "BRANCH =" in src:
            assert 'BRANCH = "main"' in src, f"{path.name}: the setup cell must use the main branch"
