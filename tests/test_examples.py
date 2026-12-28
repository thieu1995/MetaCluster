"""Execute all examples with outputs confined to temporary folders."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").rglob("exam_*.py"))


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda path: path.stem)
def test_example(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script), run_name="__main__")


def _readme_examples():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("### New in 1.4.0", 1)[1].split("### Examples", 1)[0]
    return [block.split("```", 1)[0] for block in section.split("```python\n")[1:]]


@pytest.mark.parametrize(
    "snippet", _readme_examples(), ids=["mixture", "comparison", "cv", "structure", "dbscan"]
)
def test_readme_example(snippet, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "readme_example.py"
    script.write_text(snippet, encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
