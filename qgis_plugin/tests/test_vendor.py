"""The plugin copies gazet code the models were trained with; these checks fail when a copy drifts from its source.

Run from the repo root: python -m pytest qgis_plugin/tests (no QGIS needed).
"""
import ast
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "qgis_plugin/gazet_qgis/vendor"


def _functions(path):
    tree = ast.parse(path.read_text())
    return {n.name: ast.unparse(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def test_student_and_plan_are_verbatim():
    assert (VENDOR / "student.py").read_text() == (ROOT / "dataset/generative/student.py").read_text()
    assert (VENDOR / "plan.py").read_text() == (ROOT / "src/gazet/plan.py").read_text()


def test_cards_match_harness():
    ours, theirs = _functions(VENDOR / "cards.py"), _functions(ROOT / "dataset/generative/harness.py")
    for name in ("schema_card", "_short", "_projected"):
        assert ours[name] == theirs[name], name


def test_hints_match():
    ours, theirs = _functions(VENDOR / "hints.py"), _functions(ROOT / "dataset/generative/hints.py")
    for name in ("norm", "TableIndex", "_grams", "value_hints"):
        assert ours[name] == theirs[name], name


def test_prompts_match_web_and_lm():
    spec = importlib.util.spec_from_file_location("prompts", VENDOR / "prompts.py")
    prompts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts)
    ts = (ROOT / "web/src/prompts.ts").read_text()
    for name in ("PLACES_SYSTEM_PROMPT", "PLAN_SYSTEM_PROMPT", "USER_PROMPT_TEMPLATE"):
        lit = re.search(rf"export const {name} = (\".*?\");\n", ts, re.S).group(1)
        assert getattr(prompts, name) == json.loads(lit), name
