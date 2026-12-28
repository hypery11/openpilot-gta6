"""The bridge class is spread over several files, so a mistyped `self.name` only shows while driving (2026-12-28: a record field
used `self.out_v`, which does not exist; every test passed and the bridge stopped on its first picture)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "opbridge/run.py", *sorted((ROOT / "opbridge/loop").glob("*.py"))]


def test_every_attribute_the_bridge_uses_is_set_somewhere():
    used, known = {}, set(dir(object()))
    known.add("__dict__")
    for f in FILES:
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                if isinstance(n.ctx, ast.Load):
                    used.setdefault(n.attr, f"{f.name}:{n.lineno}")
                else:
                    known.add(n.attr)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                known.add(n.name)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                known.add(n.target.id)
            elif isinstance(n, ast.ClassDef):
                known.update(t.id for b in n.body if isinstance(b, ast.Assign) for t in b.targets if isinstance(t, ast.Name))
    assert not {k: v for k, v in used.items() if k not in known}
