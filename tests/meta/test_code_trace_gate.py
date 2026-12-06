"""The layering a cached value's code half rests on, held by AST.

A cached value names the code that computed it: the engine's one hash
(`backend.code_trace.provider`, `engine_hash`). The module that answers it
must sit BELOW what it names — `code_trace` imports nothing else from
`backend`, and `arch/eval` imports only its memos — or the answer would
depend on the trees it is about. It does name the engine trees by path and
read their source, which is how `GlobalHash` can answer the hash itself:
reading a file is not importing it, and the trees are declared once, there.

The rules that kept a per-function verifying trace sound (every memo
through `code_trace.memo`, no signature reads) went with that provider on
2026-12-06; under one hash a memo hit names the same item as its miss.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterator, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

BACKEND = PROJECT_ROOT / "backend"


def _where(path: Path, node: ast.AST) -> str:
    return f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}"


def _imports(path: Path) -> Iterator[Tuple[ast.AST, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node, node.module


def test_code_trace_imports_nothing_else_from_backend():
    found = [f"{_where(path, node)} ({name})"
             for path in sorted((BACKEND / "code_trace").rglob("*.py"))
             for node, name in _imports(path)
             if name.startswith("backend") and not name.startswith("backend.code_trace")]
    assert found == []


def test_eval_imports_only_the_memos_of_code_trace():
    found = [f"{_where(path, node)} ({name})"
             for path in sorted((BACKEND / "arch" / "eval").rglob("*.py"))
             for node, name in _imports(path)
             if name.startswith("backend.code_trace")
             and name != "backend.code_trace.memo"]
    assert found == []
