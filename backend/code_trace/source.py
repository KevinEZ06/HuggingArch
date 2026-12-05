"""Source identity: what counts as a semantic edit of Python source.

`normalized_py_source` is the one definition of it. The global engine hash
(`backend.fingerprint.engine_code_version`) hashes whole files through it, so
a comment, docstring or formatting edit moves neither.
Stdlib only: this sits below every package it describes.
"""
from __future__ import annotations

from typing import Any, Dict


def _docstring_spans(tree: Any, lines: list) -> list:
    """(start, end) (lineno, CHAR col) spans of every module/class/function
    docstring. Docstrings are documentation, not semantics — a doc typo fix
    must not invalidate every cached result. (One engine file reads
    ``__doc__`` for a CLI help string — no cached *result* depends on it.)

    ast col offsets are UTF-8 BYTE offsets while tokenize / str indexing are
    char-based — without the conversion, a non-ASCII docstring over-blanks
    and erases the semantic code beside it from the hash."""
    import ast

    def _char_col(lineno: int, byte_col: int) -> int:
        return len(lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8"))

    spans = []
    # Only a Module / ClassDef / FunctionDef holds a docstring, and Python's
    # grammar puts no statement inside an expression — so no def or class is
    # reachable through an `ast.expr`, and an expression subtree cannot hold
    # a docstring. Descending into one only costs: `ast.walk` visited all
    # 523k AST nodes of the engine trees to find 3,028 docstrings, where the
    # statements alone are 58k. Order is not part of the answer —
    # `normalized_py_source` only ever blanks these spans, and blanking is
    # order-independent.
    pending = [tree]
    while pending:
        node = pending.pop()
        pending.extend(child for child in ast.iter_child_nodes(node)
                       if not isinstance(child, ast.expr))
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            e = body[0].value
            spans.append((
                (e.lineno, _char_col(e.lineno, e.col_offset)),
                (e.end_lineno, _char_col(e.end_lineno, e.end_col_offset)),
            ))
    return spans


def normalized_py_source(src: str) -> str:
    """Semantic form of a Python source file: comments, docstrings, trailing
    whitespace and blank lines removed. Two files that differ only in those
    normalize identical — so a comment typo fix or a reformat no longer
    invalidates every cached engine result, while any change to names,
    literals, or structure still does. Lines that are (partly) inside a
    multi-line STRING LITERAL are content, not formatting: their text is
    kept byte-exact (a blank line inside ``X = \"\"\"a\\n\\nb\"\"\"`` is a
    different value than without it).

    Version-stable by construction: positions come from ``ast.parse`` +
    ``tokenize`` of the same source on the one supported interpreter
    (``requires-python``), and both agree on docstring spans and COMMENT
    tokens — a hard requirement now that cache keys are shared across
    machines over the Supabase tier. Unparseable source falls back to the raw bytes (a
    broken file still hashes distinctly)."""
    lines = semantic_lines(src)
    if lines is None:
        return "\x00raw\x00" + src
    return "\n".join(text for text in lines if text is not None)


def semantic_lines(src: str, tree: Any = None) -> "list | None":
    """`normalized_py_source`, line for line: each source line's semantic
    text, or None where the line normalizes away. None for source that does
    not parse."""
    import ast
    import io
    import tokenize

    try:
        if tree is None:
            tree = ast.parse(src)
        raw_lines = src.splitlines()
        spans = _docstring_spans(tree, raw_lines)
        doc_spans = set(spans)
        # Interior of a multi-line string literal: those lines' whitespace IS
        # the value. Covers plain strings and f-strings (which lex as
        # FSTRING_START…FSTRING_END).
        protected: set = set()
        fstring_start = None
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                spans.append((tok.start, tok.end))
            elif tok.type == tokenize.STRING:
                if (tok.start, tok.end) not in doc_spans and tok.start[0] < tok.end[0]:
                    # From the opening line (its tail is literal content) to
                    # the line before the closing quotes.
                    protected.update(range(tok.start[0], tok.end[0]))
            elif tok.type == tokenize.FSTRING_START:
                fstring_start = tok.start[0]
            elif tok.type == tokenize.FSTRING_END and fstring_start is not None:
                if fstring_start < tok.end[0]:
                    protected.update(range(fstring_start, tok.end[0]))
                fstring_start = None
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError):
        return None

    # Spanned text becomes spaces (so a docstring or comment contributes
    # nothing but the layout around it). Only the lines a span touches are
    # rewritten: of the engine's 105k lines, 21k are docstring and the rest
    # are returned as read, so splitting every line into a list of single
    # characters to blank those did the work of 4.9 MB to edit 0.8 MB.
    blanked: Dict[int, str] = {}
    for (l1, c1), (l2, c2) in spans:
        for ln in range(l1, l2 + 1):
            text = blanked.get(ln)
            if text is None:
                text = blanked[ln] = raw_lines[ln - 1]
            lo = c1 if ln == l1 else 0
            # Blanking never changes a line's length, so `len(text)` is the
            # raw line's length however many spans already landed on it.
            hi = min(c2 if ln == l2 else len(text), len(text))
            if hi > lo:
                blanked[ln] = text[:lo] + " " * (hi - lo) + text[hi:]
    out: list = []
    for i, raw in enumerate(raw_lines):
        text = blanked.get(i + 1, raw)
        if (i + 1) in protected:
            out.append(text)  # literal content — byte-exact, even blank
            continue
        stripped = text.rstrip()
        out.append(stripped or None)
    return out


def digest(text: str) -> str:
    """The short content hash a trace id is written in."""
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:16]
