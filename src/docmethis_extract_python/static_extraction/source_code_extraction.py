# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def extract_source_function(
    node: _FunctionNode,
    lines: list[str],
) -> str:
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


def build_class_skeleton(
    node: ast.ClassDef,
    lines: list[str],
) -> str:
    return "\n".join(_build_body_skeleton(node.body, lines, _effective_start(node), node.end_lineno))


def build_module_skeleton(
    function_records: list[_FunctionNode],
    classes: list[ast.ClassDef],
    lines: list[str],
) -> str:
    # Sort top-level nodes by appearance, including decorators.
    all_nodes: list[_FunctionNode | ast.ClassDef] = [*function_records, *classes]
    all_nodes.sort(key=_effective_start)

    output: list[str] = []
    i = 1  # 1-indexed, next line to process

    for node in all_nodes:
        node_start = _effective_start(node)

        # Copy lines preceding this node (imports, constants, etc.).
        output.extend(lines[i - 1 : node_start - 1])
        i = node_start

        if isinstance(node, ast.ClassDef):
            squelette = build_class_skeleton(node, lines)
            output.extend(squelette.split("\n"))
            i = node.end_lineno + 1
        else:
            i = _strip_function_body(node, lines, i, output)

    # Copy lines remaining after the last node.
    output.extend(lines[i - 1 :])

    return "\n".join(output)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _effective_start(node: _FunctionNode | ast.ClassDef) -> int:
    if node.decorator_list:
        return node.decorator_list[0].lineno
    return node.lineno


def _strip_function_body(
    node: _FunctionNode,
    lines: list[str],
    i: int,
    output: list[str],
) -> int:
    if node.lineno == node.body[0].lineno:
        # One-line case (for example, ``def f(x): return x``): copy any
        # decorators and replace the def+body line.
        output.extend(lines[i - 1 : node.lineno - 1])
        indent = " " * node.col_offset
        kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        output.append(f"{indent}{kw} {node.name}(...): ...")
        i = node.end_lineno + 1
    else:
        # Multi-line case: copy decorators and signature, then replace the body.
        output.extend(lines[i - 1 : node.body[0].lineno - 1])
        indent = " " * node.body[0].col_offset
        output.append(f"{indent}...")
        i = node.end_lineno + 1
    return i


def _build_body_skeleton(
    body: list[ast.stmt],
    lines: list[str],
    start: int,
    end: int,
) -> list[str]:
    output: list[str] = []
    i = start  # 1-indexed

    methods = [n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for child in methods:
        fn_start = _effective_start(child)

        # Copy lines up to this method (class attributes, etc.).
        output.extend(lines[i - 1 : fn_start - 1])
        i = fn_start

        i = _strip_function_body(child, lines, i, output)

    # Copy remaining body lines (attributes after the last method, etc.).
    output.extend(lines[i - 1 : end])

    return output
