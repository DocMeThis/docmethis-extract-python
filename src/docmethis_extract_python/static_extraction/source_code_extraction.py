# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"Extract source text for FunctionRecord, ClassRecord, and ModuleRecord.\n\nThree pure functions receive an AST node and the file's source lines, then return\na string ready for storage.\n\nArchitectural decisions:\n- DEC-017: replace the complete method body with ``...`` (including the docstring)\n- DEC-018: include closures as-is in FunctionRecord.source_code\n- DEC-019: do not dedent; preserve source indentation exactly\n- DEC-020: preserve multi-line signatures; handle one-line cases separately"

from __future__ import annotations

import ast

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def extract_source_function(
    node: _FunctionNode,
    lines: list[str],
) -> str:
    'Extract raw function source (lines line_start through line_end inclusive).\n\nReturn the lines joined by newline without transformation or dedenting.\n\nParameters\n----------\n\nnode : _FunctionNode\n    AST node representing the function to extract, providing 1-based lineno and end_lineno attributes that delimit the source\n    lines.\n\nReturns\n-------\nstr\n    A string containing the raw source code of the function, formed by joining the selected lines with newline characters; the\n    lines are returned unchanged, without transformation or dedenting.'
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


def build_class_skeleton(
    node: ast.ClassDef,
    lines: list[str],
) -> str:
    "Return a class skeleton: declaration, attributes, and method stubs.\n\nDirect method bodies (``FunctionDef`` / ``AsyncFunctionDef``) are replaced by ``...``. Non-function nodes (attributes,\nannotations, ``__slots__``) are kept line by line.\n\nParameters\n----------\n\nnode : ast.ClassDef\n    The abstract syntax tree node of type ast.ClassDef representing the class from which the skeleton is built.\n\nlines : list[str]\n    Source code lines of the file being analyzed, used to extract the original text for the class skeleton.\n\nReturns\n-------\nstr\n    A string containing the class skeleton, including the class declaration, attributes, and method stubs, with direct method\n    bodies replaced by '...' and non-function nodes preserved line by line."
    return "\n".join(_build_body_skeleton(node.body, lines, _effective_start(node), node.end_lineno))


def build_module_skeleton(
    function_records: list[_FunctionNode],
    classes: list[ast.ClassDef],
    lines: list[str],
) -> str:
    'Return a module skeleton: imports, constants, and function/class stubs.\n\nTop-level function bodies are replaced by ``...``. Classes are reduced to their skeleton through ``build_class_skeleton``.\nImports, constants, and other lines are kept intact.\n\nParameters\n----------\n\nclasses : list[ast.ClassDef]\n    A list of AST ClassDef nodes representing the top-level classes to include in the module skeleton.\n\nlines : list[str]\n    The source lines of the module, used to copy imports, constants, and other intact content while building the module\n    skeleton.\n\nReturns\n-------\nstr\n    A string containing the generated module skeleton, with imports, constants, and function/class stubs preserved, top-level\n    function bodies replaced by ellipses, and classes reduced to their skeletons.'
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
    "Return the node's first line, including decorators (1-indexed).\n\nParameters\n----------"
    if node.decorator_list:
        return node.decorator_list[0].lineno
    return node.lineno


def _strip_function_body(
    node: _FunctionNode,
    lines: list[str],
    i: int,
    output: list[str],
) -> int:
    'Add stripped function lines to ``output``.\n\nKeep decorators and the signature, replacing the body with ``...``. Return the next line index to process (1-indexed).\n\nParameters\n----------\n\nlines : list[str]\n    The source code lines of the file being processed, used to extract and copy the decorator and signature lines.\n\ni : int\n    The current line index (1-indexed) into lines from which to start processing.\n\nReturns\n-------\nint\n    The next line index to process (1-indexed).'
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
    'Return class-body lines with method bodies stripped.\n\nNon-function nodes are copied line by line.\n\nParameters\n----------\n\nbody : list[ast.stmt]\n    Body of the class as a list of AST statement nodes; used to identify method definitions and to determine which lines to\n    copy or strip.\n\nstart : int\n    The 1-indexed line number in the source lines where the class body begins; processing of body lines starts from this\n    position.\n\nend : int\n    The 1-indexed end line of the class body (inclusive).'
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
