# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast

from docmethis_extract_python.static_extraction.models import Confidence, ObservableProperty

__all__ = ["extract_observable_properties"]

# Number of fallback statements for guards outside the strict preamble.
_FALLBACK_GUARD_COUNT = 10
# Number of final statements inspected for postconditions.
_N_POSTCONDITIONS = 5


# ---------------------------------------------------------------------------
# Helpers - statement classification
# ---------------------------------------------------------------------------


def _raise_in_if(if_node: ast.If) -> str | None:
    useful_body = [statement for statement in if_node.body if not isinstance(statement, ast.Pass)]
    if len(useful_body) == 1 and isinstance(useful_body[0], ast.Raise):
        raise_node = useful_body[0]
        if raise_node.exc is not None:
            exc = raise_node.exc
            node_type = exc.func if isinstance(exc, ast.Call) else exc
            if isinstance(node_type, ast.Name):
                return node_type.id
            if isinstance(node_type, ast.Attribute):
                return ast.unparse(node_type)
    return None


def _is_guard(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Assert):
        return True
    if isinstance(statement, ast.If):
        return _raise_in_if(statement) is not None
    return False


def _referenced_names(statement: ast.stmt) -> set[str]:
    if isinstance(statement, ast.Assert):
        return {node.id for node in ast.walk(statement.test) if isinstance(node, ast.Name)}
    if isinstance(statement, ast.If):
        return {node.id for node in ast.walk(statement.test) if isinstance(node, ast.Name)}
    return set()


def _is_pure_assignment(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)


def _is_preamble_statement(statement: ast.stmt) -> bool:
    return _is_guard(statement) or _is_pure_assignment(statement)


def _body_without_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return list(body)


# ---------------------------------------------------------------------------
# Traversal - one walker, excluding nested functions/classes
# ---------------------------------------------------------------------------


def _walk_without_nested_scopes(statements: list[ast.stmt]) -> list[ast.stmt]:
    result: list[ast.stmt] = []
    stack: list[ast.stmt] = list(statements)
    while stack:
        statement = stack.pop()
        result.append(statement)
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        stack.extend(child for child in ast.iter_child_nodes(statement) if isinstance(child, ast.stmt))
    return result


# ---------------------------------------------------------------------------
# Accumulator - centralized ObservableProperty construction
# ---------------------------------------------------------------------------


class _Accumulator:

    def __init__(self) -> None:
        self._properties: list[ObservableProperty] = []
        self._seen_lines: set[int] = set()  # invariant deduplication only
        self._precondition_lines: set[int] = set()  # exclude pre/post duplicates

    def add_guard(self, category: str, statement: ast.stmt, confidence: Confidence) -> None:
        if isinstance(statement, ast.Assert):
            self._properties.append(
                ObservableProperty(
                    category=category,
                    raw_expression=ast.unparse(statement.test),
                    line=statement.lineno,
                    confidence=confidence,
                )
            )
            if category == "precondition":
                self._precondition_lines.add(statement.lineno)
        elif isinstance(statement, ast.If):
            exc_type = _raise_in_if(statement)
            if exc_type is not None:
                self._properties.append(
                    ObservableProperty(
                        category=category,
                        raw_expression=ast.unparse(statement.test),
                        line=statement.lineno,
                        confidence=confidence,
                        related_exception=exc_type,
                    )
                )
                if category == "precondition":
                    self._precondition_lines.add(statement.lineno)

    def add_postcondition(self, statement: ast.stmt) -> None:
        if statement.lineno in self._precondition_lines:
            return
        if isinstance(statement, ast.Assert):
            self.add_guard("postcondition", statement, Confidence.EXPLICIT)
        elif isinstance(statement, ast.If):
            self.add_guard("postcondition", statement, Confidence.INFERRED_LOW)

    def add_invariant(self, statement: ast.Assert) -> None:
        if statement.lineno not in self._seen_lines:
            self._seen_lines.add(statement.lineno)
            self.add_guard("invariant", statement, Confidence.EXPLICIT)

    def build(self) -> list[ObservableProperty]:
        return list(self._properties)


# ---------------------------------------------------------------------------
# Analysis phases
# ---------------------------------------------------------------------------


def _analyze_preconditions(body: list[ast.stmt], acc: _Accumulator, param_names: frozenset[str]) -> int:
    preamble_end = 0
    for stmt in body:
        if _is_preamble_statement(stmt):
            preamble_end += 1
        else:
            break

    for stmt in body[:preamble_end]:
        acc.add_guard("precondition", stmt, Confidence.EXPLICIT)

    end_fallback = min(preamble_end + _FALLBACK_GUARD_COUNT, len(body))
    for stmt in body[preamble_end:end_fallback]:
        if _is_guard(stmt) and _referenced_names(stmt) & param_names:
            acc.add_guard("precondition", stmt, Confidence.INFERRED_LOW)

    return preamble_end


def _get_start_pc(preamble_end: int, body: list[ast.stmt]) -> int:
    return max(preamble_end, len(body) - _N_POSTCONDITIONS)


def _analyze_postconditions(body: list[ast.stmt], preamble_end: int, acc: _Accumulator) -> None:
    start_pc = _get_start_pc(preamble_end, body)
    for stmt in body[start_pc:]:
        acc.add_postcondition(stmt)


def _analyze_invariants(body: list[ast.stmt], preamble_end: int, acc: _Accumulator) -> None:
    start_pc = _get_start_pc(preamble_end, body)

    # Direct section between the preamble and postconditions.
    for statement in _walk_without_nested_scopes(body[preamble_end:start_pc]):
        if isinstance(statement, ast.Assert):
            acc.add_invariant(statement)

    # for/while bodies in body[preamble_end:] (including postconditions).
    for statement in body[preamble_end:]:
        if isinstance(statement, ast.For | ast.AsyncFor | ast.While):
            for loop_statement in _walk_without_nested_scopes(list(statement.body)):
                if isinstance(loop_statement, ast.Assert):
                    acc.add_invariant(loop_statement)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_observable_properties(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ObservableProperty]:
    body = _body_without_docstring(node)
    if not body:
        return []

    args = node.args
    param_names = frozenset(
        arg.arg
        for arg in args.posonlyargs
        + args.args
        + args.kwonlyargs
        + ([args.vararg] if args.vararg else [])
        + ([args.kwarg] if args.kwarg else [])
    )

    acc = _Accumulator()
    preamble_end = _analyze_preconditions(body, acc, param_names)
    _analyze_postconditions(body, preamble_end, acc)
    _analyze_invariants(body, preamble_end, acc)
    return acc.build()
