# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Detect observable function properties through AST analysis (iteration 7, Module 1).\n\nDetect three categories (DEC-007):\n- **preconditions**: guards (if...raise) and asserts in the body preamble.\n- **postconditions**: asserts and if...raise in the final five statements.\n- **invariants**: asserts outside the preamble/postconditions (including loops).\n\nFor ``if expr: raise T``, set ``related_exception = "T"``.'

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
    'Return the exception type when an if contains one raise, otherwise None.\n\nParameters\n----------\n\nif_node : ast.If\n    The ast.If node to inspect for a single raise statement.\n\nReturns\n-------\nstr | None\n    The exception type raised in the if block as a string, or None if the block does not contain exactly one raise statement.'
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
    'Return True when a statement is a guard (if...raise or assert).\n\nParameters\n----------\n\nstatement : ast.stmt\n    The AST statement node to inspect for guard behavior.'
    if isinstance(statement, ast.Assert):
        return True
    if isinstance(statement, ast.If):
        return _raise_in_if(statement) is not None
    return False


def _referenced_names(statement: ast.stmt) -> set[str]:
    'Return names referenced in a guard condition.\n\nParameters\n----------\n\nstatement : ast.stmt\n    The AST statement to inspect for names referenced in its guard condition.'
    if isinstance(statement, ast.Assert):
        return {node.id for node in ast.walk(statement.test) if isinstance(node, ast.Name)}
    if isinstance(statement, ast.If):
        return {node.id for node in ast.walk(statement.test) if isinstance(node, ast.Name)}
    return set()


def _is_pure_assignment(statement: ast.stmt) -> bool:
    'Return True when a statement is a simple or annotated assignment.\n\nParameters\n----------\n\nReturns\n-------\nbool\n    True if the given statement is an ast.Assign, ast.AnnAssign, or ast.AugAssign node; False otherwise.'
    return isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)


def _is_preamble_statement(statement: ast.stmt) -> bool:
    'Return True when a statement can be part of the preamble (guard or assignment).\n\nParameters\n----------'
    return _is_guard(statement) or _is_pure_assignment(statement)


def _body_without_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    'Return the function body without its initial docstring.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing the function or async function definition from which to extract the body without the initial\n    docstring.'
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
    'Yield all statements recursively without entering nested definitions.\n\nParameters\n----------\n\nstatements : list[ast.stmt]\n    The initial list of AST statement nodes from which the recursive traversal starts.'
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
    'Collect ObservableProperties from heuristic analysis of a function body.\n\nCentralize ObservableProperty construction and invariant deduplication by line.'

    def __init__(self) -> None:
        'Initialize an accumulator with an empty property list and sets for tracking seen and precondition lines.'
        self._properties: list[ObservableProperty] = []
        self._seen_lines: set[int] = set()  # invariant deduplication only
        self._precondition_lines: set[int] = set()  # exclude pre/post duplicates

    def add_guard(self, category: str, statement: ast.stmt, confidence: Confidence) -> None:
        "Add an assert or if-raise as a property with the given category and confidence.\n\nParameters\n----------\n\ncategory : str\n    The category label to assign to the added property, for example 'precondition'.\n\nstatement : ast.stmt\n    The AST statement node representing the guard to add; expected to be an assert or an if statement whose body raises an\n    exception.\n\nconfidence : Confidence\n    The confidence level associated with the extracted property."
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
        'Add a postcondition: assert -> EXPLICIT, if-raise -> INFERRED_LOW.\n\nParameters\n----------'
        if statement.lineno in self._precondition_lines:
            return
        if isinstance(statement, ast.Assert):
            self.add_guard("postcondition", statement, Confidence.EXPLICIT)
        elif isinstance(statement, ast.If):
            self.add_guard("postcondition", statement, Confidence.INFERRED_LOW)

    def add_invariant(self, statement: ast.Assert) -> None:
        'Add an assert as an invariant when its line has not been recorded.\n\nParameters\n----------\n\nstatement : ast.Assert\n    The AST Assert node representing the assert statement to add as an invariant.'
        if statement.lineno not in self._seen_lines:
            self._seen_lines.add(statement.lineno)
            self.add_guard("invariant", statement, Confidence.EXPLICIT)

    def build(self) -> list[ObservableProperty]:
        'Return accumulated properties.\n\nReturns\n-------\nlist[ObservableProperty]\n    The accumulated properties as a list of ObservableProperty instances.'
        return list(self._properties)


# ---------------------------------------------------------------------------
# Analysis phases
# ---------------------------------------------------------------------------


def _analyze_preconditions(body: list[ast.stmt], acc: _Accumulator, param_names: frozenset[str]) -> int:
    'Analyze the preamble and fallback guards. Return the preamble end.\n\nParameters\n----------\n\nbody : list[ast.stmt]\n    The list of AST statements to analyze for preconditions.\n\nacc : _Accumulator\n    Accumulator to which detected precondition guards are added.'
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
    'Returns the larger of preamble_end and the body length minus the number of postconditions.\n\nParameters\n----------\n\npreamble_end : int\n    Returns the starting program counter after the preamble and body. It computes the maximum of the preamble_end offset and\n    the length of the body minus the number of postconditions.\n\nbody : list[ast.stmt]\n    Returns the starting program counter (PC) as the maximum of the preamble end and the length of the body minus the number\n    of postconditions.'
    return max(preamble_end, len(body) - _N_POSTCONDITIONS)


def _analyze_postconditions(body: list[ast.stmt], preamble_end: int, acc: _Accumulator) -> None:
    'Analyze final statements for postconditions.\n\nParameters\n----------\n\nbody : list[ast.stmt]\n    The list of AST statements comprising the function body from which final statements are extracted as postcondition\n    candidates.\n\npreamble_end : int\n    Integer index indicating the end of the preamble within the body statement list, used to determine the starting point for\n    analyzing postconditions.\n\nacc : _Accumulator\n    An accumulator object that collects and stores postconditions identified from the analyzed statements.'
    start_pc = _get_start_pc(preamble_end, body)
    for stmt in body[start_pc:]:
        acc.add_postcondition(stmt)


def _analyze_invariants(body: list[ast.stmt], preamble_end: int, acc: _Accumulator) -> None:
    'Analyze asserts in the middle section and loop bodies.\n\nParameters\n----------\n\nbody : list[ast.stmt]\n    The list of AST statement nodes that make up the function body to analyze.'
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
    'Extract observable properties from a function through an AST heuristic.\n\nReturn ``ObservableProperty`` entries covering:\n- preconditions (preamble: explicit guards and asserts or N=10 fallback)\n- postconditions (five final direct statements)\n- invariants (asserts in the middle body, including loops)\n\nA function without an assert or raise returns an empty list. Asserts in nested functions are ignored.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    AST node representing the function or async function definition whose observable properties are extracted.'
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
