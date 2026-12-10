# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Statically extract raised exceptions and except blocks (iteration 7, Module 1).\n\nWalk a function body to extract:\n- explicit ``raise`` statements (type, message, reraise, chained, raised condition)\n- ``except`` blocks (caught types, reraised, swallowed)\n\nFundamental rule (DEC-007): emit only explicit ``raise`` statements.\nDo not speculate about possible exceptions.'

from __future__ import annotations

import ast
import builtins
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

from docmethis_extract_python.static_extraction.models import ExceptBlock, ExceptionRecord, RaisedCondition
from docmethis_extract_python.static_extraction.scopes import scope_bindings, walk_scope

__all__ = ["exception_type_bindings", "extract_exceptions"]

_BUILTIN_EXCEPTION_TYPES = {
    name: name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException) and value.__name__ == name
}


def _builtin_exception_aliases(node: ast.AST) -> dict[str, str]:
    "Resolve explicit imports from the interpreter's builtin namespace only.\n\nParameters\n----------"
    if isinstance(node, ast.ImportFrom) and node.module == "builtins" and not node.level:
        return {
            alias.asname or alias.name: _BUILTIN_EXCEPTION_TYPES[alias.name]
            for alias in node.names
            if alias.name in _BUILTIN_EXCEPTION_TYPES and (alias.asname is None or alias.asname == alias.name)
        }
    if isinstance(node, ast.Import):
        return {
            f"{alias.asname or alias.name}.{name}": canonical
            for alias in node.names
            if alias.name == "builtins"
            for name, canonical in _BUILTIN_EXCEPTION_TYPES.items()
        }
    return {}


def exception_type_bindings(node: ast.Module) -> dict[str, str]:
    'Identify unshadowed builtins and simple local exception classes without executing project code.\n\nParameters\n----------\n\nnode : ast.Module\n    Module tree supplying namespace writes, imports and local exception classes.'
    bindings = scope_bindings(node.body)
    if "*" in bindings:
        return {}
    known = {name: canonical for name, canonical in _BUILTIN_EXCEPTION_TYPES.items() if name not in bindings}
    for name, definitions in bindings.items():
        if len(definitions) != 1:
            continue
        known.update(
            {
                alias: canonical
                for alias, canonical in _builtin_exception_aliases(definitions[0]).items()
                if alias.split(".")[0] == name
            }
        )
    candidates = [
        definition
        for definition in node.body
        if isinstance(definition, ast.ClassDef)
        and len(bindings[definition.name]) == 1
        and not definition.decorator_list
        and not definition.keywords
        and "__new__" not in scope_bindings(definition.body)
    ]
    # ponytail: closed local/canonical builtin types only; resolve renamed aliases and factory returns when needed.
    while candidates:
        resolved = [
            definition
            for definition in candidates
            if definition.bases and all(ast.unparse(base) in known for base in definition.bases)
        ]
        if not resolved:
            break
        for definition in resolved:
            known[definition.name] = definition.name
            candidates.remove(definition)
    return known


# ---------------------------------------------------------------------------
# Helpers - extract an exception's type and message
# ---------------------------------------------------------------------------


def _exception_type(exc: ast.expr | None) -> str:
    "Return the textual name of a raised exception, or '<unknown>' when unknown.\n\nParameters\n----------\n\nReturns\n-------\nstr\n    The textual name of the raised exception, or '<unknown>' when the exception expression is None or cannot be determined."
    if exc is None:
        return "<unknown>"
    if isinstance(exc, ast.Name):
        return exc.id
    if isinstance(exc, ast.Attribute):
        return ast.unparse(exc)
    if isinstance(exc, ast.Call):
        return _exception_type(exc.func)
    return ast.unparse(exc)


def _exception_message(exc: ast.expr | None) -> str | None:
    'Return a complete literal exception message, otherwise None.\n\nParameters\n----------\n\nexc : ast.expr | None\n    The AST expression node representing the exception call to inspect; may be None.'
    if not isinstance(exc, ast.Call) or len(exc.args) != 1 or exc.keywords:
        return None
    first_arg = exc.args[0]
    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
        return first_arg.value
    return None


# ---------------------------------------------------------------------------
# Traversal context for resolving a reraise type
# ---------------------------------------------------------------------------


def _enclosing_handler_types(handler: ast.ExceptHandler) -> list[str]:
    'Return the types caught by an except handler.\n\nParameters\n----------\n\nhandler : ast.ExceptHandler\n    The ast.ExceptHandler node from which to extract the caught exception types.'
    if handler.type is None:
        return []
    if isinstance(handler.type, ast.Tuple):
        return [_exception_type(elt) for elt in handler.type.elts]
    return [_exception_type(handler.type)]


_CONDITION_BARRIER_TYPES: tuple[type[ast.AST], ...] = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


def _contains_unambiguous_raise(statements: list[ast.stmt]) -> bool:
    'Return whether statements contain a direct raise or a nested if-raise.\n\nParameters\n----------\n\nstatements : list[ast.stmt]\n    Statements in one branch of an ``if``.'
    for statement in statements:
        if isinstance(statement, ast.Raise):
            return True
        if isinstance(statement, ast.If) and (
            _contains_unambiguous_raise(statement.body) or _contains_unambiguous_raise(statement.orelse)
        ):
            return True
    return False


def _combine_condition(
    parent: RaisedCondition | None,
    expression: str,
    line: int,
) -> RaisedCondition:
    'Build a condition for one deterministic branch, preserving its parent guard.'
    if parent is None:
        return RaisedCondition(expression=expression, line=line)
    return RaisedCondition(expression=f"({parent.expression}) and ({expression})", line=line)


def _branch_condition(
    parent: RaisedCondition | None,
    statements: list[ast.stmt],
    expression: str,
    line: int,
    *,
    conditions_allowed: bool,
) -> RaisedCondition | None:
    'Return a branch condition only when that branch contains an explicit raise path.'
    if not conditions_allowed or not _contains_unambiguous_raise(statements):
        return parent
    return _combine_condition(parent, expression, line)


def _exception_record(
    raise_node: ast.Raise,
    handler: ast.ExceptHandler | None,
    condition: RaisedCondition | None,
    known_types: dict[str, str],
) -> ExceptionRecord:
    'Build one local exception record from a raise statement.\n\nParameters\n----------\n\nraise_node : ast.Raise\n    Explicit raise statement to represent.\n\nhandler : ast.ExceptHandler | None\n    Enclosing handler used to interpret a bare re-raise, when available.\n\ncondition : RaisedCondition | None\n    Supported branch condition attached to this raise.'
    if raise_node.exc is None:
        types = _enclosing_handler_types(handler) if handler is not None else []
        exc_type = types[0] if len(types) == 1 else "<unknown>"
        return ExceptionRecord(
            exception_type=known_types.get(exc_type, exc_type),
            message=None,
            raise_line=raise_node.lineno,
            is_reraise=True,
            chained_from=False,
            condition=condition,
            exception_type_resolved=exc_type in known_types,
        )
    expression = raise_node.exc.func if isinstance(raise_node.exc, ast.Call) else raise_node.exc
    resolved = isinstance(expression, (ast.Name, ast.Attribute)) and ast.unparse(expression) in known_types
    exc_type = _exception_type(raise_node.exc)
    return ExceptionRecord(
        exception_type=known_types[ast.unparse(expression)] if resolved else exc_type,
        message=_exception_message(raise_node.exc),
        raise_line=raise_node.lineno,
        is_reraise=False,
        chained_from=raise_node.cause is not None,
        condition=condition,
        exception_type_resolved=resolved,
    )


# ---------------------------------------------------------------------------
# Main traversal with raised-condition attachment
# ---------------------------------------------------------------------------


def _walk_with_conditions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    known_types: dict[str, str],
) -> Iterator[ExceptionRecord]:
    'Yield ExceptionRecords and attach conditions to deterministic if branches.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing the function or async function definition whose body is traversed to collect exception records\n    and propagate guard conditions.\n\nknown_types : dict[str, str]\n    Exception classes proven in this lexical scope, mapped to canonical names.'
    stack: list[tuple[ast.AST, ast.ExceptHandler | None, RaisedCondition | None, bool]] = [
        (statement, None, None, True) for statement in reversed(node.body)
    ]
    while stack:
        current, handler, parent_condition, conditions_allowed = stack.pop()

        if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue

        if isinstance(current, ast.Raise):
            yield _exception_record(current, handler, parent_condition, known_types)
            continue

        if isinstance(current, ast.If):
            body_condition = _branch_condition(
                parent_condition,
                current.body,
                ast.unparse(current.test),
                current.lineno,
                conditions_allowed=conditions_allowed,
            )
            else_condition = _branch_condition(
                parent_condition,
                current.orelse,
                f"not ({ast.unparse(current.test)})",
                current.lineno,
                conditions_allowed=conditions_allowed,
            )
            stack.extend((child, handler, else_condition, conditions_allowed) for child in reversed(current.orelse))
            stack.extend((child, handler, body_condition, conditions_allowed) for child in reversed(current.body))
            continue

        if isinstance(current, _CONDITION_BARRIER_TYPES):
            stack.extend((child, handler, None, False) for child in reversed(list(ast.iter_child_nodes(current))))
            continue

        if isinstance(current, ast.ExceptHandler):
            stack.extend((child, current, None, False) for child in reversed(current.body))
            continue

        stack.extend(
            (child, handler, parent_condition, conditions_allowed) for child in reversed(list(ast.iter_child_nodes(current)))
        )


# ---------------------------------------------------------------------------
# Extract except blocks
# ---------------------------------------------------------------------------


def _is_trivial(statement: ast.stmt) -> bool:
    'Return True when a statement is pass or ... (an effectively empty body).\n\nParameters\n----------\n\nstatement : ast.stmt\n    The AST statement node to check for triviality.\n\nReturns\n-------\nbool\n    True if the statement is a pass statement or an ellipsis expression, indicating an effectively empty body; False\n    otherwise.'
    return isinstance(statement, ast.Pass) or (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and statement.value.value is ...
    )


def _try_body_range(try_node: ast.Try) -> tuple[int, int]:
    "Return the line range of the enclosing try body (start, end).\n\nParameters\n----------\n\ntry_node : ast.Try\n    The AST node representing the try statement whose body's line range is to be computed."
    end = max((stmt.end_lineno or stmt.lineno for stmt in try_node.body), default=try_node.lineno)
    return try_node.lineno, end


def _build_except_block(handler: ast.ExceptHandler, try_range: tuple[int, int]) -> ExceptBlock:
    'Build an ExceptBlock with the enclosing try range.\n\nParameters\n----------\n\ntry_range : tuple[int, int]\n    The start and end line numbers of the enclosing try statement, used to populate the try_start and try_end fields of the\n    resulting ExceptBlock.\n\nReturns\n-------\nExceptBlock\n    An ExceptBlock containing the caught exception types, whether the handler re-raises or swallows the exception, and the\n    handler line and enclosing try range bounds.'
    caught_types = _enclosing_handler_types(handler)

    # Detect reraise: a bare `raise` in the handler, without entering nested
    # scopes (functions, classes) or nested handlers (except).
    reraise_stack: list[ast.AST] = list(handler.body)
    reraised = False
    while reraise_stack:
        statement = reraise_stack.pop()
        if isinstance(statement, ast.Raise) and statement.exc is None:
            reraised = True
            break
        if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.ExceptHandler):
            reraise_stack.extend(ast.iter_child_nodes(statement))

    # Swallowed: body reduced to pass / ... without a re-raise.
    swallowed = not reraised and all(_is_trivial(statement) for statement in handler.body)

    return ExceptBlock(
        caught_types=caught_types,
        is_reraised=reraised,
        is_swallowed=swallowed,
        line=handler.lineno,
        try_start=try_range[0],
        try_end=try_range[1],
    )


def _extract_except_blocks(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ExceptBlock]:
    'Extract all except blocks from a function body without entering nested scopes.\n\nEach handler is attached to the line range of its enclosing ``try`` body (``try_start``/``try_end``) to correlate raises with\ntheir handlers.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing the function or async function whose body is inspected for except blocks.'
    blocks: list[ExceptBlock] = []
    stack: list[tuple[ast.AST, tuple[int, int] | None]] = [(stmt, None) for stmt in node.body]
    while stack:
        current, _range = stack.pop()

        if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue

        if isinstance(current, ast.Try):
            inner_range = _try_body_range(current)
            blocks.extend(_build_except_block(handler, inner_range) for handler in current.handlers)
            stack.extend((stmt, inner_range) for stmt in current.body)
            for handler in current.handlers:
                stack.extend((stmt, inner_range) for stmt in handler.body)
            stack.extend((stmt, inner_range) for stmt in current.orelse)
            continue

        stack.extend((child, _range) for child in ast.iter_child_nodes(current))
    return blocks


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_exceptions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    known_exception_types: dict[str, str] | None = None,
) -> tuple[list[ExceptionRecord], list[ExceptBlock]]:
    'Extract raised exceptions and except blocks from a function body.\n\nReturn a tuple ``(exceptions, except_blocks)``:\n- ``exceptions``: explicit local raises, including handled raises, with type, message, and condition.\n- ``except_blocks``: handlers with caught types, reraise, and swallow state.\n\nEmit only explicit ``raise`` statements; do not speculate (DEC-007). Raises in nested functions are ignored.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing the function or async function whose body is inspected for raised exceptions and except blocks.\n\nknown_exception_types : dict[str, str] | None = None\n    Proven exception-class bindings in the enclosing module; omitted context recognizes unshadowed builtins only.'
    arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    arguments.extend(argument for argument in (node.args.vararg, node.args.kwarg) if argument is not None)
    bindings = scope_bindings([*node.body, *arguments, *node.type_params])
    known = _BUILTIN_EXCEPTION_TYPES if known_exception_types is None else known_exception_types
    known = {name: canonical for name, canonical in known.items() if name.split(".")[0] not in bindings}
    if "*" in bindings or any(
        isinstance(child, ast.Name) and child.id in {"exec", "eval", "locals", "globals", "vars"}
        for child in walk_scope(node.body)
    ):
        known = {}
    exceptions = list(_walk_with_conditions(node, known))
    blocks = _extract_except_blocks(node)
    for block in blocks:
        block.caught_types = [known.get(name, name) for name in block.caught_types]
    return exceptions, blocks
