# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"""Statically extract raised exceptions and except blocks (iteration 7, Module 1).

Walk a function body to extract:
- explicit ``raise`` statements (type, message, reraise, chained, raised condition)
- ``except`` blocks (caught types, reraised, swallowed)

Fundamental rule (DEC-007): emit only explicit ``raise`` statements.
Do not speculate about possible exceptions.
"""

from __future__ import annotations

import ast
import builtins
from importlib.util import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from docmethis_extract_python.static_extraction.models import ModuleRecord

from docmethis_extract_python.static_extraction.attribute_inventory import _DYNAMIC_NAMESPACES
from docmethis_extract_python.static_extraction.models import ExceptBlock, ExceptionRecord, RaisedCondition
from docmethis_extract_python.static_extraction.scopes import scope_bindings, walk_scope

__all__ = ["exception_type_bindings", "extract_exceptions"]

_BUILTIN_EXCEPTION_TYPES = {
    name: name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException) and value.__name__ == name
}


def _builtin_exception_aliases(node: ast.AST) -> dict[str, str]:
    """Resolve explicit imports from the interpreter's builtin namespace only.

    Parameters
    ----------
    node : ast.AST
        Import statement to inspect for supported builtin exception bindings.

    Returns
    -------
    dict[str, str]
        Supported imported names mapped to canonical exception names, or an empty mapping.

    """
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


def exception_type_bindings(  # noqa: C901 - conservative class and import binding proofs.
    node: ast.Module, *, imported_types: dict[str, str] | None = None
) -> dict[str, str]:
    """Identify unshadowed builtins, proven imports and simple local exception classes without executing project code.

    Parameters
    ----------
    node : ast.Module
        Module tree supplying namespace writes, imports and local exception classes.
    imported_types : dict[str, str] | None
        Proven project types available through explicit, unrenamed module-level imports.

    Returns
    -------
    dict[str, str]
        Established exception-class bindings mapped to their canonical names.

    """
    bindings = scope_bindings(node.body)
    imported_types = imported_types or {}
    if "*" in bindings:
        return {}
    known = {name: canonical for name, canonical in _BUILTIN_EXCEPTION_TYPES.items() if name not in bindings}
    for statement in node.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if (
                    alias.asname in (None, alias.name)
                    and bindings.get(alias.name) == [statement]
                    and alias.name in imported_types
                ):
                    known[alias.name] = imported_types[alias.name]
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
        and not {parameter.name for parameter in definition.type_params}.intersection(
            ast.unparse(base).split(".")[0] for base in definition.bases
        )
    ]
    # ponytail: closed class bindings only; renamed aliases and factory returns remain unknown.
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


def _closed_exception_namespace(tree: ast.Module) -> bool:
    """Respect the extraction visitor's namespace barriers without entering deferred bodies.

    Parameters
    ----------
    tree : ast.Module
        Parsed module whose namespace writes are checked.

    Returns
    -------
    bool
        Whether the module and its class scopes avoid namespace operations that make binding proofs unsafe.

    """
    future_annotations = any(
        isinstance(statement, ast.ImportFrom)
        and statement.module == "__future__"
        and any(alias.name == "annotations" for alias in statement.names)
        for statement in tree.body
    )
    pending: list[ast.Module | ast.ClassDef] = [tree]
    while pending:
        scope = pending.pop()
        dynamic = _DYNAMIC_NAMESPACES if scope is tree else {"globals", "exec", "eval"}
        for child in walk_scope(scope.body, include_annotations=not future_annotations):
            if isinstance(child, ast.Name) and child.id in dynamic:
                return False
            if isinstance(child, ast.ClassDef):
                pending.append(child)
    return True


def _project_exception_bindings(  # noqa: C901 - fixed-point import proof resolution.
    modules: list[ModuleRecord], trees: dict[Path, ast.Module]
) -> dict[str, dict[str, str]]:
    """Prove explicit project imports and local subclasses to a fixed point using the callgraph's existing ASTs.

    Parameters
    ----------
    modules : list[ModuleRecord]
        Project modules whose exception bindings are resolved.
    trees : dict[Path, ast.Module]
        Parsed source trees indexed by their physical path.

    Returns
    -------
    dict[str, dict[str, str]]
        Module names mapped to their proven exception names and canonical types.

    """
    sources = {
        module.module_name: (module, trees[module.file_path])
        for module in modules
        if not module.is_stub and module.file_path in trees and _closed_exception_namespace(trees[module.file_path])
    }
    declared = {name: set(scope_bindings(tree.body)) for name, (_, tree) in sources.items()}
    known: dict[str, dict[str, str]] = {}
    # ponytail: scan imports to a fixed point; queue dependents if large import graphs dominate.
    while True:
        updated = {}
        for name, (module, tree) in sources.items():
            imported = {}
            for statement in tree.body:
                if not isinstance(statement, ast.ImportFrom):
                    continue
                target = statement.module or ""
                if statement.level:
                    package = name if module.file_path.stem == "__init__" else name.rpartition(".")[0]
                    try:
                        target = resolve_name("." * statement.level + target, package)
                    except (ImportError, ValueError):
                        continue
                for alias in statement.names:
                    if alias.asname in (None, alias.name) and alias.name in declared.get(target, ()):
                        canonical = known.get(target, {}).get(alias.name)
                        if canonical is not None:
                            imported[alias.name] = canonical
            updated[name] = exception_type_bindings(tree, imported_types=imported)
        if updated == known:
            return updated
        known = updated


# ---------------------------------------------------------------------------
# Helpers - extract an exception's type and message
# ---------------------------------------------------------------------------


def _exception_type(exc: ast.expr | None) -> str:
    """Return the textual name of a raised exception, or '<unknown>' when unknown.

    Parameters
    ----------
    exc : ast.expr | None
        The AST expression node representing the raised exception, or None if the exception type is unknown.

    Returns
    -------
    str
        The textual name of the raised exception, or '<unknown>' when the exception expression is None or cannot be determined.

    """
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
    """Return a complete literal exception message, otherwise None.

    Parameters
    ----------
    exc : ast.expr | None
        The AST expression node representing the exception call to inspect; may be None.

    Returns
    -------
    str | None
        The exception message as a string when the exception expression is a call with exactly one constant string argument and no
        keywords; otherwise, None.

    """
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
    """Return the types caught by an except handler.

    Parameters
    ----------
    handler : ast.ExceptHandler
        The ast.ExceptHandler node from which to extract the caught exception types.

    Returns
    -------
    list[str]
        A list of exception type names caught by the handler.

    """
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
    """Return whether statements contain a direct raise or a nested if-raise.

    Parameters
    ----------
    statements : list[ast.stmt]
        Statements in one branch of an ``if``.

    Returns
    -------
    bool
        True when the branch contains a direct ``raise`` or another ``if``
        whose branch contains one. Loops, exception handlers, and other
        control-flow constructs are deliberately not inspected.

    """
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
    """Build a condition for one deterministic branch, preserving its parent guard."""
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
    """Return a branch condition only when that branch contains an explicit raise path."""
    if not conditions_allowed or not _contains_unambiguous_raise(statements):
        return parent
    return _combine_condition(parent, expression, line)


def _exception_record(
    raise_node: ast.Raise,
    handler: ast.ExceptHandler | None,
    condition: RaisedCondition | None,
    known_types: dict[str, str],
) -> ExceptionRecord:
    """Build one local exception record from a raise statement.

    Parameters
    ----------
    raise_node : ast.Raise
        Explicit raise statement to represent.
    handler : ast.ExceptHandler | None
        Enclosing handler used to interpret a bare re-raise, when available.
    condition : RaisedCondition | None
        Supported branch condition attached to this raise.
    known_types : dict[str, str]
        Proven exception-class bindings in the function's lexical scope.

    Returns
    -------
    ExceptionRecord
        Local raise fact retaining its source line, condition and type-resolution status.

    """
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
    """Yield ExceptionRecords and attach conditions to deterministic if branches.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        The AST node representing the function or async function definition whose body is traversed to collect exception records
        and propagate guard conditions.
    known_types : dict[str, str]
        Exception classes proven in this lexical scope, mapped to canonical names.

    Returns
    -------
    Iterator[ExceptionRecord]
        Returns an iterator of ExceptionRecord objects for raise statements encountered while walking the function's AST, with
        condition information attached only to raises on deterministic ``if`` paths.

    """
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
    """Return True when a statement is pass or ... (an effectively empty body).

    Parameters
    ----------
    statement : ast.stmt
        The AST statement node to check for triviality.

    Returns
    -------
    bool
        True if the statement is a pass statement or an ellipsis expression, indicating an effectively empty body; False
        otherwise.

    """
    return isinstance(statement, ast.Pass) or (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and statement.value.value is ...
    )


def _try_body_range(try_node: ast.Try) -> tuple[int, int]:
    """Return the line range of the enclosing try body (start, end).

    Parameters
    ----------
    try_node : ast.Try
        The AST node representing the try statement whose body's line range is to be computed.

    Returns
    -------
    tuple[int, int]
        A tuple of two integers containing the start and end line numbers of the enclosing try body.

    """
    end = max((stmt.end_lineno or stmt.lineno for stmt in try_node.body), default=try_node.lineno)
    return try_node.lineno, end


def _build_except_block(handler: ast.ExceptHandler, try_range: tuple[int, int]) -> ExceptBlock:
    """Build an ExceptBlock with the enclosing try range.

    Parameters
    ----------
    handler : ast.ExceptHandler
        The AST node representing the except handler block to be analyzed and converted into an ExceptBlock.
    try_range : tuple[int, int]
        The start and end line numbers of the enclosing try statement, used to populate the try_start and try_end fields of the
        resulting ExceptBlock.

    Returns
    -------
    ExceptBlock
        An ExceptBlock containing the caught exception types, whether the handler re-raises or swallows the exception, and the
        handler line and enclosing try range bounds.

    """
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
    """Extract all except blocks from a function body without entering nested scopes.

    Each handler is attached to the line range of its enclosing ``try`` body (``try_start``/``try_end``) to correlate raises with
    their handlers.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        The AST node representing the function or async function whose body is inspected for except blocks.

    Returns
    -------
    list[ExceptBlock]
        A list of ExceptBlock objects representing the except handlers extracted from the function body, excluding handlers inside
        nested function or class scopes, with each block associated to the line range of its enclosing try body.

    """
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
    """Extract raised exceptions and except blocks from a function body.

    Return a tuple ``(exceptions, except_blocks)``:
    - ``exceptions``: explicit raises with type, optional message, and raised condition.
    - ``except_blocks``: handlers with caught types, reraise, and swallow state.

    Emit only explicit ``raise`` statements; do not speculate (DEC-007). Raises in nested functions are ignored.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        The AST node representing the function or async function whose body is inspected for raised exceptions and except blocks.
    known_exception_types : dict[str, str] | None = None
        Proven exception-class bindings in the enclosing module; omitted context recognizes unshadowed builtins only.

    Returns
    -------
    tuple[list[ExceptionRecord], list[ExceptBlock]]
        A tuple containing two lists: the first holds ExceptionRecord objects for each explicit raise found in the function body,
        and the second holds ExceptBlock objects for each except handler, including reraise and swallow state.

    """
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
