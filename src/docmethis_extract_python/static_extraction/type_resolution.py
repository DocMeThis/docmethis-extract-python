# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
import logging
import sys
from collections import deque
from pathlib import Path

from docmethis_extract_python.static_extraction.ast_parser import parse_file
from docmethis_extract_python.static_extraction.models import (
    CallgraphEdge,
    Confidence,
    ExceptionRecord,
    FunctionRecord,
    ProjectRecord,
    Provenance,
    ResolvedTypes,
    TypeInfo,
    iter_functions,
)
from docmethis_extract_python.static_extraction.type_normalization import normalize_type

logger = logging.getLogger(__name__)

_IMPLICIT_PARAMETERS: frozenset[str] = frozenset({"self", "cls"})

# Methods exclusive to list / dict for parameter type inference.
_LIST_METHODS: frozenset[str] = frozenset({"append", "extend", "insert", "remove", "sort", "reverse"})
_DICT_METHODS: frozenset[str] = frozenset({"keys", "values", "items", "get", "update", "setdefault", "popitem"})

# isinstance(x, T) attend exactement 2 arguments
_NARGS_ISINSTANCE: int = 2

# Default maximum depth for callgraph exception propagation (DEC-009).
_DEFAULT_MAX_DEPTH: int = 2

# Mapping tables for _type_from_literal.
_NODE_TYPES: dict[type, str] = {ast.List: "list", ast.Dict: "dict", ast.Set: "set", ast.Tuple: "tuple"}
_CONSTANT_TYPES: dict[type, str] = {bool: "bool", int: "int", float: "float", str: "str", type(None): "None"}

# Internal type alias: qualified name -> node list (a list for overloads).
_IndexStub = dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]

# Sentinel: typeshed context not initialized (distinct from None = failure).
_UNINITIALIZED_CONTEXT: object = object()


# ---------------------------------------------------------------------------
# Stub cache - instantiate once per AST visitor
# ---------------------------------------------------------------------------


class CacheStubs:

    def __init__(self) -> None:
        # None = missing or unreadable stub; dict = built index.
        self._local: dict[Path, _IndexStub | None] = {}
        # None = missing module in typeshed or error; dict = built index.
        self._typeshed: dict[str, _IndexStub | None] = {}
        # _UNINITIALIZED_CONTEXT = not attempted; None = failure; object = valid context.
        self._typeshed_context: object = _UNINITIALIZED_CONTEXT

    def get_local_index(self, stub_path: Path) -> _IndexStub | None:
        if stub_path not in self._local:
            self._local[stub_path] = _load_local_index(stub_path)
        return self._local[stub_path]

    def get_typeshed_index(self, module_name: str) -> _IndexStub | None:
        if module_name not in self._typeshed:
            if self._typeshed_context is _UNINITIALIZED_CONTEXT:
                self._typeshed_context = _initialize_typeshed_context()
            self._typeshed[module_name] = _load_typeshed_index(module_name, self._typeshed_context)
        return self._typeshed[module_name]


def _build_stub_index(tree: ast.Module) -> _IndexStub:
    index: _IndexStub = {}
    _index_stub_body(tree.body, [], index)
    return index


def _index_stub_body(statements: list[ast.stmt], prefix: list[str], index: _IndexStub) -> None:
    for statement in statements:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mapping_key = ".".join([*prefix, statement.name])
            index.setdefault(mapping_key, []).append(statement)

        elif isinstance(statement, ast.ClassDef):
            _index_stub_body(statement.body, [*prefix, statement.name], index)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def enrich_resolved_types(  # noqa: PLR0913, PLR0917
    base_types: ResolvedTypes | None,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    python_path: Path,
    module_name: str,
    parent_classes: list[str] | None = None,
    cache: CacheStubs | None = None,
) -> ResolvedTypes | None:
    enclosing_classes = parent_classes or []
    types = _enrich_from_local_stub(base_types, node, python_path, enclosing_classes, cache)
    types = _enrich_from_typeshed(types, node, module_name, enclosing_classes, cache)
    return _enrich_with_local_inference(types, node)


# ---------------------------------------------------------------------------
# Stubs locaux (.pyi)
# ---------------------------------------------------------------------------


def _enrich_from_local_stub(
    existing_types: ResolvedTypes | None,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    python_path: Path,
    parent_classes: list[str],
    cache: CacheStubs | None,
) -> ResolvedTypes | None:
    stub_path = python_path.with_suffix(".pyi")
    index = cache.get_local_index(stub_path) if cache is not None else _load_local_index(stub_path)
    if index is None:
        return existing_types

    mapping_key = ".".join([*parent_classes, node.name])
    candidates = index.get(mapping_key, [])
    if not candidates:
        return existing_types

    return _merge_stub_candidates(existing_types, candidates)


def _load_local_index(stub_path: Path) -> _IndexStub | None:
    if not stub_path.exists():
        return None
    tree = parse_file(stub_path)
    if tree is None:
        return None
    return _build_stub_index(tree)


def _merge_from_stub(
    existing_types: ResolvedTypes | None,
    stub_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ResolvedTypes | None:
    parameters: dict[str, TypeInfo] = dict(existing_types.parameters) if existing_types else {}
    return_: TypeInfo | None = existing_types.return_type if existing_types else None

    args = stub_node.args
    all_parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg:
        all_parameters = [*all_parameters, args.vararg]
    if args.kwarg:
        all_parameters = [*all_parameters, args.kwarg]

    changed = False
    for arg in all_parameters:
        if arg.arg in _IMPLICIT_PARAMETERS or arg.arg in parameters:
            continue
        if arg.annotation is not None:
            raw = ast.unparse(arg.annotation)
            parameters[arg.arg] = TypeInfo(
                type_str=normalize_type(raw),
                confidence=Confidence.EXPLICIT,
                provenance=Provenance.STUB,
                raw=raw,
            )
            changed = True

    if return_ is None and stub_node.returns is not None:
        raw = ast.unparse(stub_node.returns)
        return_ = TypeInfo(
            type_str=normalize_type(raw),
            confidence=Confidence.EXPLICIT,
            provenance=Provenance.STUB,
            raw=raw,
        )
        changed = True

    if not changed:
        return existing_types

    return ResolvedTypes(parameters=parameters, return_type=return_)


def _merge_stub_candidates(
    existing_types: ResolvedTypes | None,
    candidates: list[ast.FunctionDef | ast.AsyncFunctionDef],
) -> ResolvedTypes | None:
    for candidate in candidates:
        outcome = _merge_from_stub(existing_types, candidate)
        if outcome is not existing_types:
            return outcome
    return existing_types


# ---------------------------------------------------------------------------
# Stubs typeshed (via typeshed-client)
# ---------------------------------------------------------------------------


def _enrich_from_typeshed(
    existing_types: ResolvedTypes | None,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_name: str,
    parent_classes: list[str],
    cache: CacheStubs | None,
) -> ResolvedTypes | None:
    if cache is not None:
        index = cache.get_typeshed_index(module_name)
    else:
        ctx = _initialize_typeshed_context()
        index = _load_typeshed_index(module_name, ctx)

    if index is None:
        return existing_types

    mapping_key = ".".join([*parent_classes, node.name])
    candidates = index.get(mapping_key, [])
    if not candidates:
        return existing_types

    return _merge_stub_candidates(existing_types, candidates)


def _initialize_typeshed_context() -> object:
    try:
        import typeshed_client  # type: ignore # noqa: PGH003, PLC0415

        search_path = [Path(path) for path in sys.path if path]
        return typeshed_client.get_search_context(search_path=search_path)
    except ImportError:
        return None  # missing library - expected behavior
    except Exception:
        logger.warning("Unable to initialize typeshed context", exc_info=True)
        return None


def _load_typeshed_index(module_name: str, context: object) -> _IndexStub | None:
    if context is None:
        return None
    try:
        import typeshed_client  # type: ignore # noqa: PGH003, PLC0415

        stub_path = typeshed_client.get_stub_file(module_name, search_context=context)
    except ImportError:
        return None  # missing library - expected behavior
    except Exception:
        logger.debug("Typeshed error for module %s", module_name, exc_info=True)
        return None
    if stub_path is None:
        return None
    tree = parse_file(Path(stub_path))
    if tree is None:
        return None
    return _build_stub_index(tree)


# ---------------------------------------------------------------------------
# Simple local inference
# ---------------------------------------------------------------------------


def _analyze_body(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    targets: set[str],
) -> _BodyInferrer:
    body = node.body
    first_statement = body[0] if body else None
    if (
        isinstance(first_statement, ast.Expr)
        and isinstance(first_statement.value, ast.Constant)
        and isinstance(first_statement.value.value, str)
    ):
        body = body[1:]
    inferrer = _BodyInferrer(targets)
    for statement in body:
        inferrer.visit(statement)
    return inferrer


def _build_inference_result(
    existing_types: ResolvedTypes | None,
    parameter_inferences: dict[str, str],
    inferred_return: TypeInfo | None,
) -> ResolvedTypes | None:
    if not parameter_inferences and inferred_return is None:
        return existing_types
    parameters: dict[str, TypeInfo] = dict(existing_types.parameters) if existing_types else {}
    for identifier_name, type_str in parameter_inferences.items():
        parameters[identifier_name] = TypeInfo(
            type_str=type_str,
            confidence=Confidence.INFERRED_LOW,
            provenance=Provenance.LOCAL_INFERENCE,
            raw=None,
        )
    return_ = (existing_types.return_type if existing_types else None) or inferred_return
    return ResolvedTypes(parameters=parameters, return_type=return_)


def _enrich_with_local_inference(
    existing_types: ResolvedTypes | None,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ResolvedTypes | None:
    all_parameters = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    if node.args.vararg:
        all_parameters = [*all_parameters, node.args.vararg]
    if node.args.kwarg:
        all_parameters = [*all_parameters, node.args.kwarg]

    resolved = set(existing_types.parameters) if existing_types else set()
    targets = {
        parameter.arg
        for parameter in all_parameters
        if parameter.arg not in _IMPLICIT_PARAMETERS and parameter.arg not in resolved
    }
    return_already_resolved = existing_types is not None and existing_types.return_type is not None

    if not targets and return_already_resolved:
        return existing_types

    inferrer = _analyze_body(node, targets)
    parameter_inferences = inferrer.inferences

    type_environment: dict[str, str] = {}
    if existing_types:
        type_environment.update({identifier_name: info.type_str for identifier_name, info in existing_types.parameters.items()})
    type_environment.update(parameter_inferences)
    type_environment.update(inferrer.local_types)

    inferred_return: TypeInfo | None = None
    if not return_already_resolved:
        return_type = _infer_return_type(node, type_environment)
        if return_type:
            inferred_return = TypeInfo(
                type_str=return_type,
                confidence=Confidence.INFERRED_LOW,
                provenance=Provenance.LOCAL_INFERENCE,
                raw=None,
            )

    return _build_inference_result(existing_types, parameter_inferences, inferred_return)


class _BodyInferrer(ast.NodeVisitor):

    def __init__(self, targets: set[str]) -> None:
        self._targets = targets
        self.inferences: dict[str, str] = {}
        self.local_types: dict[str, str] = {}

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        pass

    def visit_Lambda(self, node: ast.Lambda) -> None:
        pass

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            self.generic_visit(node)
            return

        target = node.targets[0]

        if isinstance(target, ast.Name):
            type_init = _type_from_literal(node.value)
            if type_init and target.id in self._targets:
                self.inferences.setdefault(target.id, type_init)
            elif type_init:
                self.local_types[target.id] = type_init

        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            if target.value.id in self._targets:
                self.inferences.setdefault(target.value.id, "dict")

        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if (
            isinstance(node.target, ast.Name)
            and node.target.id in self._targets
            and isinstance(node.op, ast.Add)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            self.inferences.setdefault(node.target.id, "str")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        if isinstance(node.iter, ast.Name) and node.iter.id in self._targets:
            self.inferences.setdefault(node.iter.id, "Iterable")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # isinstance(x, T) -> x: T
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) == _NARGS_ISINSTANCE
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in self._targets
        ):
            name_type = _type_from_isinstance(node.args[1])
            if name_type:
                self.inferences.setdefault(node.args[0].id, name_type)

        # x.method(...) -> infer x's type from the method.
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            name_var = node.func.value.id
            method = node.func.attr
            if name_var in self._targets:
                if method in _LIST_METHODS:
                    self.inferences.setdefault(name_var, "list")
                elif method in _DICT_METHODS:
                    self.inferences.setdefault(name_var, "dict")

        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Infer return type
# ---------------------------------------------------------------------------


class _ReturnCollector(ast.NodeVisitor):

    def __init__(self) -> None:
        self.returns: list[ast.Return] = []

    def visit_Return(self, node: ast.Return) -> None:
        self.returns.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        pass

    def visit_Lambda(self, node: ast.Lambda) -> None:
        pass


def _infer_return_type(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    types_env: dict[str, str],
) -> str | None:
    collector = _ReturnCollector()
    for stmt in node.body:
        collector.visit(stmt)
    returns = collector.returns

    if not returns:
        return None

    return_types: list[str] = []
    for ret in returns:
        if ret.value is None:
            return_types.append("None")
        else:
            t = _infer_expression_type(ret.value, types_env)
            if t is None:
                return None  # At least one unknown return; abort.
            return_types.append(t)

    # Implicit path: when the last statement is neither return nor raise, the
    # function may reach the end of the body and implicitly return None.
    if node.body and not isinstance(node.body[-1], (ast.Return, ast.Raise)):
        return_types.append("None")

    unique = set(return_types)
    return next(iter(unique)) if len(unique) == 1 else None


def _infer_expression_type(syntax_node: ast.expr, types_env: dict[str, str]) -> str | None:
    type_literal = _type_from_literal(syntax_node)
    if type_literal:
        return type_literal

    if isinstance(syntax_node, ast.Name) and syntax_node.id in types_env:
        return types_env[syntax_node.id]

    if isinstance(syntax_node, ast.BinOp) and isinstance(syntax_node.op, (ast.Add, ast.Sub, ast.Mult)):
        left = _infer_expression_type(syntax_node.left, types_env)
        right = _infer_expression_type(syntax_node.right, types_env)
        if left == right and left in {"int", "float", "str"}:
            return left

    return None


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------


def _type_from_literal(syntax_node: ast.expr) -> str | None:
    type_node = _NODE_TYPES.get(type(syntax_node))
    if type_node:
        return type_node
    if isinstance(syntax_node, ast.Constant):
        # bool before int because bool is a subclass of int.
        return _CONSTANT_TYPES.get(type(syntax_node.value))
    return None


def _type_from_isinstance(syntax_node: ast.expr) -> str | None:
    if isinstance(syntax_node, ast.Name):
        return syntax_node.id
    if isinstance(syntax_node, ast.Attribute):
        return syntax_node.attr
    return None


# ---------------------------------------------------------------------------
# Exception propagation through the callgraph (it.8 phase 4)
# ---------------------------------------------------------------------------


def _index_functions_project(project_record: ProjectRecord) -> dict[str, FunctionRecord]:
    return {fn.qualified_name: fn for fn in iter_functions(project_record.modules)}


_CATCH_ALL_TYPES: frozenset[str] = frozenset({"Exception", "BaseException"})
"""Python hierarchy roots that catch all derived exceptions."""


def _is_caught(exc_type: str, caught: frozenset[str]) -> bool:
    return exc_type in caught or "*" in caught


def _is_caught_at(fn: FunctionRecord, exc_type: str, line: int, *, exception_type_resolved: bool = True) -> bool:
    for block in fn.except_blocks or []:
        if block.is_reraised:
            continue
        if block.try_start and block.try_end and not block.try_start <= line <= block.try_end:
            continue
        if not exception_type_resolved and block.caught_types:
            continue
        caught = (
            frozenset({"*"})
            if not block.caught_types or _CATCH_ALL_TYPES.intersection(block.caught_types)
            else frozenset(block.caught_types)
        )
        if _is_caught(exc_type, caught):
            return True
    return False


_ExceptionIdentity = tuple[str, str | None, bool, bool, str | None, Provenance, bool]


def _exception_identity(
    exception: ExceptionRecord,
) -> _ExceptionIdentity:
    condition = exception.condition.expression if exception.condition is not None else None
    return (
        exception.exception_type,
        exception.message,
        exception.is_reraise,
        exception.chained_from,
        condition,
        exception.provenance,
        exception.exception_type_resolved,
    )


def exception_escapes(function_record: FunctionRecord, exception: ExceptionRecord) -> bool:
    if exception.provenance is Provenance.CALLGRAPH_PROPAGATION:
        return True
    return not _is_caught_at(
        function_record, exception.exception_type, exception.raise_line, exception_type_resolved=exception.exception_type_resolved
    )


def _add_propagated_exception(
    fn: FunctionRecord,
    source: ExceptionRecord,
    origin_line: int,
    existing: set[_ExceptionIdentity],
    depth: int,
) -> None:
    propagated = ExceptionRecord(
        exception_type=source.exception_type,
        message=source.message,
        raise_line=origin_line,
        is_reraise=source.is_reraise,
        chained_from=source.chained_from,
        condition=source.condition,
        provenance=Provenance.CALLGRAPH_PROPAGATION,
        propagation_depth=depth,
        exception_type_resolved=source.exception_type_resolved,
    )
    identity = _exception_identity(propagated)
    if identity in existing:
        return
    if fn.exceptions is None:
        fn.exceptions = []
    fn.exceptions.append(propagated)
    existing.add(identity)
    if fn.exceptions_confidence == Confidence.ABSENT:
        fn.exceptions_confidence = Confidence.INFERRED_HIGH


def propagate_exceptions_via_callgraph(  # noqa: C901 - bounded paths, cycle checks and per-call handlers.
    project_record: ProjectRecord,
    callgraph: dict[str, list[CallgraphEdge]],
    max_depth: int = _DEFAULT_MAX_DEPTH,
) -> None:
    if type(max_depth) is not int or max_depth < 0:
        message = "max_depth must be a non-negative integer."
        raise ValueError(message)
    index_fn = _index_functions_project(project_record)
    for fn in index_fn.values():
        if fn.exceptions is not None:
            previous_count = len(fn.exceptions)
            fn.exceptions = [
                exception for exception in fn.exceptions if exception.provenance is not Provenance.CALLGRAPH_PROPAGATION
            ]
            if previous_count and not fn.exceptions and fn.exceptions_confidence is Confidence.INFERRED_HIGH:
                fn.exceptions_confidence = Confidence.ABSENT
    source_exceptions = {qname: tuple(fn.exceptions or []) for qname, fn in index_fn.items()}

    for caller_qname in sorted(index_fn):
        fn = index_fn[caller_qname]
        existing = {_exception_identity(exception) for exception in fn.exceptions or []}
        # ponytail: enumerate bounded simple paths; memoize catch contexts if wide graphs dominate.
        pending: deque[tuple[str, tuple[tuple[str, int], ...]]] = deque([(caller_qname, ())])
        while pending:
            current, path = pending.popleft()
            if path:
                for exception in source_exceptions[current]:
                    if exception_escapes(index_fn[current], exception) and all(
                        not _is_caught_at(
                            index_fn[ancestor],
                            exception.exception_type,
                            line,
                            exception_type_resolved=exception.exception_type_resolved,
                        )
                        for ancestor, line in path
                    ):
                        _add_propagated_exception(fn, exception, path[0][1], existing, len(path))
            if len(path) >= max_depth:
                continue
            visited = {ancestor for ancestor, _ in path} | {current}
            for edge in sorted(callgraph.get(current, []), key=lambda item: (item.line, item.target_qname)):
                if not edge.is_external and edge.target_qname in index_fn and edge.target_qname not in visited:
                    pending.append((edge.target_qname, (*path, (current, edge.line))))
