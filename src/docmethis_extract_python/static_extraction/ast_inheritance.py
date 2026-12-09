# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
import logging
import sys
from collections import deque
from typing import TYPE_CHECKING

from docmethis_extract_python.static_extraction.attribute_inventory import complete_attribute_inventories
from docmethis_extract_python.static_extraction.models import (
    ClassHierarchy,
    ClassRecord,
    Confidence,
    ImplicitProtocol,
    MethodOrigin,
    ModuleRecord,
    ProjectRecord,
    name_simple,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Name of the Python hierarchy root, used as a sentinel instead of magic strings.
_PYTHON_ROOT = "object"

# Reserve three quarters of the limit for the calling environment; cap at 200
# for reasonable hierarchies. Computed once when the module loads.
_MRO_MAX_DEPTH: int = min(200, sys.getrecursionlimit() // 4)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class InvalidProtocolOrderError(AssertionError):

    def __init__(self, more_specific: str, more_general: str) -> None:
        super().__init__(
            f"Invalid _PROTOCOLES order: '{more_specific}' (more specific) must precede '{more_general}' (more general).",
        )


# ---------------------------------------------------------------------------
# Implicit protocols - map required dunders to protocol names.
# Order matters: most specific to least specific.
# Invariant: a protocol P_a whose dunders are a superset of P_b's must appear
# BEFORE P_b in this list. Example: Iterator before Iterable.
# ---------------------------------------------------------------------------

_PROTOCOLS: list[tuple[frozenset[str], str]] = [
    (frozenset({"__iter__", "__next__"}), "Iterator"),
    (frozenset({"__aiter__", "__anext__"}), "AsyncIterator"),
    (frozenset({"__enter__", "__exit__"}), "ContextManager"),
    (frozenset({"__aenter__", "__aexit__"}), "AsyncContextManager"),
    (frozenset({"__getitem__", "__len__"}), "Mapping"),
    (frozenset({"__iter__"}), "Iterable"),
    (frozenset({"__contains__"}), "Container"),
    (frozenset({"__len__"}), "Sized"),
    (frozenset({"__getitem__"}), "Sequence"),
    (frozenset({"__call__"}), "Callable"),
    (frozenset({"__hash__"}), "Hashable"),
    (frozenset({"__eq__", "__lt__"}), "Comparable"),
    (frozenset({"__await__"}), "Awaitable"),
]


def _detect_violations_order(
    protocols: list[tuple[frozenset[str], str]],
) -> list[tuple[str, str]]:
    violations: list[tuple[str, str]] = []
    for i, (dunders_i, name_i) in enumerate(protocols):
        for j, (dunders_j, name_j) in enumerate(protocols):
            # Violation: i appears before j (i < j), but i is less specific
            # than j (dunders_i < dunders_j). j should precede i.
            if i < j and dunders_i < dunders_j:
                violations.append((name_j, name_i))
    return violations


def _verify_order_protocols() -> None:
    violations = _detect_violations_order(_PROTOCOLS)
    for name_j, name_i in violations:
        raise InvalidProtocolOrderError(name_j, name_i)


_verify_order_protocols()


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _walk_no_inner_scope(node: ast.AST) -> Iterator[ast.AST]:
    stack: deque[ast.AST] = deque([node])
    while stack:
        current = stack.pop()
        yield current
        for child in ast.iter_child_nodes(current):
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
            ):
                continue
            stack.append(child)


# ---------------------------------------------------------------------------
# AST extraction - called during parsing (visit_ClassDef)
# ---------------------------------------------------------------------------


def extract_bases_raw(node: ast.ClassDef) -> list[str]:
    return [ast.unparse(base) for base in node.bases]


def is_abstract_class(node: ast.ClassDef) -> bool:
    abstract_names = {"ABC", "abc.ABC", "ABCMeta", "abc.ABCMeta"}
    for base in node.bases:
        if ast.unparse(base) in abstract_names:
            return True
    for keyword in node.keywords:
        if keyword.arg == "metaclass" and ast.unparse(keyword.value) in abstract_names:
            return True
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in item.decorator_list:
                if ast.unparse(dec) in ("abstractmethod", "abc.abstractmethod"):
                    return True
    return False


# "Few methods" threshold for the mixin heuristic, defaulting to
# ``ConfigurationDocmethis.mixin_max_methods`` (overridable in [tool.docmethis]).
# Real mixins usually expose one to three methods; 5 is a conservative bound
# that avoids classifying large utility *Mixin classes as pure mixins.
DEFAULT_MIXIN_MAX_METHODS: int = 5


# ---------------------------------------------------------------------------
# Helpers - analyze the __init__ body (phase 7a it.10)
# ---------------------------------------------------------------------------


def _is_super_init_call(statement: ast.stmt) -> bool:
    if not isinstance(statement, ast.Expr):
        return False
    call = statement.value
    if not isinstance(call, ast.Call):
        return False
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr != "__init__":
        return False
    inner = func.value
    return isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "super"


def _is_inert_statement(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Constant):
        return False
    item_value = statement.value.value
    return isinstance(item_value, str) or item_value is ...


def _is_simple_init(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    all_args = method.args.posonlyargs + method.args.args
    self_name = all_args[0].arg if all_args else "self"

    for stmt in method.body:
        if _is_inert_statement(stmt):
            continue
        if _is_super_init_call(stmt):
            continue
        if isinstance(stmt, ast.Assign) and all(_is_self_attribute(t, self_name) for t in stmt.targets):
            continue
        if isinstance(stmt, ast.AnnAssign) and _is_self_attribute(stmt.target, self_name):
            continue
        return False
    return True


def is_mixin(node: ast.ClassDef, mixin_max_methods: int = DEFAULT_MIXIN_MAX_METHODS) -> bool:
    if not node.name.endswith("Mixin"):
        return False

    methods = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]

    init = next((m for m in methods if m.name == "__init__"), None)
    if init is not None and not _is_simple_init(init):
        logger.debug(
            "Class '%s' excluded from mixin detection: complex __init__.",
            node.name,
        )
        return False

    if len(methods) > mixin_max_methods:
        logger.debug(
            "Class '%s' excluded from mixin detection: %d methods > threshold %d.",
            node.name,
            len(methods),
            mixin_max_methods,
        )
        return False

    return True


def extract_class_attributes(node: ast.ClassDef) -> list[str]:
    attrs: list[str] = []
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            attrs.append(item.target.id)
        elif isinstance(item, ast.Assign):
            attrs.extend(target.id for target in item.targets if isinstance(target, ast.Name))
    return attrs


def _is_self_attribute(target: ast.expr, self_name: str) -> bool:
    return isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == self_name


def _targets(stmt: ast.stmt) -> list[ast.expr]:
    if isinstance(stmt, ast.Assign):
        return stmt.targets
    if isinstance(stmt, ast.AnnAssign):
        return [stmt.target]
    return []


def extract_instance_attributes(node: ast.ClassDef) -> list[str]:
    attrs: list[str] = []
    seen: set[str] = set()

    for item in node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        all_args = item.args.posonlyargs + item.args.args
        if not all_args:
            continue
        self_name = all_args[0].arg

        for stmt_node in _walk_no_inner_scope(item):
            for target in _targets(stmt_node):
                if _is_self_attribute(target, self_name) and target.attr not in seen:
                    attrs.append(target.attr)
                    seen.add(target.attr)

    return attrs


def prepare_class_hierarchy(node: ast.ClassDef, mixin_max_methods: int = DEFAULT_MIXIN_MAX_METHODS) -> ClassHierarchy:
    return ClassHierarchy(
        direct_parents=extract_bases_raw(node),
        mro_list=[],
        is_abstract=is_abstract_class(node),
        is_mixin=is_mixin(node, mixin_max_methods=mixin_max_methods),
    )


# ---------------------------------------------------------------------------
# Helpers - extract a method name
# ---------------------------------------------------------------------------


def _name_method(m: object) -> str:
    name: str | None = getattr(m, "name", None)
    if name:
        return name
    return name_simple(m.qualified_name)


# ---------------------------------------------------------------------------
# Protocol detection - usable at any stage
# ---------------------------------------------------------------------------


def detect_protocols(
    class_: ClassRecord,
    index_classes: dict[str, ClassRecord],
) -> list[ImplicitProtocol]:
    methods: set[str] = {_name_method(m) for m in class_.methods}

    mro = class_.hierarchy.mro_list if (class_.hierarchy and class_.hierarchy.mro_list) else []
    for parent_qname in mro[1:]:  # [0] = the class itself
        if parent_qname == _PYTHON_ROOT:
            continue
        parent = index_classes.get(parent_qname)
        if parent is not None:
            methods.update(_name_method(m) for m in parent.methods)

    return [
        ImplicitProtocol(name=protocol_name, dunder_methods=sorted(dunders))
        for dunders, protocol_name in _PROTOCOLS
        if dunders.issubset(methods)
    ]


# ---------------------------------------------------------------------------
# Method classification - new / overridden (it.8)
# ---------------------------------------------------------------------------


def classify_methods(
    class_: ClassRecord,
    index_classes: dict[str, ClassRecord],
) -> None:
    if class_.hierarchy is None or not class_.hierarchy.mro_list:
        return

    own_names: set[str] = {_name_method(m) for m in class_.methods}

    # --- Step 1: mark NEW / OVERRIDDEN on own methods ---
    names_parents: set[str] = set()
    for parent_qname in class_.hierarchy.mro_list[1:]:
        parent = index_classes.get(parent_qname)
        if parent is None:
            continue
        for m in parent.methods:
            names_parents.add(_name_method(m))

    for method in class_.methods:
        method_name = _name_method(method)
        method.method_origin = MethodOrigin.OVERRIDDEN if method_name in names_parents else MethodOrigin.NEW

    # --- Step 2: populate inherited_methods (nearest parent defining the method) ---
    # Store in ClassRecord.inherited_methods separately from methods to preserve
    # the invariant "methods = methods defined on this class" and avoid duplicate
    # qualified_names across the project.
    import copy  # noqa: PLC0415 - local import avoids a potential circular import

    class_.inherited_methods = []
    already_seen: set[str] = set(own_names)
    for parent_qname in class_.hierarchy.mro_list[1:]:
        parent = index_classes.get(parent_qname)
        if parent is None:
            continue
        for m in parent.methods:
            method_name = _name_method(m)
            if method_name in already_seen:
                continue
            inherited_method = copy.copy(m)
            inherited_method.method_origin = MethodOrigin.INHERITED
            class_.inherited_methods.append(inherited_method)
            already_seen.add(method_name)


# ---------------------------------------------------------------------------
# Post-processing - resolve MRO and protocols across the project
# ---------------------------------------------------------------------------


def _build_index_classes(project_record: ProjectRecord) -> dict[str, ClassRecord]:
    return {class_.qualified_name: class_ for module in project_record.modules for class_ in module.classes}


def _build_mapping_names(module: ModuleRecord) -> dict[str, str]:
    mapping: dict[str, str] = {}

    def _set_mapping(mapping_key: str, item_value: str, analysis_context: str) -> None:
        if mapping_key in mapping:
            if mapping[mapping_key] == item_value:
                return
            logger.debug(
                "Name collision in module '%s' mapping: key '%s' mapped to '%s', overwritten by '%s' (%s).",
                module.module_name,
                mapping_key,
                mapping[mapping_key],
                item_value,
                analysis_context,
            )
        mapping[mapping_key] = item_value

    for class_ in module.classes:
        simple = name_simple(class_.qualified_name)
        # Add the simple key (for example, "Foo") only for top-level classes;
        # otherwise a nested class and a top-level class with the same name collide.
        # Nested classes remain reachable in two ways:
        # - qualified reference ("Outer.Inner") through the two-step lookup in
        #   _resolve_name_base;
        # - bare reference from an enclosing scope ("Inner" in Outer) through
        #   _resolve_name_base_lexical, which checks scopes before this mapping.
        if module.module_name + "." + simple == class_.qualified_name:
            _set_mapping(simple, class_.qualified_name, "local class")
        # Always register the qualified key (direct fqn lookup).
        _set_mapping(class_.qualified_name, class_.qualified_name, "local class (fqn)")

    for imp in module.imports:
        # `from X import *` introduces no usable name here. Registering it would
        # create the literal '*' key, causing two star imports in one module to
        # collide on a phantom key. Star-imported bases remain unresolved as before,
        # without polluting the mapping or reporting a nonexistent collision.
        if imp.name == "*":
            continue

        # from X import Y [as Z] -> key=alias|Y, value=X.Y
        # import X.Y.Z [as Z]   -> key=alias|X.Y.Z, value=X.Y.Z
        mapping_key = imp.alias or imp.name or imp.module
        _set_mapping(mapping_key, f"{imp.module}.{imp.name}" if imp.name else imp.module, "import")

    return mapping


def _resolve_name_base(identifier_name: str, mapping: dict[str, str]) -> str:
    if identifier_name in mapping:
        return mapping[identifier_name]
    first_segment = identifier_name.split(".", maxsplit=1)[0]
    if first_segment in mapping:
        return mapping[first_segment] + identifier_name[len(first_segment) :]
    return identifier_name


def _enclosing_scopes(qualified_name: str, module_name: str) -> list[str]:
    prefix = module_name + "."
    if not qualified_name.startswith(prefix):
        return [module_name]

    segments = qualified_name[len(prefix) :].split(".")
    scopes = [module_name + "." + ".".join(segments[:i]) for i in range(len(segments) - 1, 0, -1)]
    scopes.append(module_name)
    return scopes


def _resolve_name_base_lexical(
    identifier_name: str,
    class_: ClassRecord,
    mapping: dict[str, str],
    index: dict[str, ClassRecord],
) -> str:
    for scope in _enclosing_scopes(class_.qualified_name, class_.parent_module):
        candidate = f"{scope}.{identifier_name}"
        if candidate in index:
            return candidate

    return _resolve_name_base(identifier_name, mapping)


def _c3_merge(sequences: list[list[str]]) -> list[str] | None:
    sequences = [list(s) for s in sequences if s]
    result: list[str] = []

    while True:
        sequences = [s for s in sequences if s]
        if not sequences:
            return result
        for seq in sequences:
            head = seq[0]
            if not any(head in s[1:] for s in sequences):
                result.append(head)
                for s in sequences:
                    if s and s[0] == head:
                        del s[0]
                break
        else:
            logger.warning(
                "Inconsistent C3 MRO - unable to linearize from node: %s",
                sequences[0][0] if sequences[0] else "?",
            )
            return None


def _mro_recursive(
    identifier_name: str,
    index: dict[str, ClassRecord],
    cache: dict[str, list[str] | None],
    source_path: frozenset[str] = frozenset(),
    depth: int = 0,
) -> list[str] | None:
    # Consult the cache only outside the current path so a real cycle is not hidden.
    if identifier_name not in source_path and identifier_name in cache:
        return cache[identifier_name]

    result: list[str] | None

    if depth > _MRO_MAX_DEPTH:
        logger.warning(
            "MRO depth limit reached (%d) for class: %s - calculation truncated.",
            _MRO_MAX_DEPTH,
            identifier_name,
        )
        result = None
    elif identifier_name == _PYTHON_ROOT:
        result = [_PYTHON_ROOT]
    elif identifier_name in source_path:
        logger.warning("Inheritance cycle detected for class: %s", identifier_name)
        result = None
    elif identifier_name not in index:
        result = [identifier_name, _PYTHON_ROOT]
    else:
        class_ = index[identifier_name]
        if class_.hierarchy is None or not class_.hierarchy.direct_parents:
            result = [identifier_name, _PYTHON_ROOT]
        else:
            new_path = source_path | {identifier_name}
            parents = class_.hierarchy.direct_parents
            parent_mros: list[list[str]] = []
            for p in parents:
                mro_p = _mro_recursive(p, index, cache, new_path, depth + 1)
                if mro_p is None:
                    result = None
                    break
                parent_mros.append(mro_p)
            else:
                result = _c3_merge([[identifier_name], *parent_mros, list(parents)])

    # Cache only outside the current path.
    if identifier_name not in source_path:
        cache[identifier_name] = result

    return result


def resolve_mro(
    class_: ClassRecord,
    index: dict[str, ClassRecord],
    cache: dict[str, list[str] | None] | None = None,
) -> list[str] | None:
    if cache is None:
        cache = {}
    return _mro_recursive(class_.qualified_name, index, cache)


def _resolve_parents_project(
    project_record: ProjectRecord,
    index: dict[str, ClassRecord],
) -> None:
    for module in project_record.modules:
        mapping = _build_mapping_names(module)
        for class_ in module.classes:
            if class_.hierarchy is None:
                continue
            class_.hierarchy.direct_parents = [
                p if (p in index or p == _PYTHON_ROOT) else _resolve_name_base_lexical(p, class_, mapping, index)
                for p in class_.hierarchy.direct_parents
            ]


def _compute_mro_project(project_record: ProjectRecord, index: dict[str, ClassRecord]) -> None:
    cache: dict[str, list[str] | None] = {}
    for module in project_record.modules:
        for class_ in module.classes:
            if class_.hierarchy is None:
                continue
            mro = resolve_mro(class_, index, cache=cache)
            if mro is None:
                logger.warning(
                    "MRO cannot be calculated for '%s' - hierarchy_confidence will become LOW.",
                    class_.qualified_name,
                )
                class_.hierarchy.mro_list = []
            else:
                class_.hierarchy.mro_list = mro


def _detect_protocols_project(project_record: ProjectRecord, index_classes: dict[str, ClassRecord]) -> None:
    for module in project_record.modules:
        for class_ in module.classes:
            class_.protocols = detect_protocols(class_, index_classes)
            if class_.hierarchy is None:
                class_.hierarchy_confidence = Confidence.ABSENT
            elif not class_.hierarchy.mro_list:
                class_.hierarchy_confidence = Confidence.INFERRED_LOW
            else:
                class_.hierarchy_confidence = Confidence.EXPLICIT


def analyze_inheritance_project(project_record: ProjectRecord) -> None:
    index = _build_index_classes(project_record)
    _resolve_parents_project(project_record, index)
    _compute_mro_project(project_record, index)
    for module in project_record.modules:
        for class_ in module.classes:
            classify_methods(class_, index)
    _detect_protocols_project(project_record, index)
    complete_attribute_inventories(index)
