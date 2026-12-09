# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
import dataclasses
import logging
import re
from typing import TYPE_CHECKING, NamedTuple

from docmethis_extract_python.static_extraction.ast_parser import parse_file_with_lines
from docmethis_extract_python.static_extraction.models import (
    CallgraphEdge,
    ClassRecord,
    Confidence,
    FunctionRecord,
    ImportRecord,
    MethodType,
    ModuleRecord,
    ProjectRecord,
    iter_functions,
    name_simple,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

# Default value, overridable through build_callgraph().
_CALLGRAPH_MAX_DEPTH: int = 5


# FIX #8: express _AstIndex keys through NamedTuple so (lineno, name) fields
# are explicit instead of an anonymous tuple[int, str].
class _AstKey(NamedTuple):

    lineno: int
    name: str


# Type alias for a module's AST-node index.
_AstIndex = dict[_AstKey, ast.FunctionDef | ast.AsyncFunctionDef]

# Regex validating resolvable call forms.
# Accept only qualified Python names (a.b.c); ignore subscripts, lambdas, and
# nested calls. FIX #4: apply this filter in _resolve_call_qualified (ast.Attribute
# calls) as well as the final _process_call fallback.
_DOTTED_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


@dataclasses.dataclass
class _CallgraphContext:

    ast_index: _AstIndex
    mapping: dict[str, str]
    index_fn: dict[str, FunctionRecord]
    index_cls: dict[str, ClassRecord]


class _ResolveCallParams(NamedTuple):

    func: ast.Attribute
    source: str
    fn_record: FunctionRecord
    context: _CallgraphContext
    line: int


# ---------------------------------------------------------------------------
# Project index
# ---------------------------------------------------------------------------


def _effective_modules(modules: list[ModuleRecord]) -> list[ModuleRecord]:
    implementations = {module.module_name for module in modules if not module.is_stub}
    return [module for module in modules if not (module.is_stub and module.module_name in implementations)]


def _index_functions(project_record: ProjectRecord) -> dict[str, FunctionRecord]:
    return {fn.qualified_name: fn for fn in iter_functions(_effective_modules(project_record.modules))}


def _index_classes(project_record: ProjectRecord) -> dict[str, ClassRecord]:
    return {class_.qualified_name: class_ for module in _effective_modules(project_record.modules) for class_ in module.classes}


# ---------------------------------------------------------------------------
# Module exports (for resolving internal star imports)
# ---------------------------------------------------------------------------


def _module_exported_names(module: ModuleRecord, tree: ast.Module) -> frozenset[str]:
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            value = node.value
            if isinstance(value, (ast.List, ast.Tuple)):
                return frozenset(elt.value for elt in value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str))

    names: set[str] = set()
    for fn in module.functions:
        simple = name_simple(fn.qualified_name)
        if not simple.startswith("_"):
            names.add(simple)
    for cls in module.classes:
        simple = name_simple(cls.qualified_name)
        if not simple.startswith("_"):
            names.add(simple)
    return frozenset(names)


@dataclasses.dataclass(frozen=True)
class _ExportContext:

    # module -> names it exposes (``__all__`` or public definitions)
    exported_names: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    # module -> {visible name: original qualified_name}
    origins: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    # qualified_names actually defined in the project (re-export stop condition)
    known_symbols: frozenset[str] = frozenset()

    def resolve(self, target_symbol: str) -> str:
        seen: set[str] = set()
        while target_symbol not in self.known_symbols and target_symbol not in seen:
            seen.add(target_symbol)
            module_name, _, identifier_name = target_symbol.rpartition(".")
            next_origin = self.origins.get(module_name, {}).get(identifier_name)
            if next_origin is None or next_origin == target_symbol:
                break
            target_symbol = next_origin

        return target_symbol


def _module_origins(module: ModuleRecord) -> dict[str, str]:
    origins: dict[str, str] = {}

    for fn in module.functions:
        origins[name_simple(fn.qualified_name)] = fn.qualified_name

    for class_ in module.classes:
        origins[name_simple(class_.qualified_name)] = class_.qualified_name

    for imp in module.imports:
        if imp.name in (None, "*"):
            continue

        target_symbol = _absolutize_module(imp.module, module) or imp.module
        # Local definitions win: `from .x import f` followed by `def f` in the
        # same module refers to the local definition.
        origins.setdefault(imp.alias or imp.name, f"{target_symbol}.{imp.name}")

    return origins


# ---------------------------------------------------------------------------
# Module resolution mapping
# ---------------------------------------------------------------------------


def _absolutize_module(imported_name: str, current_module: ModuleRecord) -> str | None:
    level = len(imported_name) - len(imported_name.lstrip("."))
    if level == 0:
        return imported_name

    suffix = imported_name[level:]
    is_package = current_module.file_path.stem == "__init__"
    package = current_module.module_name if is_package else current_module.module_name.rpartition(".")[0]

    # Move up (level - 1) steps from the anchor package.
    segments = package.rsplit(".", level - 1)
    if not package or len(segments) < level:
        return None

    base = segments[0]
    return f"{base}.{suffix}" if suffix else base


def _apply_star_imports(
    star_imports: list[ImportRecord],
    mapping: dict[str, str],
    current_module: ModuleRecord,
    exports: _ExportContext,
) -> None:
    for imp in star_imports:
        target_symbol = _absolutize_module(imp.module, current_module)
        if target_symbol is not None and target_symbol in exports.exported_names:
            names = exports.exported_names[target_symbol]
            for identifier_name in names:
                mapping.setdefault(identifier_name, exports.resolve(f"{target_symbol}.{identifier_name}"))
            logger.info(
                "Resolved star import in '%s': 'from %s import *' -> '%s', %d symbols.",
                current_module.file_path,
                imp.module,
                target_symbol,
                len(names),
            )
        else:
            logger.debug(
                "Ignored external star import in '%s': 'from %s import *' - symbols cannot be resolved statically.",
                current_module.file_path,
                imp.module,
            )


def _module_mapping(module: ModuleRecord, exports: _ExportContext | None = None) -> dict[str, str]:
    exports = exports or _ExportContext()
    mapping: dict[str, str] = {}

    def _set(mapping_key: str, item_value: str) -> None:
        if mapping_key in mapping and mapping[mapping_key] != item_value:
            logger.debug(
                "Collision in _module_mapping: '%s' -> '%s' ignored; already mapped to '%s'.",
                mapping_key,
                item_value,
                mapping[mapping_key],
            )
            return
        mapping.setdefault(mapping_key, item_value)

    for fn in module.functions:
        _set(name_simple(fn.qualified_name), fn.qualified_name)
        _set(fn.qualified_name, fn.qualified_name)

    for class_ in module.classes:
        _set(name_simple(class_.qualified_name), class_.qualified_name)
        _set(class_.qualified_name, class_.qualified_name)
        for m in class_.methods:
            _set(f"{name_simple(class_.qualified_name)}.{name_simple(m.qualified_name)}", m.qualified_name)

    # Pass 1 - explicit imports (highest priority over star imports).
    star_imports: list[ImportRecord] = []
    for imp in module.imports:
        if imp.name == "*":
            star_imports.append(imp)
            continue
        # from X import Y [as Z] -> key=alias|Y, value=X.Y
        # import X.Y.Z [as Z] -> key=alias|X, value=key (first segment only)
        # Absolutize X for relative imports ('.utils' -> 'pkg.utils'); otherwise
        # it could not match index_fn, which uses absolute names.
        target_symbol = _absolutize_module(imp.module, module) or imp.module
        mapping_key = imp.alias or imp.name or imp.module.split(".")[0]
        # `from pkg import f` where pkg/__init__ re-exports f from pkg.api: the
        # naive 'pkg.f' is absent from every index and the edge would be external.
        item_value = exports.resolve(f"{target_symbol}.{imp.name}") if imp.name else mapping_key
        _set(mapping_key, item_value)

    # Pass 2 - star imports (after explicit imports to preserve their priority).
    _apply_star_imports(star_imports, mapping, module, exports)

    return mapping


# ---------------------------------------------------------------------------
# Resolve call names
# ---------------------------------------------------------------------------


def _resolve_name(
    identifier_name: str,
    mapping: dict[str, str],
    index_fn: dict[str, FunctionRecord],
) -> tuple[str, bool, str | None]:
    if identifier_name in mapping:
        resolved = mapping[identifier_name]
        is_ext = resolved not in index_fn
        return resolved, is_ext, (resolved.split(".")[0] if is_ext else None)

    parts = identifier_name.split(".")
    if len(parts) > 1 and parts[0] in mapping:
        prefix = mapping[parts[0]]
        resolved = f"{prefix}.{'.'.join(parts[1:])}"
        is_ext = resolved not in index_fn
        return resolved, is_ext, (resolved.split(".")[0] if is_ext else None)

    return identifier_name, True, parts[0] or None


# ---------------------------------------------------------------------------
# Resolve methods through MRO
# ---------------------------------------------------------------------------


def _resolve_method_via_mro(
    method_name: str,
    parent_class: str,
    index_cls: dict[str, ClassRecord],
    index_fn: dict[str, FunctionRecord],
    *,
    skip_first: bool = False,
) -> str | None:
    class_ = index_cls.get(parent_class)
    if class_ is None:
        return None

    mro = class_.hierarchy.mro_list if (class_.hierarchy and class_.hierarchy.mro_list) else [parent_class]
    start = 1 if skip_first else 0

    for ancestor in mro[start:]:
        candidate = f"{ancestor}.{method_name}"
        if candidate in index_fn:
            return candidate

    return None


# ---------------------------------------------------------------------------
# Collect calls in a function (iterative AST walk)
# ---------------------------------------------------------------------------


def _first_parameter_name(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    all_args = node.args.posonlyargs + node.args.args
    return all_args[0].arg if all_args else None


def _resolve_call_via_self(
    params: _ResolveCallParams,
    self_name: str | None,
) -> CallgraphEdge | None:
    if (
        not isinstance(params.func.value, ast.Name)
        or self_name is None
        or params.func.value.id != self_name
        or params.fn_record.parent_class is None
    ):
        return None

    attr = params.func.attr
    target = _resolve_method_via_mro(attr, params.fn_record.parent_class, params.context.index_cls, params.context.index_fn)
    if target is None:
        target = f"{params.fn_record.parent_class}.{attr}"
        is_ext = target not in params.context.index_fn
        ext_lib = target.split(".")[0] if is_ext else None
    else:
        is_ext = False
        ext_lib = None

    return CallgraphEdge(
        source_qname=params.source,
        target_qname=target,
        call_type="via_self",
        is_external=is_ext,
        external_lib=ext_lib,
        line=params.line,
    )


def _resolve_call_via_super(
    params: _ResolveCallParams,
) -> CallgraphEdge | None:
    if not (
        isinstance(params.func.value, ast.Call)
        and isinstance(params.func.value.func, ast.Name)
        and params.func.value.func.id == "super"
        and params.fn_record.parent_class is not None
    ):
        return None

    attr = params.func.attr
    target = _resolve_method_via_mro(
        attr,
        params.fn_record.parent_class,
        params.context.index_cls,
        params.context.index_fn,
        skip_first=True,
    )
    if target is None:
        return None

    return CallgraphEdge(
        source_qname=params.source,
        target_qname=target,
        call_type="via_super",
        is_external=False,
        external_lib=None,
        line=params.line,
    )


def _resolve_call_qualified(
    params: _ResolveCallParams,
) -> CallgraphEdge | None:
    try:
        identifier_name = ast.unparse(params.func)
    except ValueError:
        return None

    if not _DOTTED_NAME_RE.match(identifier_name):
        logger.debug(
            "Ignored unresolvable qualified call form: '%s' (source=%s, line=%d)",
            identifier_name,
            params.source,
            params.line,
        )
        return None

    target, is_ext, ext_lib = _resolve_name(identifier_name, params.context.mapping, params.context.index_fn)
    return CallgraphEdge(
        source_qname=params.source,
        target_qname=target,
        call_type="qualified_call",
        is_external=is_ext,
        external_lib=ext_lib,
        line=params.line,
    )


def _process_call(
    call_node: ast.Call,
    source: str,
    self_name: str | None,
    fn_record: FunctionRecord,
    context: _CallgraphContext,
) -> CallgraphEdge | None:
    func = call_node.func
    line = call_node.lineno

    # --- self.method(), super().method(), or qualified_call ---
    if isinstance(func, ast.Attribute):
        params = _ResolveCallParams(func, source, fn_record, context, line)
        return _resolve_call_via_self(params, self_name) or _resolve_call_via_super(params) or _resolve_call_qualified(params)

    # --- Direct call: name(); ignore bare super() (super().__init__ is handled above). ---
    if isinstance(func, ast.Name):
        identifier_name = func.id
        if identifier_name == "super":
            return None
        target, is_ext, ext_lib = _resolve_name(identifier_name, context.mapping, context.index_fn)
        return CallgraphEdge(
            source_qname=source,
            target_qname=target,
            call_type="direct",
            is_external=is_ext,
            external_lib=ext_lib,
            line=line,
        )

    # --- Other forms (subscript, lambda, nested call, and so on). ---
    try:
        identifier_name = ast.unparse(func)
    except ValueError:
        return None

    if not _DOTTED_NAME_RE.match(identifier_name):
        logger.debug(
            "Ignored unresolvable call form: '%s' (source=%s, line=%d)",
            identifier_name,
            source,
            line,
        )
        return None

    target, is_ext, ext_lib = _resolve_name(identifier_name, context.mapping, context.index_fn)
    return CallgraphEdge(
        source_qname=source,
        target_qname=target,
        call_type="direct",
        is_external=is_ext,
        external_lib=ext_lib,
        line=line,
    )


def _collect_calls(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_record: FunctionRecord,
    context: _CallgraphContext,
) -> list[CallgraphEdge]:
    # @staticmethod has no self/cls. Force None so an ordinary parameter is not
    # treated as self by _resolve_call_via_self.
    self_name = _first_parameter_name(fn_node) if fn_record.method_kind is not MethodType.STATIC_METHOD else None
    source = fn_record.qualified_name
    edges: list[CallgraphEdge] = []

    # Do not enter nested FunctionDef/AsyncFunctionDef/ClassDef nodes so we stay
    # in the current function scope.
    stack: list[ast.AST] = list(ast.iter_child_nodes(fn_node))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            edge = _process_call(node, source, self_name, fn_record, context)
            if edge is not None:
                edges.append(edge)
        stack.extend(ast.iter_child_nodes(node))

    # FIX #3: sort by line before deduplication. LIFO traversal does not
    # guarantee that the first collected edge is on the lowest line; sorting
    # makes behavior deterministic and independent of visit order.
    edges.sort(key=lambda e: e.line)

    # Deduplicate by (source, target, call_type).
    seen: set[tuple[str, str, str]] = set()
    deduplicated_edges: list[CallgraphEdge] = []
    for e in edges:
        mapping_key = (e.source_qname, e.target_qname, e.call_type)
        if mapping_key not in seen:
            seen.add(mapping_key)
            deduplicated_edges.append(e)

    return deduplicated_edges


# ---------------------------------------------------------------------------
# Local pass - collect per module
# ---------------------------------------------------------------------------


def _build_ast_index(tree: ast.Module) -> _AstIndex:
    index: _AstIndex = {}
    stack: list[ast.AST] = list(ast.iter_child_nodes(tree))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            index[_AstKey(node.lineno, node.name)] = node
            # Stop; do not recurse into the body (closures are not tracked).
        else:
            stack.extend(ast.iter_child_nodes(node))
    return index


def _find_node_ast(
    ast_index: _AstIndex,
    line_start: int,
    name_simple: str,
    qualified_name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    node = ast_index.get(_AstKey(line_start, name_simple))
    if node is None:
        logger.debug(
            "AST node not found for '%s' (line %d, name '%s') - edges ignored.",
            qualified_name,
            line_start,
            name_simple,
        )
    return node


def _process_function(
    fn: FunctionRecord,
    context: _CallgraphContext,
    callgraph: dict[str, list[CallgraphEdge]],
) -> None:
    fn_node = _find_node_ast(context.ast_index, fn.line_start, name_simple(fn.qualified_name), fn.qualified_name)
    if fn_node is None:
        callgraph[fn.qualified_name] = []
        return
    edges = _collect_calls(fn_node, fn, context)
    callgraph[fn.qualified_name] = edges


def _local_pass(
    project_record: ProjectRecord,
    index_fn: dict[str, FunctionRecord],
    index_cls: dict[str, ClassRecord],
) -> dict[str, list[CallgraphEdge]]:
    callgraph: dict[str, list[CallgraphEdge]] = {}

    # Pre-pass: parse every file once, calculate exported names (needed for star
    # imports), and build origins (needed to follow re-exports). All modules must
    # be seen first. Index by file_path, not module_name, so each ModuleRecord is
    # paired with its own file AST (see _effective_modules for .py/.pyi twins).
    trees: dict[Path, ast.Module] = {}
    exported_names: dict[str, frozenset[str]] = {}
    origins: dict[str, dict[str, str]] = {}

    modules = _effective_modules(project_record.modules)

    for module in modules:
        outcome = parse_file_with_lines(module.file_path)
        if outcome is None:
            logger.warning(
                "Unable to reparse '%s' for callgraph - module ignored.",
                module.file_path,
            )
            for fn in iter_functions([module]):
                callgraph.setdefault(fn.qualified_name, [])
        else:
            tree, _ = outcome
            trees[module.file_path] = tree
            exported_names[module.module_name] = _module_exported_names(module, tree)
            origins[module.module_name] = _module_origins(module)

    exports = _ExportContext(
        exported_names=exported_names,
        origins=origins,
        # Symbols actually defined in the project - re-export stop condition.
        known_symbols=frozenset(index_fn) | frozenset(index_cls),
    )

    # Main pass: build the callgraph with resolved star imports.
    for module in modules:
        tree = trees.get(module.file_path)
        if tree is None:
            continue  # Already handled (unparseable file).

        mapping = _module_mapping(module, exports)
        ast_index = _build_ast_index(tree)
        context = _CallgraphContext(ast_index, mapping, index_fn, index_cls)

        for fn in iter_functions([module]):
            _process_function(fn, context, callgraph)

    return callgraph


# ---------------------------------------------------------------------------
# Global pass - unified DFS analysis
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CallgraphNodeAnalysis:

    depth: int
    is_recursive: bool


@dataclasses.dataclass(frozen=True)
class CallgraphAnalysis:

    nodes: dict[str, CallgraphNodeAnalysis]
    depth_exceeded_edges: set[tuple[str, str]]


@dataclasses.dataclass
class _DfsFrame:

    node: str
    children: list[str]
    next_child_index: int = 0
    max_child_depth: int = 0


@dataclasses.dataclass
class _DfsState:

    max_depth: int
    current_state: dict[str, int] = dataclasses.field(default_factory=dict)
    depths: dict[str, int] = dataclasses.field(default_factory=dict)
    recursive_nodes: set[str] = dataclasses.field(default_factory=set)
    depth_exceeded_edges: set[tuple[str, str]] = dataclasses.field(default_factory=set)
    stack: list[_DfsFrame] = dataclasses.field(default_factory=list)
    stack_positions: dict[str, int] = dataclasses.field(default_factory=dict)


def _process_dfs_postorder(state: _DfsState) -> None:
    frame = state.stack[-1]
    state.depths[frame.node] = min(frame.max_child_depth, state.max_depth)
    state.current_state[frame.node] = 2
    state.stack_positions.pop(frame.node, None)
    state.stack.pop()

    if state.stack:
        parent = state.stack[-1]
        parent.max_child_depth = max(parent.max_child_depth, state.depths[frame.node] + 1)
        if state.depths[frame.node] >= state.max_depth:
            state.depth_exceeded_edges.add((parent.node, frame.node))


def _process_dfs_child(
    child: str,
    child_state: int,
    frame: _DfsFrame,
    state: _DfsState,
    local_graph: dict[str, list[str]],
) -> None:
    if child_state == 0:
        state.current_state[child] = 1
        state.stack_positions[child] = len(state.stack)
        state.stack.append(_DfsFrame(node=child, children=local_graph[child]))
    elif child_state == 1:
        for frame_in_cycle in state.stack[state.stack_positions[child] :]:
            state.recursive_nodes.add(frame_in_cycle.node)
    else:
        frame.max_child_depth = max(frame.max_child_depth, state.depths[child] + 1)
        if state.depths[child] >= state.max_depth:
            state.depth_exceeded_edges.add((frame.node, child))


def _analyze_callgraph(
    callgraph: dict[str, list[CallgraphEdge]],
    index_fn: dict[str, FunctionRecord],
    max_depth: int,
) -> CallgraphAnalysis:
    local_graph: dict[str, list[str]] = {
        source: [e.target_qname for e in edges if not e.is_external and e.target_qname in index_fn]
        for source, edges in callgraph.items()
    }
    for qname in index_fn:
        local_graph.setdefault(qname, [])

    state = _DfsState(max_depth=max_depth)

    for start in index_fn:
        if state.current_state.get(start, 0) != 0:
            continue

        state.current_state[start] = 1
        state.stack_positions[start] = 0
        state.stack.append(_DfsFrame(node=start, children=local_graph[start]))

        while state.stack:
            frame = state.stack[-1]

            if frame.next_child_index >= len(frame.children):
                _process_dfs_postorder(state)
                continue

            child = frame.children[frame.next_child_index]
            frame.next_child_index += 1
            _process_dfs_child(child, state.current_state.get(child, 0), frame, state, local_graph)

    nodes = {
        qname: CallgraphNodeAnalysis(
            depth=state.depths.get(qname, 0),
            is_recursive=(qname in state.recursive_nodes),
        )
        for qname in index_fn
    }
    return CallgraphAnalysis(nodes=nodes, depth_exceeded_edges=state.depth_exceeded_edges)


def _apply_callgraph_analysis(
    callgraph: dict[str, list[CallgraphEdge]],
    index_fn: dict[str, FunctionRecord],
    analysis: CallgraphAnalysis,
) -> None:
    for qname, fn in index_fn.items():
        node = analysis.nodes[qname]
        edges = callgraph.get(qname, [])
        new_edges = [
            dataclasses.replace(edge, depth_exceeded=True)
            if (not edge.is_external and (qname, edge.target_qname) in analysis.depth_exceeded_edges)
            else edge
            for edge in edges
        ]
        callgraph[qname] = new_edges
        fn.callgraph = new_edges
        fn.callgraph_depth = node.depth
        fn.is_recursive = node.is_recursive
        fn.callgraph_confidence = Confidence.EXPLICIT if new_edges else Confidence.INFERRED_LOW


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_callgraph(
    project_record: ProjectRecord,
    max_depth: int = _CALLGRAPH_MAX_DEPTH,
) -> dict[str, list[CallgraphEdge]]:
    index_fn = _index_functions(project_record)
    index_cls = _index_classes(project_record)
    callgraph = _local_pass(project_record, index_fn, index_cls)
    analysis = _analyze_callgraph(callgraph, index_fn, max_depth)
    _apply_callgraph_analysis(callgraph, index_fn, analysis)
    return callgraph
