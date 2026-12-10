# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'AST analysis - parse and extract function and class identities.\n\nUse only the standard ``ast`` module (DEC-001). Log and ignore parsing errors\n(DEC-T03).'

from __future__ import annotations

import ast
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from docmethis_extract_python.static_extraction.ast_inheritance import (
    DEFAULT_MIXIN_MAX_METHODS,
    extract_class_attributes,
    extract_instance_attributes,
    prepare_class_hierarchy,
)
from docmethis_extract_python.static_extraction.ast_metrics import compute_complexity, detect_io
from docmethis_extract_python.static_extraction.ast_parser import parse_file_with_lines
from docmethis_extract_python.static_extraction.ast_properties import extract_observable_properties
from docmethis_extract_python.static_extraction.attribute_inventory import (
    _DYNAMIC_NAMESPACES,
    infer_attribute_inventory,
    infer_class_bindings,
)
from docmethis_extract_python.static_extraction.exceptions_ast import exception_type_bindings, extract_exceptions
from docmethis_extract_python.static_extraction.models import (
    MISSING_VALUE,
    SPECIAL_VALUE,
    ClassRecord,
    Confidence,
    Decorator,
    FunctionRecord,
    ImportRecord,
    MethodType,
    ModuleRecord,
    NormalReturnStatus,
    Parameter,
    ParameterType,
    PropertyAccessor,
    Provenance,
    ResolvedTypes,
    ReturnValueStatus,
    Signature,
    TypeInfo,
    Visibility,
    name_simple,
)
from docmethis_extract_python.static_extraction.normal_return import infer_normal_return_status, infer_return_value_status
from docmethis_extract_python.static_extraction.scopes import scope_bindings, walk_scope
from docmethis_extract_python.static_extraction.source_code_extraction import (
    build_class_skeleton,
    build_module_skeleton,
    extract_source_function,
)
from docmethis_extract_python.static_extraction.traversal import effective_visibility
from docmethis_extract_python.static_extraction.type_normalization import normalize_type
from docmethis_extract_python.static_extraction.type_resolution import CacheStubs, enrich_resolved_types

logger = logging.getLogger(__name__)

_KNOWN_DECORATORS: frozenset[str] = frozenset(
    {
        "classmethod",
        "staticmethod",
        "property",
        "abstractmethod",
    }
)

# Implicit parameters excluded from ResolvedTypes (not useful to Module 2 docs).
_IMPLICIT_PARAMETERS: frozenset[str] = frozenset({"self", "cls"})


def _format_default_value(default: ast.expr | None) -> str:
    'Return the string representation of a parameter\'s default value.\n\n- Missing AST default: ``MISSING_VALUE``\n- Simple constant: literal representation, including an explicit ``"None"``\n- Complex expression: ``SPECIAL_VALUE``; a default is present even though its value is opaque\n\nParameters\n----------'
    if default is None:
        return MISSING_VALUE
    if isinstance(default, ast.Constant):
        return ast.unparse(default)
    return SPECIAL_VALUE


def _extract_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Parameter]:
    'Extract function parameters from its AST node.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node of the function definition from which to extract parameters.'
    args = node.args
    params: list[Parameter] = []

    # Positional-only and positional-or-keyword share right-aligned args.defaults.
    all_posargs = args.posonlyargs + args.args
    pos_default_offset = len(all_posargs) - len(args.defaults)

    for i, arg in enumerate(args.posonlyargs):
        default_idx = i - pos_default_offset
        default = args.defaults[default_idx] if default_idx >= 0 else None
        params.append(
            Parameter(
                name=arg.arg,
                annotation_raw=ast.unparse(arg.annotation) if arg.annotation else MISSING_VALUE,
                default_value=_format_default_value(default),
                kind=ParameterType.POSITIONAL_ONLY,
                line_start=arg.lineno,
            )
        )

    for i, arg in enumerate(args.args):
        default_idx = len(args.posonlyargs) + i - pos_default_offset
        default = args.defaults[default_idx] if default_idx >= 0 else None
        params.append(
            Parameter(
                name=arg.arg,
                annotation_raw=ast.unparse(arg.annotation) if arg.annotation else MISSING_VALUE,
                default_value=_format_default_value(default),
                kind=ParameterType.POSITIONAL_OR_KEYWORD,
                line_start=arg.lineno,
            )
        )

    if args.vararg:
        params.append(
            Parameter(
                name=args.vararg.arg,
                annotation_raw=ast.unparse(args.vararg.annotation) if args.vararg.annotation else MISSING_VALUE,
                default_value=MISSING_VALUE,
                kind=ParameterType.VAR_POSITIONAL,
                line_start=args.vararg.lineno,
            )
        )

    for arg, kw_default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(
            Parameter(
                name=arg.arg,
                annotation_raw=ast.unparse(arg.annotation) if arg.annotation else MISSING_VALUE,
                default_value=_format_default_value(kw_default),
                kind=ParameterType.KEYWORD_ONLY,
                line_start=arg.lineno,
            )
        )

    if args.kwarg:
        params.append(
            Parameter(
                name=args.kwarg.arg,
                annotation_raw=ast.unparse(args.kwarg.annotation) if args.kwarg.annotation else MISSING_VALUE,
                default_value=MISSING_VALUE,
                kind=ParameterType.VAR_KEYWORD,
                line_start=args.kwarg.lineno,
            )
        )

    return params


def _extract_decorators(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Decorator]:
    'Extract function decorators from its AST node.\n\nParameters\n----------\n\nReturns\n-------\nlist[Decorator]\n    A list of Decorator objects representing each decorator extracted from the function or async function AST node, in source\n    order.'
    return [
        Decorator(
            full_decorator=ast.unparse(dec),
            is_known=_extract_decorator_name(dec) in _KNOWN_DECORATORS,
        )
        for dec in node.decorator_list
    ]


def _build_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Signature:
    'Build the declared function Signature, retaining receiver parameters and parameter kinds.\n\nParameters\n----------'
    return Signature(
        parameters=_extract_parameters(node),
        return_annotation=ast.unparse(node.returns) if node.returns else MISSING_VALUE,
        decorators=_extract_decorators(node),
    )


def _imports_from_import_node(node: ast.Import, *, conditional: bool, type_checking_only: bool) -> list[ImportRecord]:
    'Build ImportRecords from an ast.Import node.\n\nParameters\n----------\n\nnode : ast.Import\n    The ast.Import node from which to extract import records.'
    return [
        ImportRecord(
            module=alias.name,
            name=None,
            alias=alias.asname,
            conditional=conditional,
            type_checking_only=type_checking_only,
        )
        for alias in node.names
    ]


def _imports_from_import_from_node(node: ast.ImportFrom, *, conditional: bool, type_checking_only: bool) -> list[ImportRecord]:
    'Build ImportRecords from an ast.ImportFrom node.\n\nParameters\n----------\n\nnode : ast.ImportFrom\n    The ast.ImportFrom node representing the import-from statement to convert into ImportRecord objects.\n\nconditional : bool\n    Whether the import represented by the node is conditional; this value is propagated to each generated ImportRecord.'
    module = "." * (node.level or 0) + (node.module or "")
    return [
        ImportRecord(
            module=module,
            name=alias.name,
            alias=alias.asname,
            conditional=conditional,
            type_checking_only=type_checking_only,
        )
        for alias in node.names
    ]


def _imports_from_statements(stmts: list[ast.stmt], *, conditional: bool, type_checking_only: bool) -> list[ImportRecord]:
    'Extract ImportRecords from statements with the given markers.\n\nParameters\n----------\n\nstmts : list[ast.stmt]\n    The list of AST statement nodes to process. Each statement is inspected to determine whether it is an import statement\n    (ast.Import or ast.ImportFrom), and any such statements are used to generate ImportRecords.\n\ntype_checking_only : bool\n    Flag indicating whether the imports should be recorded as type-checking-only, used to mark each extracted ImportRecord\n    accordingly.'
    result: list[ImportRecord] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            result.extend(_imports_from_import_node(stmt, conditional=conditional, type_checking_only=type_checking_only))
        elif isinstance(stmt, ast.ImportFrom):
            result.extend(_imports_from_import_from_node(stmt, conditional=conditional, type_checking_only=type_checking_only))
    return result


def _is_try_import_error(node: ast.Try) -> bool:
    'Return True when a try block catches ImportError or ModuleNotFoundError.\n\nParameters\n----------'
    return any(
        handler.type is not None
        and (
            (isinstance(handler.type, ast.Name) and handler.type.id in {"ImportError", "ModuleNotFoundError"})
            or (isinstance(handler.type, ast.Attribute) and handler.type.attr in {"ImportError", "ModuleNotFoundError"})
        )
        for handler in node.handlers
    )


def _is_type_checking_if(node: ast.If) -> bool:
    'Return True when an if tests TYPE_CHECKING (simple or typing.TYPE_CHECKING).\n\nParameters\n----------'
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _extract_module_imports(tree: ast.Module) -> tuple[list[ImportRecord], bool]:
    'Extract top-level imports with conditional markers.\n\nHandle:\n\n- direct imports\n- ``try/except ImportError`` -> ``conditional=True``\n- ``if TYPE_CHECKING`` -> ``type_checking_only=True``\n- ``from __future__ import annotations`` -> ``future_annotations=True``\n\nReturn ``(imports, future_annotations)``.\n\nParameters\n----------\n\ntree : ast.Module\n    The AST module node representing the parsed source code whose top-level import statements are extracted and analyzed.\n\nReturns\n-------\ntuple[list[ImportRecord], bool]\n    Returns a tuple whose first element is a list of ImportRecord objects representing the top-level imports extracted from\n    the module, and whose second element is a boolean flag that is True when the module includes a future annotations import\n    and False otherwise.'
    imports: list[ImportRecord] = []
    future_annotations = False

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(_imports_from_import_node(node, conditional=False, type_checking_only=False))

        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__" and any(a.name == "annotations" for a in node.names):
                future_annotations = True
            imports.extend(_imports_from_import_from_node(node, conditional=False, type_checking_only=False))

        elif isinstance(node, ast.Try) and _is_try_import_error(node):
            imports.extend(_imports_from_statements(node.body, conditional=True, type_checking_only=False))

        elif isinstance(node, ast.If) and _is_type_checking_if(node):
            imports.extend(_imports_from_statements(node.body, conditional=False, type_checking_only=True))

    return imports, future_annotations


def _compute_type_confidence(types: ResolvedTypes | None) -> Confidence:
    'Return the overall confidence of resolved types.\n\nThe overall confidence is the lowest confidence among all resolved types. Return ``ABSENT`` when no type was resolved (empty\ndict and missing return).\n\nParameters\n----------\n\ntypes : ResolvedTypes | None\n    The resolved type information to compute confidence from, containing parameter types and an optional return type; pass\n    None when no type information is available.'
    if types is None:
        return Confidence.ABSENT
    confidences = [ti.confidence for ti in types.parameters.values()]
    if types.return_type is not None:
        confidences.append(types.return_type.confidence)
    if not confidences:
        return Confidence.ABSENT
    if any(c == Confidence.INFERRED_LOW for c in confidences):
        return Confidence.INFERRED_LOW
    if any(c == Confidence.INFERRED_HIGH for c in confidences):
        return Confidence.INFERRED_HIGH
    return Confidence.EXPLICIT


def _build_resolved_types(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ResolvedTypes | None:
    "Build ResolvedTypes from a function's explicit annotations.\n\nPhase 1 (iteration 2): explicit annotations only, normalized to PEP 585/604. Exclude implicit parameters (``self``, ``cls``).\nReturn ``None`` when no annotation is present.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    AST node representing the function or async function definition whose explicit annotations are used to build resolved\n    types."
    params = _extract_parameters(node)

    parameters: dict[str, TypeInfo] = {}
    for p in params:
        if p.name in _IMPLICIT_PARAMETERS:
            continue
        if p.annotation_raw != MISSING_VALUE:
            parameters[p.name] = TypeInfo(
                type_str=normalize_type(p.annotation_raw),
                confidence=Confidence.EXPLICIT,
                provenance=Provenance.ANNOTATION,
                raw=p.annotation_raw,
            )

    return_: TypeInfo | None = None
    return_raw = ast.unparse(node.returns) if node.returns else MISSING_VALUE
    if return_raw != MISSING_VALUE:
        return_ = TypeInfo(
            type_str=normalize_type(return_raw),
            confidence=Confidence.EXPLICIT,
            provenance=Provenance.ANNOTATION,
            raw=return_raw,
        )

    if not parameters and return_ is None:
        return None

    return ResolvedTypes(parameters=parameters, return_type=return_)


def extract_module_record(  # noqa: PLR0913
    source_path: Path,
    module_name: str,
    *,
    is_stub: bool,
    is_test: bool,
    file_hash: str,
    mixin_max_methods: int = DEFAULT_MIXIN_MAX_METHODS,
) -> ModuleRecord | None:
    "Extract a ModuleRecord from a Python file.\n\nReturn ``None`` when the file cannot be parsed. Progressive fields keep their default values.\n\nParameters\n----------\n\nmodule_name : str\n    The fully qualified name of the module being extracted, used to populate the ModuleRecord and determine visibility.\n\nis_stub : bool\n    Indicates whether the source file is a stub file, typically with a .pyi extension.\n\nfile_hash : str\n    Hash of the file's contents used to uniquely identify the module version."
    outcome = parse_file_with_lines(source_path)
    if outcome is None:
        return None
    tree, lines = outcome

    visitor = ExtractionVisitor(source_path, module_name, lines, mixin_max_methods=mixin_max_methods)
    visitor.visit(tree)
    visitor.finalize()
    imports, future_annotations = _extract_module_imports(tree)

    source_module = build_module_skeleton(
        visitor.top_level_function_nodes,
        visitor.top_level_class_nodes,
        lines,
    )

    record = ModuleRecord(
        file_path=source_path.resolve(),
        module_name=module_name,
        functions=visitor.function_records,
        classes=visitor.classes,
        is_stub=is_stub,
        is_test=is_test,
        line_start=1,
        line_end=len(lines),
        visibility=_determine_module_visibility(module_name),
        existing_docstring=ast.get_docstring(tree),
        docstring_line_start=_extract_docstring_line(tree),
        imports=imports,
        future_annotations=future_annotations,
        source_code=source_module,
        file_hash=file_hash,
    )
    if is_stub or visitor.has_dynamic_namespace:
        for function in [*record.functions, *(method for class_ in record.classes for method in class_.methods)]:
            function.return_value_status = ReturnValueStatus.UNKNOWN
            function.normal_return_status = NormalReturnStatus.UNKNOWN
            for exception in function.exceptions or ():
                exception.exception_type_resolved = False
        for class_ in record.classes:
            class_.attribute_inventory = None
            class_.class_bindings = None
    return record


class ExtractionVisitor(ast.NodeVisitor):
    'AST visitor that extracts functions and classes from a module.\n\nMaintain context stacks to compute qualified names\n(for example, ``OuterClass.InnerClass.method``).\n\nParameters\n----------\n\nsource_path : Path\n    Path to the source file that the visitor will analyze.\n\nmixin_max_methods : int\n    Maximum number of methods a class may define for it to still be treated as a mixin during extraction.'

    def __init__(
        self,
        source_path: Path,
        module_name: str,
        lines: list[str] | None = None,
        mixin_max_methods: int = DEFAULT_MIXIN_MAX_METHODS,
    ) -> None:
        'Initialize the visitor with the file path, module name, and source lines.\n\nParameters\n----------\n\nsource_path : Path\n    Path to the source file that the visitor will analyze.\n\nmodule_name : str\n    Name of the module being analyzed, used to associate extracted records with their originating module.\n\nlines : list[str] | None = None\n    Optional list of source code lines to associate with the visitor. When omitted or None, an empty list is used.\n\nmixin_max_methods : int\n    Maximum number of methods a class may define for it to still be treated as a mixin during extraction.'
        self.source_path = source_path
        self.module_name = module_name
        self._lines: list[str] = lines or []
        self._mixin_max_methods = mixin_max_methods
        self.function_records: list[FunctionRecord] = []
        self.classes: list[ClassRecord] = []
        self._class_stack: list[ClassRecord] = []
        self._module_bound_names: set[str] = set()
        self._exception_types: dict[str, str] = {}
        self._future_annotations = False
        self.has_dynamic_namespace = False
        self._cache_stubs: CacheStubs = CacheStubs()
        # Top-level AST nodes used by build_module_skeleton.
        self.top_level_function_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.top_level_class_nodes: list[ast.ClassDef] = []
        # it.10: @overload nodes waiting to be attached to an implementation.
        # One buffer stack entry is kept per scope (module, then nested classes),
        # so orphan overloads are finalized while their scope is active.
        self._overload_stack: list[dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]] = [{}]

    def visit_Module(self, node: ast.Module) -> None:
        'Track module bindings without treating function locals as global decorator aliases.\n\nParameters\n----------\n\nnode : ast.Module\n    Module tree supplying bindings, annotation policy and definition-time namespace effects.'
        self._exception_types = exception_type_bindings(node)
        _, self._future_annotations = _extract_module_imports(node)
        self._module_bound_names = set(scope_bindings(node.body, include_annotations=not self._future_annotations))
        if "*" in self._module_bound_names:
            self._module_bound_names.update(("property", "classmethod", "staticmethod"))
        for child in walk_scope(node.body, include_annotations=not self._future_annotations):
            if isinstance(child, ast.Name) and child.id in _DYNAMIC_NAMESPACES:
                self.has_dynamic_namespace = True
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        'Visit a synchronous function definition.\n\nParameters\n----------\n\nnode : ast.FunctionDef\n    The AST node representing the synchronous function definition to visit.'
        self._process_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        'Visit an asynchronous function definition.\n\nParameters\n----------\n\nnode : ast.AsyncFunctionDef\n    The AST node representing the asynchronous function definition to visit.'
        self._process_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        'Visit a class definition.\n\nParameters\n----------'
        qualified_name = self._global_qualified_name(node.name)
        is_top_level = not self._class_stack
        if any(
            isinstance(child, ast.Name) and child.id in {"globals", "exec", "eval"}
            for child in walk_scope(node.body, include_annotations=not self._future_annotations)
        ):
            self.has_dynamic_namespace = True

        record = ClassRecord(
            qualified_name=qualified_name,
            file_path=self.source_path.resolve(),
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno,
            col_start=node.col_offset,
            col_end=node.end_col_offset,
            visibility=self._composed_class_visibility(node.name),
            parent_module=self.module_name,
            existing_docstring=ast.get_docstring(node),
            docstring_line_start=_extract_docstring_line(node),
            source_code=build_class_skeleton(node, self._lines) if self._lines else None,
            hierarchy=prepare_class_hierarchy(node, mixin_max_methods=self._mixin_max_methods),
            class_attributes=extract_class_attributes(node),
            instance_attributes=extract_instance_attributes(node),
            class_bindings=infer_class_bindings(node, future_annotations=self._future_annotations),
        )
        record.attribute_inventory = infer_attribute_inventory(
            node, record, module_bound_names=self._module_bound_names, future_annotations=self._future_annotations
        )

        self._class_stack.append(record)
        self._overload_stack.append({})
        previous_exception_types = self._exception_types
        type_parameters = {parameter.name for parameter in node.type_params}
        self._exception_types = {
            name: canonical for name, canonical in self._exception_types.items() if name.split(".")[0] not in type_parameters
        }
        self.generic_visit(node)
        self._exception_types = previous_exception_types
        self._finalize_overloads()
        self._overload_stack.pop()
        self._class_stack.pop()

        if is_top_level:
            self.top_level_class_nodes.append(node)
        self.classes.append(record)

    def _process_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        overloads: list[ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
    ) -> None:
        'Process a function definition (sync or async).\n\n``overloads`` is provided only by :meth:`_finalize_overloads`, which promotes an\norphan overload to a ``FunctionRecord``. The ``@overload`` short circuit is then bypassed and the existing signatures are\ninjected as-is.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing the function definition to process, either a synchronous function (ast.FunctionDef) or an\n    asynchronous function (ast.AsyncFunctionDef).'
        qualified_name = self._global_qualified_name(node.name)

        # Accumulate @overload definitions without creating a FunctionRecord (DEC-023).
        if overloads is None and _is_overload(node):
            self._overload_stack[-1].setdefault(qualified_name, []).append(node)
            return

        in_class = len(self._class_stack) > 0
        parent_class = self._class_stack[-1].qualified_name if in_class else None

        base_types = _build_resolved_types(node)
        parent_classes = [name_simple(class_.qualified_name) for class_ in self._class_stack]
        resolved_types = enrich_resolved_types(
            base_types, node, self.source_path, self.module_name, parent_classes, cache=self._cache_stubs
        )

        exceptions, except_blocks = extract_exceptions(node, known_exception_types=self._exception_types)
        properties = extract_observable_properties(node)

        record = FunctionRecord(
            qualified_name=qualified_name,
            file_path=self.source_path.resolve(),
            line_start=node.lineno,
            line_end=node.end_lineno or node.lineno,
            col_start=node.col_offset,
            col_end=node.end_col_offset,
            method_kind=_determine_method_type(node, in_class=in_class),
            is_async=isinstance(node, ast.AsyncFunctionDef),
            visibility=self._composed_class_visibility(node.name),
            parent_class=parent_class,
            parent_module=self.module_name,
            existing_docstring=ast.get_docstring(node),
            docstring_line_start=_extract_docstring_line(node),
            signature=_build_signature(node),
            signature_confidence=Confidence.EXPLICIT,
            types=resolved_types,
            types_confidence=_compute_type_confidence(resolved_types),
            complexity=compute_complexity(node),
            complexity_confidence=Confidence.EXPLICIT,
            io_effects=detect_io(node),
            io_effects_confidence=Confidence.EXPLICIT,
            source_code=extract_source_function(node, self._lines) if self._lines else None,
            normal_return_status=(NormalReturnStatus.UNKNOWN if overloads is not None else infer_normal_return_status(node)),
            return_value_status=(ReturnValueStatus.UNKNOWN if overloads is not None else infer_return_value_status(node)),
            exceptions=exceptions,
            exceptions_confidence=Confidence.EXPLICIT,
            except_blocks=except_blocks,
            observable_properties=properties,
            observable_properties_confidence=Confidence.EXPLICIT if properties else Confidence.ABSENT,
            property_accessor=_determine_property_accessor(node),
        )

        if overloads is None:
            overloads = self._overload_stack[-1].pop(qualified_name, [])

        if overloads:
            record.has_overloads = True
            record.overload_signatures = [_build_signature(overload) for overload in overloads]

        if in_class and self._class_stack:
            self._class_stack[-1].methods.append(record)
        else:
            self.top_level_function_nodes.append(node)
            self.function_records.append(record)

    def _finalize_overloads(self) -> None:
        'Consume overloads in the current scope that no implementation claimed.\n\nThis covers a ``.pyi`` or overload-only module, where no implementation\nempties the buffer, and overloads declared **after** an implementation.\nPer it.10 (phase 1), attach signatures to the last ``FunctionRecord`` with\nthe same name. If none exists, promote the last overload to a\n``FunctionRecord`` so the function is not lost.'
        buffer = self._overload_stack[-1]
        remaining = list(buffer.items())
        buffer.clear()

        for qualified_name, nodes in remaining:
            existing = self._last_record(qualified_name)
            if existing is None:
                self._process_function(nodes[-1], overloads=nodes)
                continue
            existing.has_overloads = True
            existing.overload_signatures.extend(_build_signature(node) for node in nodes)

    def _last_record(self, qualified_name: str) -> FunctionRecord | None:
        'Return the last FunctionRecord produced in the current scope for this name.\n\nParameters\n----------\n\nReturns\n-------\nFunctionRecord | None\n    The last FunctionRecord in the current scope whose qualified_name matches the given qualified_name, or None if no\n    matching record exists.'
        records = self._class_stack[-1].methods if self._class_stack else self.function_records
        for record in reversed(records):
            if record.qualified_name == qualified_name:
                return record
        return None

    def finalize(self) -> None:
        'Finalize extraction; call after ``visit()`` on the module tree.\n\nEmpty the module-level overload buffer. Class buffers are emptied when\nleaving each ``visit_ClassDef``.'
        self._finalize_overloads()

    def _composed_class_visibility(self, identifier_name: str) -> Visibility:
        "Return a class's visibility combined with nested-container visibility.\n\nM1 flattens nested classes into separate records: a public ``Inner`` class\ninside private ``__Outer`` is private.\n\nParameters\n----------\n\nidentifier_name : str\n    The class identifier whose composed visibility should be computed.\n\nReturns\n-------\nVisibility\n    Return the effective visibility of a class after combining its own name-based visibility with the visibility of its\n    innermost enclosing class, if any. Nested classes are flattened by M1, so a public inner class inside a private outer\n    class is considered private."
        symbol_visibility = _determine_visibility(identifier_name)
        if not self._class_stack:
            return symbol_visibility
        return effective_visibility(self._class_stack[-1].visibility, symbol_visibility)

    def _global_qualified_name(self, identifier_name: str) -> str:
        'Return the global qualified name including the module prefix (DEC-022).\n\nFormat: ``{qualified_module}.{local_qualname}``, for example,\n``"docmethis.orchestrateur.cli.main"``. Methods use their class\'s already globally qualified name as prefix.\n\nParameters\n----------\n\nidentifier_name : str\n    The local identifier name to be prefixed with the module or class qualified name to form the global qualified name.\n\nReturns\n-------\nstr\n    The fully qualified global name for the given identifier, consisting of the module prefix (or the current class\'s\n    globally qualified name when inside a class) followed by the identifier name.'
        if not self._class_stack:
            return f"{self.module_name}.{identifier_name}"
        return f"{self._class_stack[-1].qualified_name}.{identifier_name}"


def _determine_visibility(identifier_name: str) -> Visibility:
    "Determine visibility from a name's prefix.\n\nParameters\n----------\n\nidentifier_name : str\n    The identifier name whose prefix determines the visibility classification."
    if identifier_name.startswith("__") and identifier_name.endswith("__"):
        # Dunder names (__init__, __str__, etc.) are public.
        return Visibility.PUBLIC

    if identifier_name.startswith("__"):
        return Visibility.PRIVATE

    if identifier_name.startswith("_"):
        return Visibility.PROTECTED

    return Visibility.PUBLIC


def _determine_module_visibility(module_name: str) -> Visibility:
    "Determine module visibility from its qualified segments.\n\nParameters\n----------\n\nReturns\n-------\nVisibility\n    Returns the module's visibility: Visibility.PUBLIC when every non-__init__ segment of the module name lacks a leading\n    underscore, and Visibility.PROTECTED otherwise."
    for segment in module_name.split("."):
        if segment != "__init__" and segment.startswith("_"):
            return Visibility.PROTECTED

    return Visibility.PUBLIC


def _extract_docstring_line(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> int | None:
    "Return the actual starting line of a documentable node's docstring.\n\nParameters\n----------\n\nnode : ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef\n    The AST node representing a module, class, function definition, or async function definition whose docstring starting line\n    should be extracted."
    if not node.body:
        return None

    first_statement = node.body[0]
    if not isinstance(first_statement, ast.Expr):
        return None

    if ast.get_docstring(node) is not None:
        return first_statement.lineno

    return None


def _determine_method_type(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    in_class: bool,
) -> MethodType:
    'Determine method type from decorators and context.\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    The function definition node (either ast.FunctionDef or ast.AsyncFunctionDef) to inspect for decorators and determine its\n    method type.\n\nin_class : bool\n    Whether the function node is defined within a class body.\n\nReturns\n-------\nMethodType\n    Returns a MethodType value that classifies the given function definition as a plain function, class method, static method,\n    property, or instance method based on its decorators and whether it is defined inside a class.'
    if not in_class:
        return MethodType.FUNCTION

    if _determine_property_accessor(node) is not None:
        return MethodType.PROPERTY

    for decorator in node.decorator_list:
        decorator_name = _extract_decorator_name(decorator)
        if decorator_name == "classmethod":
            return MethodType.CLASS_METHOD

        if decorator_name == "staticmethod":
            return MethodType.STATIC_METHOD

        if decorator_name == "property":
            return MethodType.PROPERTY

    return MethodType.INSTANCE_METHOD


def _determine_property_accessor(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> PropertyAccessor | None:
    'Return the property accessor role declared by a function decorator.'
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "property":
            return PropertyAccessor.GETTER
        if isinstance(decorator, ast.Attribute) and decorator.attr == "setter":
            return PropertyAccessor.SETTER
    return None


def _extract_decorator_name(node: ast.expr) -> str:
    'Extract the simple name of an AST decorator.\n\nParameters\n----------\n\nReturns\n-------\nstr\n    Returns the simple name extracted from the AST decorator node: the identifier for a Name node, the attribute name for an\n    Attribute node, the recursively extracted function name for a Call node, or an empty string for any other node type.'
    if isinstance(node, ast.Name):
        return node.id

    if isinstance(node, ast.Attribute):
        return node.attr

    if isinstance(node, ast.Call):
        return _extract_decorator_name(node.func)

    return ""


def _is_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    'Return whether the function has the ``@overload`` decorator (DEC-023).\n\nParameters\n----------\n\nnode : ast.FunctionDef | ast.AsyncFunctionDef\n    AST function definition to inspect for the presence of an @overload decorator.\n\nReturns\n-------\nbool\n    Return whether the function has the @overload decorator (DEC-023).'
    return any(_extract_decorator_name(dec) == "overload" for dec in node.decorator_list)
