# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Data models for static extraction - the contract between Modules 1 and 2.\n\nDefines shared enums (Confidence, Provenance) and dataclasses\n(FunctionRecord, ClassRecord, ModuleRecord, ProjectRecord) enriched by each\niteration.'

from __future__ import annotations

import enum
import json
from dataclasses import asdict, dataclass, field
from keyword import iskeyword
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------------------
# Sentinels - missing or non-trivial values in string fields
# ---------------------------------------------------------------------------

MISSING_VALUE: str = "<absent>"  # missing annotation, return, or default
SPECIAL_VALUE: str = "<special>"  # non-trivial default value (call, expression)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def name_simple(qualified_name: str) -> str:
    "Return the last part of a qualified name (for example, 'a.b.foo' -> 'foo').\n\nParameters\n----------\n\nqualified_name : str\n    The qualified name from which to extract the last part as the simple name."
    return qualified_name.rsplit(".", maxsplit=1)[-1]


# ---------------------------------------------------------------------------
# Shared enums
# ---------------------------------------------------------------------------


class Confidence(enum.Enum):
    'Confidence level of extracted data.'

    EXPLICIT = "explicit"
    INFERRED_HIGH = "inferred_high"
    INFERRED_LOW = "inferred_low"
    ABSENT = "absent"


class NormalReturnStatus(enum.StrEnum):
    'Conservative AST finding about whether a function can return normally.'

    POSSIBLE = "possible"
    PROVEN_ABSENT = "proven_absent"
    UNKNOWN = "unknown"


class ReturnValueStatus(enum.StrEnum):
    'Conservative finding about production of a value other than None.'

    POSSIBLE = "possible"
    PROVEN_ABSENT = "proven_absent"
    UNKNOWN = "unknown"


class Provenance(enum.Enum):
    'Source of extracted data.'

    ANNOTATION = "annotation"
    STUB = "stub"
    LOCAL_INFERENCE = "local_inference"
    TEST = "test"
    TRACE = "trace"
    FUZZING = "fuzzing"
    CALLGRAPH_PROPAGATION = "callgraph_propagation"  # it.8: exception propagated through callgraph


class MethodType(enum.Enum):
    'Function or method type.'

    FUNCTION = "function"
    INSTANCE_METHOD = "instance_method"
    CLASS_METHOD = "classmethod"
    STATIC_METHOD = "staticmethod"
    PROPERTY = "property"


class PropertyAccessor(enum.Enum):
    'Accessor role for a property function.'

    GETTER = "getter"
    SETTER = "setter"


def implicit_receiver_exclusion_reason(*, parameter_name: str, method_kind: MethodType) -> str | None:
    "Return the documentation exclusion reason for an implicit receiver.\n\nParameters\n----------\n\nparameter_name : str\n    The name of the implicit receiver parameter to check, such as 'self' or 'cls'.\n\nmethod_kind : MethodType\n    The kind of method being evaluated, used to determine whether a parameter should be treated as an implicit receiver based\n    on its name."
    if method_kind is MethodType.INSTANCE_METHOD and parameter_name == "self":
        return "implicit_instance_receiver"

    if method_kind is MethodType.PROPERTY and parameter_name == "self":
        return "implicit_property_receiver"

    if method_kind is MethodType.CLASS_METHOD and parameter_name == "cls":
        return "implicit_class_receiver"

    return None


class Visibility(enum.Enum):
    'Visibility of a Python symbol.'

    PUBLIC = "public"
    PROTECTED = "protected"
    PRIVATE = "private"


class ParameterType(enum.Enum):
    'Parameter kind in a function signature.'

    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    KEYWORD_ONLY = "keyword_only"
    VAR_POSITIONAL = "var_positional"
    VAR_KEYWORD = "var_keyword"


class MethodOrigin(enum.Enum):
    'Method origin relative to the class hierarchy (iteration 8).\n\n- NEW: absent from all MRO parents\n- OVERRIDDEN: redefines a method inherited from a parent\n- INHERITED: provided by a parent and not redefined in this class'

    NEW = "new"
    OVERRIDDEN = "overridden"
    INHERITED = "inherited"


# ---------------------------------------------------------------------------
# Dataclasses - domain types for progressive fields
# ---------------------------------------------------------------------------


@dataclass
class Parameter:
    'Function or method parameter.'

    name: str
    annotation_raw: str  # MISSING_VALUE when unannotated
    default_value: str  # MISSING_VALUE, SPECIAL_VALUE, or a literal (for example, "42", "None")
    kind: ParameterType
    line_start: int | None = None

    def __post_init__(self) -> None:
        'Normalize the `kind` field to the ParameterType enum.'
        if isinstance(self.kind, str):
            self.kind = ParameterType(self.kind)


@dataclass
class Decorator:
    'Decorator applied to a function or method.'

    full_decorator: str  # ex: "functools.lru_cache(maxsize=128)"
    is_known: bool  # True for property/staticmethod/classmethod/abstractmethod


@dataclass
class Signature:
    'Signature extracted from a function or method (iteration 1).'

    parameters: list[Parameter]
    return_annotation: str  # MISSING_VALUE when unannotated
    decorators: list[Decorator]


@dataclass
class Complexity:
    'Function complexity metrics (iteration 3).'

    loc: int  # Lines of code excluding the docstring
    cyclomatic: int  # McCabe cyclomatic complexity (base = 1)
    branches: int  # Explicit branches: +1 per if/elif, terminal else, and match_case
    max_depth: int  # Maximum nesting depth
    statements: int  # Statement nodes in the direct body

    # Project-level percentiles (None before project percentile calculation)
    cyclomatic_percentile: float | None = None
    loc_percentile: float | None = None
    max_depth_percentile: float | None = None


@dataclass
class TypeInfo:
    'Resolved type for a function parameter or return value (iteration 2).'

    type_str: str  # Normalized PEP 585/604 form - never "absent"
    confidence: Confidence  # EXPLICIT | INFERRED_HIGH | INFERRED_LOW
    provenance: Provenance  # ANNOTATION | STUB | LOCAL_INFERENCE
    raw: str | None = None  # Original source annotation (when provenance=ANNOTATION)


@dataclass
class ResolvedTypes:
    'Resolved types for all function parameters and the return value (iteration 2).'

    parameters: dict[str, TypeInfo]  # parameter name -> TypeInfo (absent when unresolved)
    return_type: TypeInfo | None = None  # None when the return type is unresolved


@dataclass
class IODetail:
    'Concrete occurrence of an I/O pattern detected in a function body.'

    pattern: str  # Text description, for example, "open(..., 'w')"
    line: int  # Source-file line number
    category: str  # "reads_files" | "writes_files" | "network_access" | "system_calls" | "mutates_global" | "has_output"


@dataclass
class IOEffects:
    'Side effects and I/O operations detected in a function (iteration 3).'

    reads_files: bool = False
    writes_files: bool = False
    network_access: bool = False
    system_calls: bool = False
    mutates_global: bool = False
    has_output: bool = False
    details: list[IODetail] = field(default_factory=list)


@dataclass
class RaisedCondition:
    'Syntactic condition under which a raise is reached (iteration 7).'

    expression: str  # ast.unparse of the enclosing if test
    line: int  # if statement line


@dataclass
class ExceptionRecord:
    'Exception explicitly raised in a function (iteration 7).'

    exception_type: str  # exception name, for example, "ValueError", "MyError"
    message: str | None  # message string when inferred, otherwise None
    raise_line: int  # raise statement line
    is_reraise: bool = False  # True for a bare `raise` in an except
    chained_from: bool = False  # True for `raise X from e`
    condition: RaisedCondition | None = None  # present on a deterministic if branch
    provenance: Provenance = Provenance.LOCAL_INFERENCE  # it.8: CALLGRAPH_PROPAGATION when propagated
    propagation_depth: int | None = None
    exception_type_resolved: bool = False

    def __post_init__(self) -> None:
        'Keep the minimum call distance explicit, with local raises at zero.'
        self.provenance = Provenance(self.provenance)
        if type(self.exception_type_resolved) is not bool:
            message = "exception_type_resolved must be a bool."
            raise ValueError(message)
        if self.propagation_depth is None:
            self.propagation_depth = 1 if self.provenance is Provenance.CALLGRAPH_PROPAGATION else 0
        if type(self.propagation_depth) is not int or self.propagation_depth < 0:
            message = "propagation_depth must be a non-negative integer."
            raise ValueError(message)
        if (self.provenance is Provenance.CALLGRAPH_PROPAGATION) != (self.propagation_depth > 0):
            message = "Only propagated exceptions may have a positive propagation_depth."
            raise ValueError(message)


@dataclass
class ExceptBlock:
    'Except block extracted from a function body (iteration 7).\n\n``try_start``/``try_end``: line range of the enclosing ``try`` body\n(added in iteration C10 to correlate a raise with its handlers).'

    caught_types: list[str]  # caught types, for example, ["ValueError", "TypeError"]; [] for bare except
    is_reraised: bool  # True when the handler contains a bare `raise`
    is_swallowed: bool  # True when the handler is pass/... without a re-raise
    line: int  # except line
    try_start: int = 0  # first line of the enclosing try body (0 when unknown)
    try_end: int = 0  # last line of the enclosing try body (0 when unknown)


@dataclass
class ObservableProperty:
    'Observable property detected by heuristic analysis (iteration 7).\n\nCategories: "precondition" | "postcondition" | "invariant".'

    category: str
    raw_expression: str  # ast.unparse of the expression or condition
    line: int
    confidence: Confidence
    related_exception: str | None = None  # exception type raised in the same if, when present


@dataclass
class TestReference:
    'Static reference from a test function to a target function (iteration 6).'

    test_qualified_name: str  # qualified name in the test module, for example, "TestHelpers.test_bounds"
    test_module: str  # test module, for example, "tests.test_interval"
    test_file: Path  # absolute test-file path
    test_line: int  # test-function definition line
    framework: str  # "pytest" | "unittest" | "unknown"
    call_line: int  # call line in the test file


@dataclass
class TestCall:
    'Record of a direct call from a test to a production function (it.9 phase 2).\n\nCollected dynamically by the pytest plugin (call_collector.py).\nFeeds UsageExample snippet generation in phase 3.'

    function_name: str  # qualified_name of the called function, for example, "pkg.mod.my_function"
    test_source: str  # pytest node_id, for example, "tests/test_foo.py::test_bar"
    args: dict[str, Any]  # serialized arguments (value or "<non_serializable>")
    result: Any | None  # serialized return value, None for an exception or None return
    exception: str | None  # exception type when the function raised


@dataclass
class TestCoverage:
    'Test coverage for a function (iterations 6 and 9).\n\nStatic fields (test_references, is_directly_tested, test_count) are populated by\npure AST analysis (it.6). Dynamic fields (covered_lines, uncovered_lines, ratio,\nhas_any_test, has_failing_test) are populated by real execution through coverage.py\n(it.9). Direct calls (calls) are collected by the pytest plugin (it.9 phase 2).'

    # --- Static fields (it.6) ---
    test_references: list[TestReference] = field(default_factory=list)
    is_directly_tested: bool = False  # True when at least one test references it directly
    test_count: int = 0  # number of distinct test functions

    # --- Dynamic coverage fields (it.9 phase 1) ---
    covered_lines: list[int] = field(default_factory=list)  # lines executed by tests
    uncovered_lines: list[int] = field(default_factory=list)  # lines never reached
    ratio: float = 0.0  # covered / (covered + uncovered), 0.0 when no test
    has_any_test: bool = False  # True when at least one test covers a function line
    has_failing_test: bool = False  # True when at least one covering test fails

    # --- Dynamic call fields (it.9 phase 2) ---
    calls: list[TestCall] = field(default_factory=list)  # direct calls collected by the plugin


@dataclass
class UsageExample:
    'Function usage example snippet (it.9 phase 3).\n\nGenerated from dynamically collected TestCalls. Feeds the "Examples" section\nof NumPy docstrings produced by Module 2.'

    function: str  # function qualified_name, for example, "pkg.mod.my_function"
    test_source: str  # pytest node_id, for example, "tests/test_foo.py::test_bar"
    setup: str  # minimal import to reproduce the example, for example, "from pkg.mod import my_function"
    call: str  # call expression, for example, "my_function(1, 2)"
    result: str  # return value as a string, for example, "3"
    provenance: str  # "test" for examples originating from tests
    confidence: str  # "high" for examples from passing tests
    format: str  # "doctest" | "raw"
    contradiction_suspected: bool = False  # True when an identical call has another result


@dataclass
class ImportRecord:
    "Direct import extracted from a module's top level."

    module: str  # for example, "os.path", ".utils" (relative)
    name: str | None  # None for `import X`; imported name for `from X import name`
    alias: str | None  # None without an `as` alias
    conditional: bool = False  # True inside try/except ImportError
    type_checking_only: bool = False  # True inside if TYPE_CHECKING
    classification: Literal["stdlib", "third_party", "local"] | None = None  # None when not calculated
    is_unused: bool = False  # True when the imported name never appears in the module


# ---------------------------------------------------------------------------
# Dataclasses it.8 - inheritance and callgraph
# ---------------------------------------------------------------------------


@dataclass
class ClassHierarchy:
    'Class inheritance and MRO information (iteration 8).'

    direct_parents: list[str]  # qualified names of direct parents in declaration order
    mro_list: list[str]  # C3 linearization: starts with the class and ends with "object"
    is_abstract: bool  # True for ABC or a class with an unimplemented abstractmethod
    is_mixin: bool = False  # heuristic: name ends in Mixin, no __init__, few methods


@dataclass
class ImplicitProtocol:
    'Structural protocol implicitly implemented by a class (iteration 8).'

    name: str  # ex: "Iterator", "ContextManager", "AsyncContextManager"
    dunder_methods: list[str]  # dunder methods satisfying this protocol


@dataclass
class CallgraphEdge:
    'Directed edge in a function callgraph (iteration 8).'

    source_qname: str  # caller qualified_name
    target_qname: str  # callee qualified_name (or best-effort resolved name)
    call_type: Literal["direct", "via_self", "via_super", "callback", "qualified_call"]
    is_external: bool  # True when the callee belongs to an external (non-local) library
    external_lib: str | None  # first qualified-name segment when external (for example, "os", "numpy")
    line: int  # call line in the source file
    depth_exceeded: bool = False  # True when truncated because maximum depth (5) was exceeded


# ---------------------------------------------------------------------------
# Dataclasses - progressively enriched records
# ---------------------------------------------------------------------------


@dataclass
class FunctionRecord:
    'Complete function or method record, enriched by each iteration.\n\nIdentity fields are populated at creation. Progressive fields (signature,\ntypes, complexity, and so on) remain None with companion confidence ABSENT\nuntil their corresponding iteration.'

    # --- Identity (always populated) ---
    qualified_name: str
    file_path: Path
    line_start: int
    line_end: int
    col_start: int
    col_end: int
    method_kind: MethodType
    visibility: Visibility
    parent_class: str | None
    parent_module: str
    existing_docstring: str | None
    docstring_line_start: int | None = None
    is_async: bool = False
    property_accessor: PropertyAccessor | None = None

    # --- Progressive fields (populated by later iterations) ---
    # Each field has a companion _confidence field.
    # Any will be replaced by the concrete type in the relevant iteration.

    signature: Signature | None = None
    signature_confidence: Confidence = field(default=Confidence.ABSENT)

    types: ResolvedTypes | None = None
    types_confidence: Confidence = field(default=Confidence.ABSENT)

    complexity: Complexity | None = None
    complexity_confidence: Confidence = field(default=Confidence.ABSENT)

    io_effects: IOEffects | None = None
    io_effects_confidence: Confidence = field(default=Confidence.ABSENT)

    source_code: str | None = None
    normal_return_status: NormalReturnStatus = NormalReturnStatus.UNKNOWN
    return_value_status: ReturnValueStatus = ReturnValueStatus.UNKNOWN

    exceptions: list[ExceptionRecord] | None = None
    exceptions_confidence: Confidence = field(default=Confidence.ABSENT)

    except_blocks: list[ExceptBlock] | None = None

    observable_properties: list[ObservableProperty] | None = None
    observable_properties_confidence: Confidence = field(default=Confidence.ABSENT)

    # it.8: callgraph and recursion
    callgraph: list[CallgraphEdge] | None = None
    callgraph_confidence: Confidence = field(default=Confidence.ABSENT)
    is_recursive: bool = False
    callgraph_depth: int = -1  # maximum reachable depth; -1 when not calculated

    # it.8: origin in the class hierarchy (None for functions outside a class)
    method_origin: MethodOrigin | None = None

    test_coverage: TestCoverage | None = None
    test_coverage_confidence: Confidence = field(default=Confidence.ABSENT)

    examples: list[UsageExample] | None = None
    examples_confidence: Confidence = field(default=Confidence.ABSENT)

    # it.10: @overload definitions
    has_overloads: bool = False
    overload_signatures: list[Signature] = field(default_factory=list)

    traces: Any = None
    traces_confidence: Confidence = field(default=Confidence.ABSENT)

    profiling: Any = None
    profiling_confidence: Confidence = field(default=Confidence.ABSENT)

    # --- Cache ---
    from_cache: bool = False
    file_hash: str = ""
    analysis_timestamp: str = ""


@dataclass
class ClassBinding:
    'An explicit non-method write in a class namespace, ordered with its method definitions.'

    name: str
    line_start: int
    is_opaque: bool

    def __post_init__(self) -> None:
        'Validate persisted writes without guessing names, order or replacement behavior.'
        if not isinstance(self.name, str) or not self.name.isidentifier() or iskeyword(self.name):
            message = "ClassBinding.name must be a Python identifier."
            raise ValueError(message)
        if type(self.line_start) is not int or self.line_start < 1:
            message = "ClassBinding.line_start must be a positive integer."
            raise ValueError(message)
        if type(self.is_opaque) is not bool:
            message = "ClassBinding.is_opaque must be a bool."
            raise ValueError(message)


@dataclass
class ClassRecord:
    'Complete Python class record.'

    # --- Identity ---
    qualified_name: str
    file_path: Path
    line_start: int
    line_end: int
    col_start: int
    col_end: int
    visibility: Visibility
    parent_module: str
    existing_docstring: str | None
    docstring_line_start: int | None = None

    # --- Contents ---
    methods: list[FunctionRecord] = field(default_factory=list)

    source_code: str | None = None

    # --- Progressive fields (it.8) ---
    hierarchy: ClassHierarchy | None = None
    hierarchy_confidence: Confidence = field(default=Confidence.ABSENT)
    protocols: list[ImplicitProtocol] = field(default_factory=list)
    class_attributes: list[str] = field(default_factory=list)  # defined directly in the class body
    instance_attributes: list[str] = field(default_factory=list)  # detected through self.x = ...
    attribute_inventory: list[str] | None = None
    effective_attribute_inventory: list[str] | None = None
    class_bindings: list[ClassBinding] | None = None
    # Methods inherited from a parent and not redefined here (it.8).
    # Stored separately so `methods` contains only methods defined on this class.
    # Each entry is a copy of the parent's FunctionRecord with method_origin = INHERITED.
    inherited_methods: list[FunctionRecord] = field(default_factory=list)

    # --- Cache ---
    from_cache: bool = False
    file_hash: str = ""
    analysis_timestamp: str = ""


@dataclass
class ModuleRecord:
    'Complete Python module record (.py/.pyw/.pyi).'

    file_path: Path
    module_name: str  # Dotted path: "portion.interval"
    line_start: int = 1
    line_end: int = 0
    visibility: Visibility = Visibility.PUBLIC
    docstring_line_start: int | None = None

    functions: list[FunctionRecord] = field(default_factory=list)
    classes: list[ClassRecord] = field(default_factory=list)

    is_stub: bool = False
    is_test: bool = False
    existing_docstring: str | None = None

    imports: list[ImportRecord] = field(default_factory=list)
    future_annotations: bool = False  # True si `from __future__ import annotations`

    source_code: str | None = None

    # --- Cache ---
    from_cache: bool = False
    file_hash: str = ""
    analysis_timestamp: str = ""


@dataclass
class ProjectRecord:
    'Root record for an analyzed Python project.'

    project_root: Path
    project_name: str
    project_version: str = ""

    modules: list[ModuleRecord] = field(default_factory=list)
    quality_report: Any = None
    analysis_timestamp: str = ""
    docmethis_config: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Serialization / deserialization
# ---------------------------------------------------------------------------

VERSION_SCHEMA_PROJECT_RECORD = 6


def _convert_for_json(obj: object) -> str | int | float | bool | None:
    'Custom converter for non-standard types passed to ``json.dumps``.\n\nParameters\n----------\n\nobj : object\n    The object to be converted to a JSON-serializable value. It is expected to be a Path or Enum instance, but any object can\n    be passed; if the type is not supported, a TypeError is raised.\n\nReturns\n-------\nstr | int | float | bool | None\n    Converts a non-standard object into a JSON-serializable primitive. Path objects are converted to their POSIX string form,\n    Enum members to their value, and unsupported types raise a TypeError.'
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, enum.Enum):
        return obj.value
    msg = f"Type is not serializable: {type(obj)}"
    raise TypeError(msg)


def serialize_project(record: ProjectRecord) -> str:
    'Serialize a complete ProjectRecord to JSON.\n\nParameters\n----------\n\nrecord : ProjectRecord\n    The ProjectRecord instance to serialize.'
    data = {"schema_version": VERSION_SCHEMA_PROJECT_RECORD, **asdict(record)}
    return json.dumps(data, default=_convert_for_json, ensure_ascii=False, indent=2)


def _deserialize_signature(data: dict[str, Any]) -> Signature:
    'Rebuild a Signature from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized signature data, as produced by dataclasses.asdict(), from which the Signature\n    object is reconstructed.\n\nReturns\n-------\nSignature\n    The Signature instance reconstructed from the provided dictionary.'
    data["parameters"] = [Parameter(**p) for p in data.get("parameters", [])]
    data["decorators"] = [Decorator(**d) for d in data.get("decorators", [])]
    return Signature(**data)


def _deserialize_type_info(data: dict[str, Any] | None) -> TypeInfo | None:
    'Rebuild a TypeInfo from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any] | None\n    The dictionary containing serialized TypeInfo fields, as produced by dataclasses.asdict(), or None to indicate that no\n    TypeInfo should be rebuilt.\n\nReturns\n-------\nTypeInfo | None\n    A TypeInfo instance reconstructed from the provided dictionary, or None if data is None.'
    if data is None:
        return None
    return TypeInfo(
        type_str=data["type_str"],
        confidence=Confidence(data["confidence"]),
        provenance=Provenance(data["provenance"]),
        raw=data.get("raw"),
    )


def _deserialize_resolved_types(data: dict[str, Any]) -> ResolvedTypes:
    'Rebuild ResolvedTypes from a dict produced by dataclasses.asdict().\n\nParameters\n----------'
    parameters = {identifier_name: _deserialize_type_info(info) for identifier_name, info in data.get("parameters", {}).items()}
    return ResolvedTypes(parameters=parameters, return_type=_deserialize_type_info(data.get("return_type")))


def _deserialize_complexity(data: dict[str, Any]) -> Complexity:
    'Rebuild Complexity from a dict produced by dataclasses.asdict().\n\nMissing percentiles are returned as None for compatibility with caches from before iteration 3.\n\nParameters\n----------\n\nReturns\n-------\nComplexity\n    The reconstructed Complexity instance, with percentile fields set to None when missing from the input dictionary.'
    return Complexity(
        loc=data["loc"],
        cyclomatic=data.get("cyclomatic", 1),
        branches=data.get("branches", 0),
        max_depth=data.get("max_depth", 0),
        statements=data.get("statements", 0),
        cyclomatic_percentile=data.get("cyclomatic_percentile"),
        loc_percentile=data.get("loc_percentile"),
        max_depth_percentile=data.get("max_depth_percentile"),
    )


def _deserialize_io_detail(data: dict[str, Any]) -> IODetail:
    'Rebuild IODetail from a dict produced by dataclasses.asdict().\n\nParameters\n----------'
    return IODetail(
        pattern=data["pattern"],
        line=data["line"],
        category=data["category"],
    )


def _deserialize_io_effects(data: dict[str, Any]) -> IOEffects:
    'Rebuild IOEffects from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized IOEffects fields, typically produced by dataclasses.asdict(), from which the\n    IOEffects instance is rebuilt.\n\nReturns\n-------\nIOEffects\n    An IOEffects instance reconstructed from the provided dictionary, with fields populated from the corresponding keys and\n    defaults for missing optional fields.'
    return IOEffects(
        reads_files=data.get("reads_files", False),
        writes_files=data.get("writes_files", False),
        network_access=data.get("network_access", False),
        system_calls=data.get("system_calls", False),
        mutates_global=data.get("mutates_global", False),
        has_output=data.get("has_output", False),
        details=[_deserialize_io_detail(d) for d in data.get("details", [])],
    )


def _deserialize_raised_condition(data: dict[str, Any] | None) -> RaisedCondition | None:
    'Rebuild RaisedCondition from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\nReturns\n-------\nRaisedCondition | None\n    Returns a RaisedCondition rebuilt from the provided data, or None if data is None.'
    if data is None:
        return None
    return RaisedCondition(expression=data["expression"], line=data["line"])


def _deserialize_exception_record(data: dict[str, Any]) -> ExceptionRecord:
    'Rebuild ExceptionRecord from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized ExceptionRecord fields, typically produced by dataclasses.asdict(), from which the\n    ExceptionRecord is reconstructed.'
    if type(data["propagation_depth"]) is not int:
        message = "Serialized propagation_depth must be a non-negative integer."
        raise ValueError(message)
    return ExceptionRecord(
        exception_type=data["exception_type"],
        message=data.get("message"),
        raise_line=data["raise_line"],
        is_reraise=data.get("is_reraise", False),
        chained_from=data.get("chained_from", False),
        condition=_deserialize_raised_condition(data.get("condition")),
        provenance=Provenance(data.get("provenance", Provenance.LOCAL_INFERENCE.value)),
        propagation_depth=data["propagation_depth"],
        exception_type_resolved=data["exception_type_resolved"],
    )


def _deserialize_except_block(data: dict[str, Any]) -> ExceptBlock:
    'Rebuild ExceptBlock from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\nReturns\n-------\nExceptBlock\n    The reconstructed ExceptBlock instance.'
    return ExceptBlock(
        caught_types=data["caught_types"],
        is_reraised=data["is_reraised"],
        is_swallowed=data["is_swallowed"],
        line=data["line"],
        try_start=data.get("try_start", 0),
        try_end=data.get("try_end", 0),
    )


def _deserialize_observable_property(data: dict[str, Any]) -> ObservableProperty:
    "Rebuild ObservableProperty from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized fields of an ObservableProperty, including keys 'category', 'raw_expression',\n    'line', 'confidence', and optionally 'related_exception', as produced by dataclasses.asdict()."
    return ObservableProperty(
        category=data["category"],
        raw_expression=data["raw_expression"],
        line=data["line"],
        confidence=Confidence(data["confidence"]),
        related_exception=data.get("related_exception"),
    )


def _deserialize_class_hierarchy(data: dict[str, Any] | None) -> ClassHierarchy | None:
    'Rebuild ClassHierarchy from a dict produced by dataclasses.asdict().\n\nParameters\n----------'
    if data is None:
        return None
    return ClassHierarchy(
        direct_parents=data.get("direct_parents", []),
        mro_list=data.get("mro_list", data.get("mro", [])),  # compatibility with pre-it.8 caches
        is_abstract=data.get("is_abstract", False),
        is_mixin=data.get("is_mixin", False),
    )


def _deserialize_protocol(data: dict[str, Any]) -> ImplicitProtocol:
    "Rebuild ImplicitProtocol from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized protocol data, typically from dataclasses.asdict(), with the required key 'name'\n    and the optional key 'dunder_methods'."
    return ImplicitProtocol(
        name=data["name"],
        dunder_methods=data.get("dunder_methods", []),
    )


def _deserialize_callgraph_edge(data: dict[str, Any]) -> CallgraphEdge:
    'Rebuild CallgraphEdge from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized CallgraphEdge fields, as produced by dataclasses.asdict(), from which the\n    CallgraphEdge is reconstructed.\n\nReturns\n-------\nCallgraphEdge\n    Returns a CallgraphEdge reconstructed from the provided dictionary.'
    return CallgraphEdge(
        source_qname=data["source_qname"],
        target_qname=data["target_qname"],
        call_type=data["call_type"],
        is_external=data["is_external"],
        external_lib=data.get("external_lib"),
        line=data["line"],
        depth_exceeded=data.get("depth_exceeded", False),
    )


def _deserialize_progressive_fields(data: dict[str, Any]) -> None:
    "Deserialize optional progressive FunctionRecord fields in place.\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary of FunctionRecord data whose optional progressive fields are deserialized in place, replacing each present\n    field's value with its deserialized representation."
    if data.get("signature") is not None:
        data["signature"] = _deserialize_signature(data["signature"])
    if data.get("complexity") is not None:
        data["complexity"] = _deserialize_complexity(data["complexity"])
    if data.get("io_effects") is not None:
        data["io_effects"] = _deserialize_io_effects(data["io_effects"])
    if data.get("types") is not None:
        data["types"] = _deserialize_resolved_types(data["types"])
    if data.get("exceptions") is not None:
        data["exceptions"] = [_deserialize_exception_record(e) for e in data["exceptions"]]
    if data.get("except_blocks") is not None:
        data["except_blocks"] = [_deserialize_except_block(b) for b in data["except_blocks"]]
    if data.get("observable_properties") is not None:
        data["observable_properties"] = [_deserialize_observable_property(p) for p in data["observable_properties"]]
    if data.get("callgraph") is not None:
        data["callgraph"] = [_deserialize_callgraph_edge(e) for e in data["callgraph"]]
    if data.get("method_origin") is not None:
        data["method_origin"] = MethodOrigin(data["method_origin"])


def _deserialize_test_reference(data: dict[str, Any]) -> TestReference:
    'Rebuild TestReference from a dict produced by dataclasses.asdict().\n\nParameters\n----------'
    return TestReference(
        test_qualified_name=data["test_qualified_name"],
        test_module=data["test_module"],
        test_file=Path(data["test_file"]),
        test_line=data["test_line"],
        framework=data["framework"],
        call_line=data["call_line"],
    )


def _deserialize_test_call(data: dict[str, Any]) -> TestCall:
    'Rebuild TestCall from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized fields of a TestCall instance, including function_name, test_source, args, result,\n    and exception.'
    return TestCall(
        function_name=data["function_name"],
        test_source=data["test_source"],
        args=data.get("args", {}),
        result=data.get("result"),
        exception=data.get("exception"),
    )


def _deserialize_test_coverage(data: dict[str, Any]) -> TestCoverage:
    'Rebuild TestCoverage from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\nReturns\n-------\nTestCoverage\n    Returns a TestCoverage instance reconstructed from the input dictionary, with fields populated from the corresponding\n    keys, default values used for missing keys, and nested test references and calls deserialized recursively.'
    return TestCoverage(
        test_references=[_deserialize_test_reference(r) for r in data.get("test_references", [])],
        is_directly_tested=data.get("is_directly_tested", False),
        test_count=data.get("test_count", 0),
        covered_lines=data.get("covered_lines", []),
        uncovered_lines=data.get("uncovered_lines", []),
        ratio=data.get("ratio", 0.0),
        has_any_test=data.get("has_any_test", False),
        has_failing_test=data.get("has_failing_test", False),
        calls=[_deserialize_test_call(a) for a in data.get("calls", [])],
    )


def _deserialize_usage_example(data: dict[str, Any]) -> UsageExample:
    'Rebuild UsageExample from a dict produced by dataclasses.asdict().\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized UsageExample fields, typically produced by dataclasses.asdict(), from which the\n    UsageExample instance is rebuilt.\n\nReturns\n-------\nUsageExample\n    A UsageExample instance reconstructed from the provided dictionary, with missing optional fields defaulting to their\n    standard values.'
    return UsageExample(
        function=data["function"],
        test_source=data["test_source"],
        setup=data["setup"],
        call=data["call"],
        result=data["result"],
        provenance=data.get("provenance", "test"),
        confidence=data.get("confidence", "high"),
        format=data.get("format", "doctest"),
        contradiction_suspected=data.get("contradiction_suspected", False),
    )


def deserialize_function_record(data: dict[str, Any]) -> FunctionRecord:
    'Rebuild a FunctionRecord from JSON data.\n\nKeys are not validated because the data comes from dataclasses.asdict() (internal cache). A KeyError indicates a corrupted\ncache -> --full-reanalysis.\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the JSON-serialized fields of a FunctionRecord. This dictionary is mutated in place: file paths\n    are converted to Path objects, string enum values are converted to their corresponding enum types, confidence values are\n    converted to Confidence instances, and nested structures are deserialized before being used to construct the\n    FunctionRecord.'
    data["file_path"] = Path(data["file_path"])
    data["method_kind"] = MethodType(data["method_kind"])
    data["visibility"] = Visibility(data["visibility"])
    data["normal_return_status"] = NormalReturnStatus(data.get("normal_return_status", NormalReturnStatus.UNKNOWN))
    data["return_value_status"] = ReturnValueStatus(data["return_value_status"])
    if data.get("property_accessor") is not None:
        data["property_accessor"] = PropertyAccessor(data["property_accessor"])
    for mapping_key in [c for c in data if c.endswith("_confidence")]:
        data[mapping_key] = Confidence(data[mapping_key])
    _deserialize_progressive_fields(data)
    if data.get("test_coverage") is not None:
        data["test_coverage"] = _deserialize_test_coverage(data["test_coverage"])
    if data.get("examples") is not None:
        data["examples"] = [_deserialize_usage_example(e) for e in data["examples"]]
    if data.get("overload_signatures"):
        data["overload_signatures"] = [_deserialize_signature(s) for s in data["overload_signatures"]]
    return FunctionRecord(**data)


def deserialize_class_record(data: dict[str, Any]) -> ClassRecord:
    'Rebuild a ClassRecord from JSON data.\n\nParameters\n----------'
    bindings = data["class_bindings"]
    if bindings is not None:
        if not isinstance(bindings, list) or any(not isinstance(binding, dict) for binding in bindings):
            message = "class_bindings must be a list of binding objects or None."
            raise ValueError(message)
        data["class_bindings"] = [
            ClassBinding(name=b["name"], line_start=b["line_start"], is_opaque=b["is_opaque"]) for b in bindings
        ]
    for field_name in ("attribute_inventory", "effective_attribute_inventory"):
        inventory = data[field_name]
        if inventory is not None and (not isinstance(inventory, list) or any(not isinstance(name, str) for name in inventory)):
            msg = f"{field_name} must be a list of strings or None."
            raise ValueError(msg)
    data["file_path"] = Path(data["file_path"])
    data["visibility"] = Visibility(data["visibility"])
    data["methods"] = [deserialize_function_record(m) for m in data.get("methods", [])]
    data["inherited_methods"] = [deserialize_function_record(m) for m in data.get("inherited_methods", [])]
    for mapping_key in [c for c in data if c.endswith("_confidence")]:
        data[mapping_key] = Confidence(data[mapping_key])
    if data.get("hierarchy") is not None:
        data["hierarchy"] = _deserialize_class_hierarchy(data["hierarchy"])
    data["protocols"] = [_deserialize_protocol(p) for p in data.get("protocols", [])]
    return ClassRecord(**data)


def deserialize_module_record(data: dict[str, Any]) -> ModuleRecord:
    'Rebuild a ModuleRecord from JSON data.\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized ModuleRecord data, including fields such as file_path, visibility, functions,\n    classes, and imports.\n\nReturns\n-------\nModuleRecord\n    Rebuilds a ModuleRecord from a JSON-like dictionary, converting nested data such as file paths, visibility, functions,\n    classes, and imports into their proper representations, and returns the reconstructed ModuleRecord.'
    data["file_path"] = Path(data["file_path"])
    if data.get("visibility") is not None:
        data["visibility"] = Visibility(data["visibility"])
    data["functions"] = [deserialize_function_record(f) for f in data.get("functions", [])]
    data["classes"] = [deserialize_class_record(c) for c in data.get("classes", [])]
    data["imports"] = [
        ImportRecord(
            module=imp["module"],
            name=imp.get("name"),
            alias=imp.get("alias"),
            conditional=imp.get("conditional", False),
            type_checking_only=imp.get("type_checking_only", False),
            classification=imp.get("classification"),
            is_unused=imp.get("is_unused", False),
        )
        for imp in data.get("imports", [])
    ]
    return ModuleRecord(**data)


def deserialize_project_record(data: dict[str, Any]) -> ProjectRecord:
    'Rebuild a ProjectRecord from JSON data.\n\nParameters\n----------\n\ndata : dict[str, Any]\n    A dictionary containing the serialized ProjectRecord data, including schema_version, project_root, and modules entries.'
    version = data.pop("schema_version", None)
    if version != VERSION_SCHEMA_PROJECT_RECORD:
        msg = f"Incompatible ProjectRecord schema: {version!r} (expected {VERSION_SCHEMA_PROJECT_RECORD})."
        raise ValueError(msg)
    data["project_root"] = Path(data["project_root"])
    data["modules"] = [deserialize_module_record(m) for m in data.get("modules", [])]
    return ProjectRecord(**data)


def iter_functions(modules: list[ModuleRecord]) -> Iterator[FunctionRecord]:
    'Yield all lexical FunctionRecords, preserving separate property getter and setter records.\n\nParameters\n----------'
    for module in modules:
        yield from module.functions
        for class_ in module.classes:
            yield from class_.methods
