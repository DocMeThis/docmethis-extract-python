# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"""C12 existence facts: negative findings require complete, symmetric static models."""

from __future__ import annotations

import json
from copy import deepcopy
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

from docmethis_extract_python import api
from docmethis_extract_python.static_extraction.cache import CACHE_FILE_NAME, CACHE_SCHEMA_VERSION

if TYPE_CHECKING:
    from pathlib import Path


def _extract(root: Path, source: str, *, stub: bool = False) -> api.ModuleRecord:
    """Extract a synthetic module without importing or executing its contents.

    Parameters
    ----------
    root : Path
        Temporary project directory receiving the module.
    source : str
        Synthetic Python source to dedent and extract.
    stub : bool = False
        Whether to write and analyze a stub file.

    Returns
    -------
    api.ModuleRecord
        Statically extracted record for the synthetic module.

    """
    path = root / ("module.pyi" if stub else "module.py")
    path.write_text(dedent(source), encoding="utf-8")
    record = api.extract_module_record(path, "module", is_stub=stub, is_test=False, file_hash="test")
    assert record is not None
    return record


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("return 42", "possible"),
        ("return False", "possible"),
        ("return []", "possible"),
        ("return lambda: None", "possible"),
        ("return (item for item in items)", "possible"),
        ("return None", "proven_absent"),
        ("return", "proven_absent"),
        ("pass", "proven_absent"),
        ("raise Error()", "proven_absent"),
        ("if flag:\n        return 1\n    return None", "possible"),
        ("if False:\n        return 1\n    return None", "proven_absent"),
        ("raise Error()\n    return 1", "proven_absent"),
        ("while False:\n        return 1", "proven_absent"),
        ("while True:\n        continue", "proven_absent"),
        ("while True:\n        break\n    return None", "proven_absent"),
        ("for item in items:\n        return 1", "possible"),
        ("for item in items:\n        return unknown(item)", "unknown"),
        ("try:\n        return 1\n    finally:\n        return None", "proven_absent"),
        ("try:\n        return None\n    finally:\n        return 1", "possible"),
        ("try:\n        return 1\n    finally:\n        raise Error()", "proven_absent"),
        ("try:\n        raise Error()\n    except Error:\n        return None", "proven_absent"),
        ("try:\n        while True:\n            1 / 0\n    finally:\n        return 42", "possible"),
        (
            (
                "while True:\n        try:\n            while True:\n                1 / 0\n"
                "        finally:\n            break\n    return 42"
            ),
            "possible",
        ),
        ("return unknown()", "unknown"),
        ("return value", "unknown"),
        ("return None if flag else unknown()", "unknown"),
        ("return 1 if flag else None", "possible"),
        ("return None if True else 1", "proven_absent"),
        ("with manager():\n        return None", "unknown"),
        ("yield 1", "unknown"),
        ("...", "unknown"),
        ("def nested():\n        return 1\n    return None", "proven_absent"),
        ("def nested():\n        yield 1\n    return None", "proven_absent"),
        ("def nested(default=(yield 1)):\n        pass\n    return None", "unknown"),
    ],
)
def test_value_production_is_distinct_from_normal_completion(tmp_path: Path, body: str, expected: str) -> None:
    """Opaque expressions cannot turn an ordinary or implicit None return into a value proof.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    body : str
        Function body exercising one control-flow case.
    expected : str
        Expected value-production status token.

    """
    record = _extract(tmp_path, f"def function() -> int:\n    {body}\n")
    function = record.functions[0]

    assert function.return_value_status is api.ReturnValueStatus(expected)
    if body in {"return None", "return", "pass"}:
        assert function.normal_return_status is api.NormalReturnStatus.POSSIBLE


@pytest.mark.parametrize(
    "source",
    [
        "@wrapper\ndef function() -> int:\n    return None\n",
        "async def function() -> None:\n    return await unknown()\n",
        "from typing import overload\n@overload\ndef function() -> int: ...\n",
    ],
)
def test_opaque_function_contracts_stay_unknown(tmp_path: Path, source: str) -> None:
    """Decorators, awaits and overload-only definitions do not establish value absence.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    source : str
        Function definition with an opaque implementation contract.

    """
    assert _extract(tmp_path, source).functions[0].return_value_status is api.ReturnValueStatus.UNKNOWN


def test_annotation_does_not_override_a_value_return(tmp_path: Path) -> None:
    """A misleading None annotation cannot replace facts from the implementation.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    function = _extract(tmp_path, "def function() -> None:\n    return 1\n").functions[0]
    assert function.return_value_status is api.ReturnValueStatus.POSSIBLE


def test_local_and_effective_member_inventories_preserve_all_visibilities(tmp_path: Path) -> None:
    """Slots, properties, annotations and receiver writes remain independent of Check filters.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    module = _extract(
        tmp_path,
        '''
        class Container:
            """A synthetic container."""
            __slots__ = {"slot": "A slot", "_internal": "A protected slot"}
            count: int
            public = 1
            _protected = 2
            __private = 3

            def __init__(self):
                self.instance = 4

            @property
            def status(self):
                return "ready"
        ''',
    )
    class_ = module.classes[0]
    assert class_.attribute_inventory is not None
    expected = {"slot", "_internal", "count", "public", "_protected", "__private", "instance", "status"}
    assert expected <= set(class_.attribute_inventory)
    assert class_.effective_attribute_inventory is None

    project = api.ProjectRecord(project_root=tmp_path, project_name="test", modules=[module])
    api.apply_project_passes(project)

    assert class_.effective_attribute_inventory is not None
    assert expected <= set(class_.effective_attribute_inventory)
    assert "__dict__" in class_.effective_attribute_inventory
    assert "status" not in class_.class_attributes
    assert "slot" not in class_.class_attributes


@pytest.mark.parametrize(
    "source",
    [
        "@decorate\nclass Container:\n    pass\n",
        "class Container(metaclass=Meta):\n    pass\n",
        "class Container:\n    def __getattr__(self, name):\n        return 1\n",
        "class Container:\n    def __getattribute__(self, name):\n        return 1\n",
        "class Container:\n    def __setattr__(self, name, value):\n        pass\n",
        "class Container:\n    def __init_subclass__(cls):\n        pass\n",
        "class Container:\n    __slots__ = compute_slots()\n",
        "class Container:\n    descriptor = Descriptor()\n",
        "class Container:\n    descriptor = external_descriptor\n",
        "class Container:\n    @opaque_descriptor\n    def value(self):\n        return 1\n",
        "class Container:\n    @staticmethod\n    def setup():\n        exec('Container.added = 1')\n",
        "class Container:\n    def __init__(self):\n        setattr(self, name, 1)\n",
        "class Container:\n    def __init__(self):\n        setattr(self, 'known', 1)\n",
        "class Container:\n    def __init__(self):\n        initialize(self)\n",
        "class Container:\n    def __init__(self):\n        alias = self\n        alias.value = 1\n",
        "class Container:\n    def __init__(self):\n        self.__dict__.update(values)\n",
        "class Container:\n    def __init__(self):\n        self.__class__.added = 1\n",
        "class Container:\n    def __init__(self):\n        exec('self.added = 1')\n",
        "class Container:\n    def __init__(self):\n        def nested():\n            self.added = 1\n        nested()\n",
        "class Container:\n    if flag:\n        conditional = 1\n",
    ],
)
def test_dynamic_or_partial_member_inventories_cannot_prove_absence(tmp_path: Path, source: str) -> None:
    """An incomplete local model remains incomplete after project enrichment.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    source : str
        Class definition containing dynamic or unsupported member bindings.

    """
    module = _extract(tmp_path, source)
    class_ = module.classes[-1]
    assert class_.attribute_inventory is None
    api.apply_project_passes(api.ProjectRecord(project_root=tmp_path, project_name="test", modules=[module]))
    assert class_.effective_attribute_inventory is None


@pytest.mark.parametrize("slots", ["'name'", "('name',)", "['name']", "{'name': 'description'}"])
def test_literal_slots_are_supported(tmp_path: Path, slots: str) -> None:
    """Slot spellings share the same static declaration semantics.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    slots : str
        Literal expression assigned to the class slots declaration.

    """
    class_ = _extract(tmp_path, f"class Container:\n    __slots__ = {slots}\n").classes[0]
    assert class_.attribute_inventory is not None
    assert "name" in class_.attribute_inventory


def test_referenced_injected_attributes_are_possible_members(tmp_path: Path) -> None:
    """A receiver read may refer to an injected field even without a local assignment.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    class_ = _extract(
        tmp_path,
        "class Container:\n    def use(self):\n        return self.injected\n",
    ).classes[0]
    assert class_.attribute_inventory is not None
    assert "injected" in class_.attribute_inventory
    assert "injected" not in class_.instance_attributes


@pytest.mark.parametrize(
    "binding",
    ["property = external", "from external import property", "def property(function):\n    return descriptor"],
)
def test_shadowed_member_decorators_are_not_trusted(tmp_path: Path, binding: str) -> None:
    """A familiar decorator spelling does not prove native descriptor behavior.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    binding : str
        Module statement shadowing the native property decorator.

    """
    module = _extract(tmp_path, f"{binding}\nclass Container:\n    @property\n    def value(self):\n        return 1\n")
    assert module.classes[0].attribute_inventory is None


def test_unrelated_locals_and_static_helpers_do_not_shadow_receiver_members(tmp_path: Path) -> None:
    """Only module bindings shadow native descriptors, and static arguments are not receivers.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    module = _extract(
        tmp_path,
        "def unrelated(property):\n    return property\n"
        "class Container:\n    @property\n    def value(self):\n        return 1\n"
        "    @value.setter\n    def value(self, value):\n        self._value = value\n"
        "    @staticmethod\n    def normalize(value):\n        return str(value)\n",
    )
    inventory = module.classes[0].attribute_inventory
    assert inventory is not None
    assert {"value", "_value", "normalize"} <= set(inventory)


def test_diamond_inventories_are_idempotent_and_keep_raw_facts(tmp_path: Path) -> None:
    """Repeated project passes never copy inherited members back into local inventories.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    module = _extract(
        tmp_path,
        "class Root:\n    shared = 1\n"
        "class Left(Root):\n    left = 2\n"
        "class Right(Root):\n    right = 3\n"
        "class Child(Left, Right):\n    own = 4\n",
    )
    project = api.ProjectRecord(project_root=tmp_path, project_name="test", modules=[module])
    child = next(class_ for class_ in module.classes if class_.qualified_name == "module.Child")
    local = list(child.attribute_inventory)
    api.apply_project_passes(project)
    first = child.effective_attribute_inventory
    api.apply_project_passes(project)
    assert child.attribute_inventory == local
    assert child.effective_attribute_inventory == first
    assert first is not None
    assert {"shared", "left", "right", "own"} <= set(first)
    assert "shared" not in child.attribute_inventory

    root = next(class_ for class_ in module.classes if class_.qualified_name == "module.Root")
    root.attribute_inventory = None
    api.apply_project_passes(project)
    assert child.effective_attribute_inventory is None


def test_project_analysis_never_imports_the_synthetic_module(tmp_path: Path) -> None:
    """Source facts remain available even when executing the module would raise immediately.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    _extract(tmp_path, "raise RuntimeError('must not execute')\nclass Container:\n    value = 1\n")
    project = api.analyze_project(tmp_path, skip_dynamic=True, write_cache=False)
    assert project.modules[0].classes[0].effective_attribute_inventory is not None


def test_dynamic_module_namespaces_cannot_supply_closed_facts(tmp_path: Path) -> None:
    """Exec can replace definitions or inject members outside their lexical class bodies.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    module = _extract(
        tmp_path,
        "class Container:\n    value = 1\ndef function() -> int:\n    raise Error()\nexec('Container.injected = 1')\n",
    )
    assert module.classes[0].attribute_inventory is None
    assert module.functions[0].return_value_status is api.ReturnValueStatus.UNKNOWN
    assert module.functions[0].normal_return_status is api.NormalReturnStatus.UNKNOWN


def test_inherited_inventory_is_recomputed_for_cached_children(tmp_path: Path) -> None:
    """Changing only a parent removes inherited names even when the child comes from the raw cache.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory receiving the parent, child and extraction cache.

    """
    parent = tmp_path / "_base.py"
    parent.write_text("class Parent:\n    legacy = 1\n", encoding="utf-8")
    child = tmp_path / "child.py"
    child.write_text("from _base import Parent as Base\n\nclass Child(Base):\n    own = 2\n", encoding="utf-8")

    project = api.analyze_project(tmp_path, skip_dynamic=True)
    class_ = next(module.classes[0] for module in project.modules if module.module_name == "child")
    assert class_.effective_attribute_inventory is not None
    assert {"legacy", "own"} <= set(class_.effective_attribute_inventory)
    payload = json.loads((tmp_path / CACHE_FILE_NAME).read_text(encoding="utf-8"))
    assert payload["modules"][child.as_posix()]["classes"][0]["effective_attribute_inventory"] is None

    parent.write_text("class Parent:\n    modern = 1\n", encoding="utf-8")
    project = api.analyze_project(tmp_path, skip_dynamic=True)
    child_module = next(module for module in project.modules if module.module_name == "child")
    assert child_module.from_cache is True
    inventory = child_module.classes[0].effective_attribute_inventory
    assert inventory is not None
    assert {"modern", "own"} <= set(inventory)
    assert "legacy" not in inventory


@pytest.mark.parametrize("parent_body", ["pass", "def __getattr__(self, name):\n        return 1"])
def test_unknown_or_dynamic_ancestors_prevent_negative_inheritance_facts(tmp_path: Path, parent_body: str) -> None:
    """A nominally resolved MRO is insufficient when any parent inventory is unknown.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    parent_body : str
        Parent implementation controlling whether its inventory is complete.

    """
    source = (
        "from external import External\n"
        f"class Parent:\n    {parent_body}\n"
        "class Child(Parent):\n    pass\n"
        "class Unknown(External):\n    pass\n"
    )
    module = _extract(tmp_path, source)
    api.apply_project_passes(api.ProjectRecord(project_root=tmp_path, project_name="test", modules=[module]))
    classes = {class_.qualified_name.rsplit(".", 1)[-1]: class_ for class_ in module.classes}
    assert classes["Unknown"].effective_attribute_inventory is None
    assert (classes["Child"].effective_attribute_inventory is None) == (parent_body != "pass")


def test_stub_implementations_do_not_establish_absence(tmp_path: Path) -> None:
    """Stub declarations are not a closed inventory or an implementation return proof.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory receiving the stub file.

    """
    module = _extract(tmp_path, "class Container:\n    value: int\n\ndef function() -> int:\n    pass\n", stub=True)
    assert module.functions[0].return_value_status is api.ReturnValueStatus.UNKNOWN
    assert module.classes[0].attribute_inventory is None


def test_new_facts_roundtrip_and_reject_invalid_serialized_values(tmp_path: Path) -> None:
    """The wire contract distinguishes incomplete inventories and validates its new fields.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.

    """
    module = _extract(tmp_path, "class Container:\n    value = 1\n\ndef function():\n    return None\n")
    project = api.ProjectRecord(project_root=tmp_path, project_name="test", modules=[module])
    api.apply_project_passes(project)
    payload = json.loads(api.serialize_project(project))
    restored = api.deserialize_project_record(deepcopy(payload))
    assert api.VERSION_SCHEMA_PROJECT_RECORD == 6
    assert restored.modules[0].functions[0].return_value_status is api.ReturnValueStatus.PROVEN_ABSENT
    assert restored.modules[0].classes[0].effective_attribute_inventory == module.classes[0].effective_attribute_inventory

    for field in ("attribute_inventory", "effective_attribute_inventory"):
        for invalid in (False, "value", [False], [1]):
            malformed = deepcopy(payload)
            malformed["modules"][0]["classes"][0][field] = invalid
            with pytest.raises(ValueError, match=field):
                api.deserialize_project_record(malformed)
        malformed = deepcopy(payload)
        del malformed["modules"][0]["classes"][0][field]
        with pytest.raises(KeyError, match=field):
            api.deserialize_project_record(malformed)
    malformed = deepcopy(payload)
    malformed["modules"][0]["functions"][0]["return_value_status"] = "absent"
    with pytest.raises(ValueError, match="absent"):
        api.deserialize_project_record(malformed)
    malformed = deepcopy(payload)
    del malformed["modules"][0]["functions"][0]["return_value_status"]
    with pytest.raises(KeyError, match="return_value_status"):
        api.deserialize_project_record(malformed)
    malformed = deepcopy(payload)
    malformed["schema_version"] = 4
    with pytest.raises(ValueError, match="schema"):
        api.deserialize_project_record(malformed)


def test_previous_cache_schema_is_reanalyzed(tmp_path: Path) -> None:
    """A pre-C12 raw cache cannot supply invented defaults for the new facts.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory receiving the incompatible cache.

    """
    _extract(tmp_path, "def function():\n    return None\n")
    api.analyze_project(tmp_path, skip_dynamic=True)
    cache_path = tmp_path / CACHE_FILE_NAME
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert CACHE_SCHEMA_VERSION == 11
    payload["empreinte"]["version_schema"] = 8
    for module in payload["modules"].values():
        for function in module["functions"]:
            del function["return_value_status"]
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    project = api.analyze_project(tmp_path, skip_dynamic=True)
    assert project.modules[0].from_cache is False
    assert project.modules[0].functions[0].return_value_status is api.ReturnValueStatus.PROVEN_ABSENT


def test_review_type_members_and_previous_inventory_cache_are_recomputed(tmp_path: Path) -> None:
    """Class-object members are implicit too, and caches from the former inference are rejected.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory receiving the stale inventory cache.

    """
    _extract(tmp_path, "class Container:\n    pass\n")
    project = api.analyze_project(tmp_path, skip_dynamic=True)
    inventory = project.modules[0].classes[0].effective_attribute_inventory
    assert inventory is not None
    assert {"__name__", "__mro__", "__dict__", "__str__"} <= set(inventory)
    assert "legacy" not in inventory

    cache_path = tmp_path / CACHE_FILE_NAME
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["empreinte"]["version_schema"] == CACHE_SCHEMA_VERSION == 11
    payload["empreinte"]["version_schema"] = 9
    for module in payload["modules"].values():
        module["classes"][0]["attribute_inventory"] = ["stale_inventory"]
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    project = api.analyze_project(tmp_path, skip_dynamic=True)
    module = project.modules[0]
    assert not module.from_cache
    assert "stale_inventory" not in module.classes[0].effective_attribute_inventory
    assert {"__name__", "__mro__"} <= set(module.classes[0].effective_attribute_inventory)


@pytest.mark.parametrize(
    ("prefix", "parameters", "body", "name", "resolved"),
    [
        ("", "", "error = ValueError()\n    raise error", "error", False),
        ("", "error", "raise error", "error", False),
        ("def make_error():\n    return ValueError()\n", "", "raise make_error()", "make_error", False),
        ("", "ValueError", "raise ValueError()", "ValueError", False),
        ("def ValueError():\n    return KeyError()\n", "", "raise ValueError()", "ValueError", False),
        ("", "", "raise ValueError()", "ValueError", True),
        ("", "", "raise ValueError", "ValueError", True),
        ("class LocalError(ValueError):\n    pass\n", "", "raise LocalError()", "LocalError", True),
        ("from builtins import ValueError as Invalid\n", "", "raise Invalid()", "Invalid", False),
        ("from builtins import ValueError\n", "", "raise ValueError()", "ValueError", True),
        ("import builtins as native\n", "", "raise native.ValueError()", "ValueError", True),
        ("import builtins as native\n", "native", "raise native.ValueError()", "native.ValueError", False),
        ("", "", "raise ValueError()()", "ValueError", False),
    ],
)
def test_review2_exception_type_resolution_is_not_identifier_validation(
    tmp_path: Path, prefix: str, parameters: str, body: str, name: str, *, resolved: bool
) -> None:
    """Only established class bindings provide type facts; names of instances and factories do not.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    prefix : str
        Module declarations controlling the visible exception bindings.
    parameters : str
        Function parameter declarations that may shadow those bindings.
    body : str
        Function implementation containing the raise statement.
    name : str
        Expected exception spelling retained by extraction.
    resolved : bool
        Expected type-resolution status.

    """
    module = _extract(tmp_path, f"{prefix}\ndef operation({parameters}):\n    {body}\n")
    operation = next(function for function in module.functions if function.qualified_name == "module.operation")
    exception = operation.exceptions[0]
    assert exception.exception_type == name
    assert exception.exception_type_resolved is resolved
    assert operation.exceptions_confidence is api.Confidence.EXPLICIT


def test_review2_propagation_preserves_distinct_type_resolution_facts(tmp_path: Path) -> None:
    """Equal textual names do not merge an unresolved expression with a proven exception type.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory containing the caller and its two callees.

    """
    _extract(
        tmp_path,
        "def unresolved(ValueError):\n    raise ValueError()\n"
        "def known():\n    raise ValueError()\n"
        "def operation():\n    unresolved(None)\n    known()\n",
    )
    project = api.analyze_project(tmp_path, skip_dynamic=True, write_cache=False)
    operation = next(function for function in project.modules[0].functions if function.qualified_name == "module.operation")
    assert {(exception.exception_type_resolved, exception.propagation_depth) for exception in operation.exceptions} == {
        (False, 1),
        (True, 1),
    }


@pytest.mark.parametrize(
    "source",
    [
        "def operation[ValueError]():\n    raise ValueError()\n",
        "class Container[ValueError]:\n    def operation(self):\n        raise ValueError()\n",
    ],
)
def test_review2_type_parameters_do_not_prove_builtin_exception_identity(tmp_path: Path, source: str) -> None:
    """Generic function and class parameters also shadow the apparent builtin class name.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    source : str
        Generic definition whose type parameter shadows an exception class name.

    """
    module = _extract(tmp_path, source)
    operation = next(api.iter_functions([module]))
    assert not operation.exceptions[0].exception_type_resolved


@pytest.mark.parametrize("future", [False, True])
@pytest.mark.parametrize(
    ("definition", "complete"),
    [
        ('def operation(self, value=locals().setdefault("legacy", 1)):\n        pass', False),
        ('def operation(self, *, value=locals().setdefault("legacy", 1)):\n        pass', False),
        ("def operation(self, value=(legacy := 1)):\n        pass", False),
        ('def operation(self, value=lambda: locals().setdefault("legacy", 1)):\n        pass', True),
        ('def operation(self, value=lambda captured=locals().setdefault("legacy", 1): captured):\n        pass', False),
        ("def operation(self, value=1):\n        pass", True),
    ],
)
def test_review2_definition_time_namespace_effects_are_not_method_body_facts(
    tmp_path: Path, definition: str, *, future: bool, complete: bool
) -> None:
    """Defaults remain eager with future annotations, and inner deferred bodies do not mutate class locals.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    definition : str
        Method definition containing the default expression being inspected.
    future : bool
        Whether the module enables stringized annotations.
    complete : bool
        Expected completeness of the class member inventory and binding sequence.

    """
    prefix = "from __future__ import annotations\n" if future else ""
    module = _extract(tmp_path, f"{prefix}class Container:\n    {definition}\nclass Other:\n    pass\n")
    classes = {record.qualified_name: record for record in module.classes}
    assert (classes["module.Container"].attribute_inventory is not None) is complete
    assert (classes["module.Container"].class_bindings is not None) is complete
    assert classes["module.Other"].attribute_inventory is not None


@pytest.mark.parametrize("future", [False, True])
def test_review2_annotations_follow_their_definition_evaluation_scope(tmp_path: Path, *, future: bool) -> None:
    """Stringized annotations do not execute a class namespace mutation at definition time.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory.
    future : bool
        Whether annotations are stored as deferred strings.

    """
    prefix = "from __future__ import annotations\n" if future else ""
    module = _extract(
        tmp_path,
        f'{prefix}class Container:\n    def operation(self, value: locals().setdefault("legacy", 1)):\n        pass\n',
    )
    assert (module.classes[0].attribute_inventory is not None) is future


def test_review2_module_default_namespace_effects_invalidate_closed_facts(tmp_path: Path) -> None:
    """A module-level default runs in the module namespace, without executing the extracted code.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory containing the module-level default.

    """
    module = _extract(
        tmp_path,
        'def setup(value=globals().setdefault("injected", 1)):\n    pass\n'
        "class Container:\n    pass\ndef operation():\n    raise ValueError()\n",
    )
    assert module.classes[0].attribute_inventory is None
    operation = next(function for function in module.functions if function.qualified_name == "module.operation")
    assert not operation.exceptions[0].exception_type_resolved


def test_review2_new_facts_roundtrip_validate_and_invalidate_previous_cache(tmp_path: Path) -> None:
    """Missing or malformed type/binding evidence cannot be restored as a closed negative proof.

    Parameters
    ----------
    tmp_path : Path
        Temporary project directory receiving serialized facts and the stale cache.

    """
    _extract(
        tmp_path,
        "class Container:\n    def operation(self):\n        raise ValueError()\n    operation = None\n"
        "def unknown(error):\n    raise error\n",
    )
    project = api.analyze_project(tmp_path, skip_dynamic=True)
    payload = json.loads(api.serialize_project(project))
    restored = api.deserialize_project_record(deepcopy(payload))
    assert payload["schema_version"] == 6
    owner = restored.modules[0].classes[0]
    assert owner.class_bindings == [api.ClassBinding("operation", 4, is_opaque=False)]
    assert owner.methods[0].exceptions[0].exception_type_resolved
    assert not restored.modules[0].functions[0].exceptions[0].exception_type_resolved
    for value in (None, 1, "true"):
        invalid = deepcopy(payload)
        invalid["modules"][0]["functions"][0]["exceptions"][0]["exception_type_resolved"] = value
        with pytest.raises(ValueError, match="exception_type_resolved"):
            api.deserialize_project_record(invalid)
    invalid = deepcopy(payload)
    del invalid["modules"][0]["functions"][0]["exceptions"][0]["exception_type_resolved"]
    with pytest.raises(KeyError, match="exception_type_resolved"):
        api.deserialize_project_record(invalid)
    for value in (False, "operation", [False]):
        invalid = deepcopy(payload)
        invalid["modules"][0]["classes"][0]["class_bindings"] = value
        with pytest.raises(ValueError, match="class_bindings"):
            api.deserialize_project_record(invalid)
    for field, value in (("name", "not a name"), ("line_start", True), ("is_opaque", 1)):
        invalid = deepcopy(payload)
        invalid["modules"][0]["classes"][0]["class_bindings"][0][field] = value
        with pytest.raises(ValueError, match=field):
            api.deserialize_project_record(invalid)
    invalid = deepcopy(payload)
    del invalid["modules"][0]["classes"][0]["class_bindings"]
    with pytest.raises(KeyError, match="class_bindings"):
        api.deserialize_project_record(invalid)

    cache_path = tmp_path / CACHE_FILE_NAME
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached["empreinte"]["version_schema"] == 11
    cached["empreinte"]["version_schema"] = 10
    for module in cached["modules"].values():
        del module["classes"][0]["class_bindings"]
        del module["functions"][0]["exceptions"][0]["exception_type_resolved"]
    cache_path.write_text(json.dumps(cached), encoding="utf-8")
    refreshed = api.analyze_project(tmp_path, skip_dynamic=True)
    assert not refreshed.modules[0].from_cache
    warm = api.analyze_project(tmp_path, skip_dynamic=True)
    assert warm.modules[0].from_cache
    assert warm.modules[0].classes[0].class_bindings == owner.class_bindings
    assert not warm.modules[0].functions[0].exceptions[0].exception_type_resolved
