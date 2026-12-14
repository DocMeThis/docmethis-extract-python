# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"""Project exception imports require real class proofs and retain lexical scope guards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from docmethis_extract_python import api

if TYPE_CHECKING:
    from pathlib import Path


def _project(root: Path, modules: dict[str, str], *, write_cache: bool = False) -> api.ProjectRecord:
    """Create a temporary project from source strings and analyze it without dynamic execution.

    Parameters
    ----------
    root : Path
        Temporary project directory.
    modules : dict[str, str]
        Relative module paths mapped to their source text.
    write_cache : bool
        Whether analysis may write its cache to the project.

    Returns
    -------
    api.ProjectRecord
        Static analysis of the supplied modules.

    """
    for name, source in modules.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return api.analyze_project(root, skip_dynamic=True, write_cache=write_cache)


def _operation(project: api.ProjectRecord, name: str = "shop.orders.operation") -> api.FunctionRecord:
    return next(function for function in api.iter_functions(project.modules) if function.qualified_name == name)


def test_project_imports_reexports_and_cross_module_bases_resolve_before_propagation(tmp_path: Path) -> None:
    """Explicit project classes and bare reraises are proven without importing application modules."""
    project = _project(
        tmp_path,
        {
            "shop/__init__.py": "from .catalog import ProductNotFound, OutOfStockError\n",
            "shop/errors.py": "class ProductNotFound(LookupError):\n    pass\nclass StockBaseError(RuntimeError):\n    pass\n",
            "shop/catalog.py": (
                "from .errors import ProductNotFound, StockBaseError\n"
                "class OutOfStockError(StockBaseError):\n    pass\n"
                "class Catalog:\n    def find(self):\n        raise ProductNotFound('missing')\n"
                "raise AssertionError('must not execute this module')\n"
            ),
            "shop/orders.py": """from shop.catalog import ProductNotFound, OutOfStockError

def operation(missing: bool):
    if missing:
        raise ProductNotFound("missing")
    raise OutOfStockError("stock")

def reraised():
    try:
        operation(True)
    except ProductNotFound:
        raise

def caught():
    try:
        operation(True)
    except ProductNotFound:
        pass
    except OutOfStockError:
        pass

def caller():
    operation(True)
""",
            "shop/public.py": "from . import ProductNotFound\ndef operation():\n    raise ProductNotFound('public')\n",
        },
    )
    operation = _operation(project)
    assert {exception.exception_type for exception in operation.exceptions} == {"ProductNotFound", "OutOfStockError"}
    assert all(exception.exception_type_resolved for exception in operation.exceptions)
    assert _operation(project, "shop.catalog.Catalog.find").exceptions[0].exception_type_resolved
    local_reraises = [exception for exception in _operation(project, "shop.orders.reraised").exceptions if exception.is_reraise]
    assert local_reraises
    assert all(exception.exception_type_resolved for exception in local_reraises)
    assert not _operation(project, "shop.orders.caught").exceptions
    caller = _operation(project, "shop.orders.caller")
    assert {(exception.exception_type, exception.propagation_depth) for exception in caller.exceptions} == {
        ("ProductNotFound", 1),
        ("OutOfStockError", 1),
    }
    assert all(exception.exception_type_resolved for exception in caller.exceptions)
    assert _operation(project, "shop.public.operation").exceptions[0].exception_type_resolved
    previous = api.serialize_project(project)
    api.build_callgraph(project)
    assert api.serialize_project(project) == previous
    api.apply_project_passes(project)
    assert api.serialize_project(project) == previous


@pytest.mark.parametrize(
    ("prefix", "parameters", "body"),
    [
        ("from .catalog import ProductNotFound\n", "ProductNotFound", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound\nProductNotFound = ValueError\n", "", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound\n", "", "ProductNotFound = ValueError\n    raise ProductNotFound()"),
        ("if enabled:\n    from .catalog import ProductNotFound\n", "", "raise ProductNotFound()"),
        ("from external import ProductNotFound\n", "", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound as Missing\n", "", "raise Missing()"),
        ("from . import catalog\n", "", "raise catalog.ProductNotFound()"),
        ("from .catalog import *\n", "", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound\nglobals()['ProductNotFound'] = ValueError\n", "", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound\ndef setup(value=globals()):\n    pass\n", "", "raise ProductNotFound()"),
        ("from .catalog import ProductNotFound\n", "", "globals()['ProductNotFound'] = ValueError\n    raise ProductNotFound()"),
    ],
)
def test_unproven_or_shadowed_imports_remain_unresolved(tmp_path: Path, prefix: str, parameters: str, body: str) -> None:
    """An imported-looking spelling is never sufficient proof in a shadowed or unsupported scope."""
    project = _project(
        tmp_path,
        {
            "shop/__init__.py": "",
            "shop/catalog.py": "class ProductNotFound(LookupError):\n    pass\n",
            "shop/orders.py": f"{prefix}\ndef operation({parameters}):\n    {body}\n",
        },
    )
    exceptions = _operation(project).exceptions
    assert exceptions
    assert not exceptions[0].exception_type_resolved


@pytest.mark.parametrize(
    "definition",
    [
        "class ProductNotFound:\n    pass\n",
        "def ProductNotFound():\n    return ValueError()\n",
        "@decorate\nclass ProductNotFound(LookupError):\n    pass\n",
        "class ProductNotFound(LookupError, metaclass=Meta):\n    pass\n",
        "class ProductNotFound(LookupError):\n    def __new__(cls):\n        return ValueError()\n",
        "class ProductNotFound(LookupError):\n    pass\nProductNotFound = ValueError\n",
        "if enabled:\n    class ProductNotFound(LookupError):\n        pass\n",
        "class ProductNotFound(LookupError):\n    pass\nglobals()['ProductNotFound'] = ValueError\n",
        "class ProductNotFound[LookupError](LookupError):\n    pass\n",
        "from .orders import ProductNotFound\n",
    ],
)
def test_imported_provider_requires_a_closed_exception_class(tmp_path: Path, definition: str) -> None:
    """Factories, dynamic providers and cycles do not establish an exception-class binding."""
    project = _project(
        tmp_path,
        {
            "shop/__init__.py": "",
            "shop/catalog.py": definition,
            "shop/orders.py": "from .catalog import ProductNotFound\ndef operation():\n    raise ProductNotFound()\n",
        },
    )
    assert not _operation(project).exceptions[0].exception_type_resolved


def test_class_type_parameters_still_shadow_imported_exception_bindings(tmp_path: Path) -> None:
    project = _project(
        tmp_path,
        {
            "shop/__init__.py": "",
            "shop/catalog.py": "class ProductNotFound(LookupError):\n    pass\n",
            "shop/orders.py": "from .catalog import ProductNotFound\nclass Container[ProductNotFound]:\n"
            "    class Nested:\n        def operation(self):\n            raise ProductNotFound()\n",
        },
    )
    function = _operation(project, "shop.orders.Container.Nested.operation")
    assert not function.exceptions[0].exception_type_resolved


def test_warm_cache_and_revoked_provider_proofs_are_recomputed(tmp_path: Path) -> None:
    modules = {
        "shop/__init__.py": "",
        "shop/catalog.py": "class ProductNotFound(LookupError):\n    pass\n",
        "shop/orders.py": "from .catalog import ProductNotFound\ndef operation():\n    raise ProductNotFound()\n",
    }
    cold = _project(tmp_path, modules, write_cache=True)
    warm = api.analyze_project(tmp_path, skip_dynamic=True, write_cache=False)
    assert _operation(cold).exceptions[0].exception_type_resolved
    assert _operation(warm).exceptions[0].exception_type_resolved
    (tmp_path / "shop/catalog.py").write_text("class ProductNotFound:\n    pass\n", encoding="utf-8")
    api.apply_project_passes(cold)
    assert not _operation(cold).exceptions[0].exception_type_resolved
    changed = api.analyze_project(tmp_path, skip_dynamic=True, write_cache=False)
    assert not _operation(changed).exceptions[0].exception_type_resolved


def test_same_spelling_in_another_module_is_not_an_exception_proof(tmp_path: Path) -> None:
    project = _project(
        tmp_path,
        {
            "shop/__init__.py": "",
            "shop/catalog.py": "class ProductNotFound(LookupError):\n    pass\n",
            "shop/plain.py": "class ProductNotFound:\n    pass\n",
            "shop/orders.py": "from .catalog import ProductNotFound\ndef operation():\n    raise ProductNotFound()\n",
            "shop/other.py": "from .plain import ProductNotFound\ndef operation():\n    raise ProductNotFound()\n",
        },
    )
    assert _operation(project).exceptions[0].exception_type_resolved
    assert not _operation(project, "shop.other.operation").exceptions[0].exception_type_resolved
