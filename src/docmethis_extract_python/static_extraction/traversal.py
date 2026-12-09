# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Traverse a project and recursively discover Python files.\n\nHandle exclusion patterns (DEC-002), test files, .pyi stubs, and module-name\nresolution.\n\nIteration 8 (phase 4) - import classification:\n``classify_imports`` enriches each ``ImportRecord`` with:\n- ``classification``: "stdlib" | "third_party" | "local"\n- ``is_unused``: True when the imported name never appears in the module.'

from __future__ import annotations

import ast
import fnmatch
import logging
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from docmethis_extract_python.static_extraction.configuration import ConfigurationDocmethis
    from docmethis_extract_python.static_extraction.models import ImportRecord, ProjectRecord

from docmethis_extract_python.static_extraction.ast_parser import parse_file
from docmethis_extract_python.static_extraction.models import Visibility

logger = logging.getLogger(__name__)

EXTENSIONS_PYTHON: frozenset[str] = frozenset({".py", ".pyw", ".pyi"})

TEST_FILE_NAMES: frozenset[str] = frozenset({"conftest.py"})

TEST_FILE_PREFIXES: tuple[str, ...] = ("test_", "tests_")

TEST_FILE_SUFFIXES: tuple[str, ...] = ("_test.py", "_tests.py")

TEST_DIRECTORIES: tuple[str, ...] = ("tests", "test")


def discover_files(root: Path, configuration: ConfigurationDocmethis) -> list[Path]:
    'Recursively discover Python files below *root*.\n\nApply default and configured exclusion patterns. Return sorted absolute paths.\n\nParameters\n----------\n\nroot : Path\n    The root directory from which the recursive discovery of Python files begins.\n\nconfiguration : ConfigurationDocmethis\n    The configuration object that supplies the exclusion patterns to apply during discovery.\n\nReturns\n-------\nlist[Path]\n    A list of absolute Path objects for the discovered Python files, sorted in ascending order.'
    root = root.resolve()
    patterns = configuration.all_exclusion_patterns
    git_files = _git_files(root)
    candidates = git_files if git_files is not None else root.rglob("*")
    files: list[Path] = []

    for source_path in candidates:
        if not source_path.is_file():
            continue

        if source_path.suffix not in EXTENSIONS_PYTHON:
            continue

        if _is_excluded(source_path, root, patterns):
            continue

        files.append(source_path.resolve())

    files.sort()
    return files


def _git_files(root: Path) -> list[Path] | None:
    'Return Git-tracked and non-ignored files below ``root``, or ``None`` outside Git.\n\nParameters\n----------\n\nroot : Path\n    Accepts a root filesystem path under which Git-tracked and non-ignored files are enumerated. Returns the list of such file\n    paths, or None when Git is unavailable, the path is outside a Git repository, or Git invocation fails.\n\nReturns\n-------\nlist[Path] | None\n    Returns a list of paths for Git-tracked and non-ignored files below root. Returns None when Git is not found, when root is\n    outside a Git repository, or when a Git command fails or times out.'
    git = shutil.which("git")
    if git is None:
        return None

    try:
        repository = subprocess.run(  # noqa: S603 - executable is resolved from PATH; arguments are not shell-interpreted.
            [git, "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            check=True,
            timeout=5,
        )
        repository_root = Path(os.fsdecode(repository.stdout).strip()).resolve()
        relative_root = root.relative_to(repository_root)
        pathspec = "." if not relative_root.parts else relative_root.as_posix()
        result = subprocess.run(  # noqa: S603 - executable is resolved from PATH; arguments are not shell-interpreted.
            [
                git,
                "-C",
                str(repository_root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--full-name",
                "-z",
                "--",
                pathspec,
            ],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    return [repository_root / os.fsdecode(path) for path in result.stdout.split(b"\0") if path]


def _is_excluded(source_path: Path, root: Path, patterns: tuple[str, ...]) -> bool:
    "Check whether *path* matches an exclusion pattern.\n\nPatterns ending in ``/`` are tested against each relative-path component. Other patterns are tested against the file name\nonly.\n\nParameters\n----------\n\nsource_path : Path\n    Path to the file or directory to test against the exclusion patterns.\n\npatterns : tuple[str, ...]\n    Tuple of exclusion patterns. Patterns ending in '/' are matched against each component of the relative path; all other\n    patterns are matched against the file name only."
    relative_path = source_path.relative_to(root)
    parts = relative_path.parts
    file_name = source_path.name

    for pattern in patterns:
        if pattern.endswith("/"):
            # Directory pattern: check whether any path component matches.
            pattern_sans_slash = pattern.rstrip("/")
            for part in parts[:-1]:  # Exclude the file name.
                if fnmatch.fnmatch(part, pattern_sans_slash):
                    return True

        elif fnmatch.fnmatch(file_name, pattern):
            return True

    return False


def is_test_file(source_path: Path, root: Path) -> bool:
    'Determine whether a file is a test file.\n\nA file is considered a test when:\n- Its name starts with ``test_`` or ends with ``_test.py``/``_tests.py``.\n- It is ``conftest.py``.\n- It is inside a ``tests/`` or ``test/`` directory.\n\nParameters\n----------\n\nsource_path : Path\n    Path to the file to inspect for test-file characteristics.'
    identifier_name = source_path.name

    if identifier_name in TEST_FILE_NAMES:
        return True

    if identifier_name.startswith(TEST_FILE_PREFIXES) or identifier_name.endswith(TEST_FILE_SUFFIXES):
        return True

    relative_path = source_path.relative_to(root)
    return any(part in TEST_DIRECTORIES for part in relative_path.parts[:-1])


def is_stub_file(source_path: Path) -> bool:
    'Determine whether a file is a type stub (.pyi).\n\nParameters\n----------\n\nsource_path : Path\n    Path to the file to check for whether it is a type stub.'
    return source_path.suffix == ".pyi"


def resolve_module_name(source_path: Path, root: Path) -> str:
    'Resolve the dotted module name from a file path.\n\nParameters\n----------\n\nroot : Path\n    Root directory of the project, used to compute the module-relative path.\n\nReturns\n-------\nstr\n    The dotted module name derived from the path relative to the project root.'
    relative_path = source_path.relative_to(root)
    parts = list(relative_path.with_suffix("").parts)

    # __init__ corresponds to the parent package, not an __init__ module.
    if parts and parts[-1] == "__init__":
        parts.pop()

    return ".".join(parts) if parts else source_path.stem


# ---------------------------------------------------------------------------
# Classification des imports (it.8 phase 4)
# ---------------------------------------------------------------------------

# Standard-library module names (Python 3.10+).
_STDLIB_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names)

# Regex to extract the raw package name from a PEP 508 dependency.
# Examples: "httpx>=0.28,<1.0" -> "httpx"; "httpx[http2]>=0" -> "httpx".
_DEP_NAME_RE = re.compile(r"^([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)")


def _load_third_party_dependencies(project_root: Path) -> frozenset[str]:
    'Load third-party package names declared in pyproject.toml.\n\nRead ``[project].dependencies`` and ``[dependency-groups].*``. Normalize names to lowercase with hyphens replaced by\nunderscores (PEP 503/625). Return an empty frozenset when pyproject.toml is missing or unreadable.\n\nParameters\n----------\n\nproject_root : Path\n    Root directory of the project whose pyproject.toml is scanned for third-party dependencies.\n\nReturns\n-------\nfrozenset[str]\n    A frozenset of normalized third-party dependency names declared in pyproject.toml, with each name lowercased and hyphens\n    replaced by underscores. Returns an empty frozenset if pyproject.toml is missing, unreadable, or contains no matching\n    dependencies.'
    pyproject = project_root / "pyproject.toml"
    if not pyproject.is_file():
        logger.debug("pyproject.toml absent in %s - third-party classification disabled.", project_root)
        return frozenset()
    try:
        with pyproject.open("rb") as f:
            data = tomllib.load(f)
    except Exception:  # noqa: BLE001
        logger.warning("Unable to read pyproject.toml in %s - third-party classification disabled.", project_root)
        return frozenset()

    raw_dependencies: list[str] = list(data.get("project", {}).get("dependencies", []))
    for group_deps in data.get("dependency-groups", {}).values():
        for dep in group_deps:
            if isinstance(dep, str):
                raw_dependencies.append(dep)
            elif isinstance(dep, dict) and "include-group" not in dep:
                # PEP 735 dict-form sans include-group
                raw_dependencies.append(str(dep))

    names: set[str] = set()
    for raw_dependency in raw_dependencies:
        m = _DEP_NAME_RE.match(raw_dependency.strip())
        if m:
            names.add(m.group(1).lower().replace("-", "_"))
    return frozenset(names)


def _collect_used_names(source_path: Path) -> frozenset[str]:
    'Return the identifiers (``ast.Name.id``) used in the file.\n\nWalk the complete AST iteratively. Import aliases are not ``ast.Name`` nodes (they are stored as strings in\n``alias.name``/``alias.asname``), so names introduced by imports do not skew the result.\n\nParameters\n----------\n\nsource_path : Path\n    Path to the Python source file whose AST will be walked to collect used identifier names.'
    tree = parse_file(source_path)
    if tree is None:
        return frozenset()
    return frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))


def _imported_local_name(imp: ImportRecord) -> str:
    'Return the name introduced into the local scope by an ImportRecord.\n\n- ``import X [as Z]`` -> ``Z`` when aliased, otherwise the first segment of ``X``\n- ``from X import Y [as Z]`` -> ``Z`` when aliased, otherwise ``Y``\n\nPrecondition: star imports (``imp.name == "*"``) are filtered upstream\nand must not be passed to this function.\n\nParameters\n----------\n\nimp : ImportRecord\n    The ImportRecord to inspect. Must not be a star import (name == \'*\'), as those are filtered upstream.'
    return imp.alias or imp.name or imp.module.split(".")[0]


def _classify_import(imp: ImportRecord, third_party: frozenset[str]) -> str:
    'Return an ImportRecord classification: "stdlib" | "third_party" | "local".\n\nParameters\n----------\n\nimp : ImportRecord\n    The ImportRecord to classify based on its module path.\n\nthird_party : frozenset[str]\n    A frozenset of normalized third-party package names used to determine whether an import\'s root module belongs to a\n    third-party dependency.\n\nReturns\n-------\nstr\n    Return an ImportRecord classification: \'stdlib\', \'third_party\', or \'local\'.'
    # Relative imports are always local.
    if imp.module.startswith("."):
        return "local"

    root = imp.module.split(".")[0]

    if root in _STDLIB_NAMES:
        return "stdlib"

    # Normalize the name for comparison with third-party dependencies (PEP 503).
    if root.lower().replace("-", "_") in third_party:
        return "third_party"

    return "local"


def classify_imports(project_record: ProjectRecord) -> None:
    'Add classification and ``is_unused`` to every project ``ImportRecord``.\n\nClassification :\n- ``"stdlib"``       : root module in ``sys.stdlib_module_names``\n- ``"third_party"``: root module listed in ``[project].dependencies`` in pyproject.toml\n- ``"local"``        : sinon (import relatif ou module interne au projet)\n\n``is_unused`` :\n- ``True`` when the name introduced into local scope appears nowhere else in the module.\n- Star imports (``name == "*"``) always have ``is_unused = False`` because\n  their symbols cannot be resolved statically.\n- ``type_checking_only`` imports (``if TYPE_CHECKING``) never have ``is_unused``\n  because they are used only by the type checker (outside runtime).\n\nLimites connues :\n- Usage detection relies on an identifier appearing as ``ast.Name`` in the AST.\n  Uses in string annotations (``"MyType"``), ``__all__``, or dynamic ``eval()``\n  are not detected, so false positives are possible.\n- Package hierarchy is not considered: ``import pkg.sub`` introduces ``pkg``\n  into scope; when only ``pkg.sub`` is referenced through ``Attribute``,\n  detection sees the ``Name(id="pkg")`` in the attribute chain.\n\nParameters\n----------'
    third_party = _load_third_party_dependencies(project_record.project_root)

    for module in project_record.modules:
        used_names = _collect_used_names(module.file_path)

        for imp in module.imports:
            imp.classification = _classify_import(imp, third_party)

            # Star imports: impossible to analyze statically, never unused.
            if imp.name == "*":
                imp.is_unused = False
                continue

            # TYPE_CHECKING imports: used only by the type checker, never unused.
            if imp.type_checking_only:
                imp.is_unused = False
                continue

            local_name = _imported_local_name(imp)
            imp.is_unused = local_name not in used_names


_VISIBILITY_ORDER: dict[Visibility, int] = {
    Visibility.PUBLIC: 0,
    Visibility.PROTECTED: 1,
    Visibility.PRIVATE: 2,
}


def effective_visibility(module_visibility: Visibility, symbol_visibility: Visibility) -> Visibility:
    'Return the combined visibility of a symbol in its context.\n\nThe most restrictive visibility wins (maximum in the order public < protected < private): a public member of a private\ncontainer is private. The function is associative, so module -> class -> member nesting is safe.\n\nParameters\n----------\n\nmodule_visibility : Visibility\n    The visibility of the module or enclosing context that contains the symbol.'
    return max((module_visibility, symbol_visibility), key=_VISIBILITY_ORDER.__getitem__)
