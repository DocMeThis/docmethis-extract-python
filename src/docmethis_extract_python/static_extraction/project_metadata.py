# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
import configparser
import logging
import re
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

logger = logging.getLogger(__name__)

# Python files carrying the package version (numpy, dateutil, httpx, ...)
VERSION_FILE_NAMES: tuple[str, ...] = ("version.py", "__version__.py", "_version.py")

# Directories to skip while looking for packages
EXCLUDED_DIRECTORIES: frozenset[str] = frozenset(
    {
        "tests",
        "test",
        "docs",
        "doc",
        "examples",
        "example",
        "build",
        "dist",
        "vendor",
        "third_party",
    }
)


@dataclass(frozen=True)
class ProjectMetadata:

    identifier_name: str
    version: str = ""


def extract_metadata(root: Path) -> ProjectMetadata:
    identifier_name: str | None = None
    version: str | None = None

    for n, v in _sources(root):
        identifier_name = identifier_name or n
        version = version or v
        if identifier_name and version:
            break

    return ProjectMetadata(identifier_name=identifier_name or root.name, version=version or "")


def _sources(root: Path) -> Iterator[tuple[str | None, str | None]]:
    yield _read_pyproject(root / "pyproject.toml")
    yield _read_setup_cfg(root / "setup.cfg")
    yield _read_pkginfo(root)
    yield _read_setup_py(root / "setup.py")
    yield _read_file_version(root)
    yield _read_init_package(root)


def _read_pyproject(source_path: Path) -> tuple[str | None, str | None]:
    if not source_path.is_file():
        return None, None

    try:
        with source_path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError:
        logger.warning("Invalid pyproject.toml: %s", source_path)
        return None, None

    project_record = data.get("project", {})
    identifier_name = project_record.get("name") or None
    # A missing version for dynamic = ["version"] yields None so the cascade continues.
    version = project_record.get("version") or None

    return identifier_name, version


def _read_setup_cfg(source_path: Path) -> tuple[str | None, str | None]:
    if not source_path.is_file():
        return None, None

    config = configparser.ConfigParser()

    try:
        config.read(str(source_path), encoding="utf-8")
    except configparser.Error:
        return None, None

    if not config.has_section("metadata"):
        return None, None

    identifier_name = config.get("metadata", "name", fallback=None) or None
    version = config.get("metadata", "version", fallback=None) or None

    return identifier_name, version


def _read_pkginfo(root: Path) -> tuple[str | None, str | None]:
    candidates = [root / "PKG-INFO", *root.glob("*.egg-info/PKG-INFO")]

    for source_path in candidates:
        if not source_path.is_file():
            continue

        try:
            payload = source_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        identifier_name: str | None = None
        version: str | None = None

        for source_line in payload.splitlines():
            if source_line.startswith("Name:"):
                identifier_name = source_line[5:].strip() or None

            elif source_line.startswith("Version:"):
                version = source_line[8:].strip() or None

        if identifier_name or version:
            return identifier_name, version

    return None, None


def _read_setup_py(source_path: Path) -> tuple[str | None, str | None]:
    if not source_path.is_file():
        return None, None

    try:
        payload = source_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None, None

    name_match = re.search(r'name\s*=\s*["\']([^"\']+)["\']', payload)
    version_match = re.search(r'version\s*=\s*["\']([^"\']+)["\']', payload)

    identifier_name = name_match.group(1) if name_match else None
    version = version_match.group(1) if version_match else None

    return identifier_name, version


def _read_file_version(root: Path) -> tuple[str | None, str | None]:
    for package_dir in _find_packages(root):
        for file_name in VERSION_FILE_NAMES:
            source_path = package_dir / file_name
            if not source_path.is_file():
                continue

            version = _extract_version_ast(source_path)
            if version:
                return None, version

    return None, None


def _read_init_package(root: Path) -> tuple[str | None, str | None]:
    for package_dir in _find_packages(root):
        source_path = package_dir / "__init__.py"
        if not source_path.is_file():
            continue

        version = _extract_version_ast(source_path)
        if version:
            return None, version

    return None, None


def _find_packages(root: Path) -> list[Path]:
    return [
        d
        for d in sorted(root.iterdir())
        if d.is_dir() and d.name not in EXCLUDED_DIRECTORIES and not d.name.startswith(".") and (d / "__init__.py").exists()
    ]


def _extract_version_ast(source_path: Path) -> str | None:
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return None

    for syntax_node in ast.walk(tree):
        if not isinstance(syntax_node, ast.Assign):
            continue

        for target_symbol in syntax_node.targets:
            if (
                isinstance(target_symbol, ast.Name)
                and target_symbol.id in ("__version__", "version", "VERSION")
                and isinstance(syntax_node.value, ast.Constant)
                and isinstance(syntax_node.value.value, str)
            ):
                return syntax_node.value.value

    return None
