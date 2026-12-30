"""Test that all public classes and functions have valid docstrings for the doc parser."""

from __future__ import annotations

import ast
import doctest
import importlib
import importlib.util
import inspect
import io
import re
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Import print_docstring from docs/parse/__main__.py
_spec = importlib.util.spec_from_file_location(
    "docs_parse", REPO_ROOT / "docs" / "parse" / "__main__.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
print_docstring = _mod.print_docstring

# Regex for markdown links: [text](path)
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")

# Known broken link patterns (pre-existing issues in the linkifier).
_KNOWN_BROKEN_PATTERNS = [
    "utils/random/Any",
    "api/api/",
    "initializers/Initializer",
    "losses/Loss",
    "../imbalanced-learning",
]


def _iter_public_objects() -> list[tuple[str, Any]]:
    """Return (dotted_name, obj) for every public class and function in river."""
    result: list[tuple[str, Any]] = []
    library = importlib.import_module("river.api")
    for mod_name, mod in inspect.getmembers(library, inspect.ismodule):
        if mod_name.startswith("_"):
            continue
        _iter_module(mod_name, mod, result)
    return result


def _iter_module(prefix: str, mod: types.ModuleType, result: list[tuple[str, Any]]) -> None:
    if not hasattr(mod, "__all__"):
        return
    all_names: list[str] = mod.__all__
    for name, obj in inspect.getmembers(mod):
        if name not in all_names or name.startswith("_"):
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj):
            result.append((f"{prefix}.{name}", obj))
    for name, submod in inspect.getmembers(mod, inspect.ismodule):
        if (
            name in all_names
            and not name.startswith("_")
            and name not in ("tags", "typing", "inspect", "skmultiflow_utils")
        ):
            _iter_module(f"{prefix}.{name}", submod, result)


def _is_broken_link(source_file: Path, target: str) -> bool:
    """Check if a relative markdown link points to a missing file or directory."""
    if target.startswith(("http://", "https://", "#", "mailto:", "/")):
        return False
    target = target.split("#")[0]
    if not target:
        return False
    resolved = (source_file.parent / target).resolve()
    return not (resolved.is_dir() or resolved.is_file() or resolved.with_suffix(".md").is_file())


def test_submodules_define_all() -> None:
    """Every submodule reachable via __all__ must itself define __all__.

    The docs parser walks submodules listed in a module's __all__ and reads
    each submodule's __all__ to find public members. A missing __all__ on a
    reachable submodule crashes the docs build with an AttributeError.
    """
    missing: list[str] = []

    def visit(prefix: str, mod: types.ModuleType) -> None:
        if not hasattr(mod, "__all__"):
            missing.append(prefix)
            return
        for name, submod in inspect.getmembers(mod, inspect.ismodule):
            if (
                name in mod.__all__
                and not name.startswith("_")
                and name not in ("tags", "typing", "inspect", "skmultiflow_utils")
            ):
                visit(f"{prefix}.{name}", submod)

    library = importlib.import_module("river.api")
    for mod_name, mod in inspect.getmembers(library, inspect.ismodule):
        if mod_name.startswith("_") or mod_name == "api":
            continue
        visit(f"river.{mod_name}", mod)

    if missing:
        pytest.fail(
            "The following submodules are exposed via __all__ but do not "
            "define __all__ themselves (the docs build will fail):\n  " + "\n  ".join(missing)
        )


def test_print_docstring() -> None:
    """Every public object's docstring must be parseable by the doc generator."""
    failures = []
    for name, obj in _iter_public_objects():
        try:
            print_docstring(obj=obj, file=io.StringIO())
        except Exception as exc:
            failures.append(f"  {name}: {exc}")
    if failures:
        pytest.fail("Docstring parsing failed for:\n" + "\n".join(failures))


def test_mondrian_trees_are_documented() -> None:
    documented = {name for name, _ in _iter_public_objects()}
    assert {"tree.MondrianTreeClassifier", "tree.MondrianTreeRegressor"} <= documented


def test_doctest_source_and_output_are_separate_markdown_blocks() -> None:
    from river.tree import MondrianTreeClassifier

    markdown = io.StringIO()
    print_docstring(MondrianTreeClassifier, markdown)
    assert "\n```\n\n```\nAccuracy:" in markdown.getvalue()


def test_docstring_section_formatting() -> None:
    section_heading = re.compile(r"^([A-Z][A-Za-z ]+)\n-+$", re.MULTILINE)
    footnote_label = re.compile(r"\[\^[^]]+\]")
    parser = doctest.DocTestParser()
    errors = []

    for path in sorted((REPO_ROOT / "river").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            docstring = ast.get_docstring(node)
            if not docstring:
                continue
            location = f"{path.relative_to(REPO_ROOT)}:{node.body[0].lineno}"
            sections = section_heading.split(docstring)
            for name, content in zip(sections[1::2], sections[2::2], strict=True):
                if name in {"Parameters", "Attributes", "Notes"} and content.strip("\n").startswith(
                    " "
                ):
                    errors.append(f"{location}: align the first line with the {name} heading")
                if name == "Examples" and any(
                    example.indent for example in parser.get_examples(content)
                ):
                    errors.append(f"{location}: align doctest prompts with the Examples heading")
                if name == "References":
                    for line in content.splitlines():
                        label = footnote_label.match(line.lstrip())
                        if label and not line.startswith(f"{label[0]}:"):
                            errors.append(
                                f"{location}: write {label[0]}: at the References heading indentation"
                            )

    if errors:
        pytest.fail("\n".join(errors))


def test_api_md_has_titles() -> None:
    """Every generated API markdown file must start with an H1 title."""
    api_dir = REPO_ROOT / "docs" / "api"
    if not api_dir.exists():
        pytest.skip("docs/api not built yet")
    missing = []
    for md_file in api_dir.rglob("*.md"):
        if not md_file.read_text().startswith("# "):
            missing.append(str(md_file.relative_to(REPO_ROOT)))
    if missing:
        pytest.fail("Missing H1 title in:\n" + "\n".join(missing))


def test_linkified_internal_links_resolve() -> None:
    """Every internal link in linkified markdown must point to an existing file or directory."""
    linkified = REPO_ROOT / "docs" / "linkified"
    if not linkified.exists():
        pytest.skip("docs/linkified not built yet")
    broken = []
    for md_file in sorted(linkified.rglob("*.md")):
        for match in _LINK_RE.finditer(md_file.read_text()):
            link_text, target = match.group(1), match.group(2)
            if _is_broken_link(md_file, target):
                if not any(pat in target for pat in _KNOWN_BROKEN_PATTERNS):
                    rel = md_file.relative_to(REPO_ROOT)
                    broken.append(f"  {rel}: [{link_text}]({target})")
    if broken:
        pytest.fail("Broken internal links:\n" + "\n".join(broken))
