"""Docstrings render as written in the API reference.

pdoc reads docstrings as Markdown with Google-style sections: a line of letters
and spaces ending in a colon, followed by an indented block, becomes a section.
Two things then go wrong with no sign of it in the source. An indented block under
any other line that ends in a colon is folded into that line's paragraph, and two
asterisks used for multiplication turn the text between them into italics.
"""

import importlib
import inspect
import pkgutil
import re

import reactions

SECTION = re.compile(r"[A-Z][A-Z a-z]+:")
ITALICS = re.compile(r"\*(?=\S)[^*]*?\S\*")


def collect():
    """(name, docstring) for the package's modules, classes, functions and methods."""
    objects = [("reactions", reactions)]
    for info in pkgutil.iter_modules(reactions.__path__):
        module = importlib.import_module(f"reactions.{info.name}")
        objects.append((module.__name__, module))
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
                continue
            objects.append((f"{module.__name__}.{name}", obj))
            if inspect.isclass(obj):
                for attr, member in vars(obj).items():
                    if attr.startswith("_") and attr != "__init__":
                        continue
                    member = member.fget if isinstance(member, property) else member
                    member = getattr(member, "__func__", member)
                    if callable(member):
                        objects.append((f"{module.__name__}.{name}.{attr}", member))
    found, seen = [], set()
    for name, obj in objects:
        doc = inspect.getdoc(obj)
        if doc and doc not in seen:
            seen.add(doc)
            found.append((name, doc))
    return found


DOCSTRINGS = collect()


def prose(doc):
    """The docstring without its code, which pdoc shows as written."""
    doc = re.sub(r"```.*?```", "", doc, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", doc)


def indent(line):
    return len(line) - len(line.lstrip())


def test_every_module_class_and_function_is_checked():
    assert len(DOCSTRINGS) > 100


def test_no_indented_block_is_folded_into_a_paragraph():
    folded = []
    for name, doc in DOCSTRINGS:
        lines = prose(doc).splitlines()
        for line, following in zip(lines, lines[1:]):
            if (line.rstrip().endswith(":") and following.strip()
                    and indent(following) > indent(line)
                    and not SECTION.fullmatch(line.strip())):
                folded.append(f"{name}: {line.strip()}")
    assert folded == []


def test_no_asterisks_turn_into_italics():
    italic = [f"{name}: {match.group(0)}"
              for name, doc in DOCSTRINGS
              for paragraph in re.split(r"\n\s*\n", prose(doc))
              for match in ITALICS.finditer(paragraph)]
    assert italic == []
