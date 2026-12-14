"""The API reference of the package, read from its docstrings by pdoc.

Nothing here imports Streamlit, so the tests check it on its own. reference()
gives the public names of a module under headings, each with its signature, its
docstring as Markdown and a link to the lines that define it, as the published
API reference has them.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pdoc.doc
import pdoc.docstrings

import reactions

REPOSITORY = "https://github.com/Yuvraj2710/thermodynamic-reactions"
ROOT = Path(reactions.__file__).resolve().parent.parent

# The modules the reference covers, each with a line on what it holds
MODULES = {
    "reactions": "Everything a model needs",
    "reactions.common": "Buffers with published thermodynamic data",
    "reactions.plots": "A figure style, for matplotlib",
}

# The heading of each name, by the module that defines it and, in a module that
# defines names of more than one kind, by its kind
GROUPS = {
    "reactions": "Constants",
    "reactions.core": "Species and components",
    "reactions.stoichiometry": "Reaction strings",
    "reactions.ionic_strength": "Ionic strength",
    "reactions.equilibrium": "Equilibrium constants",
    "reactions.rate_constants": "Rate constants",
    "reactions.activity": "Activity coefficients",
    "reactions.rate_laws": "Rate laws",
    "reactions.reactions": "Reactions and the model",
    "reactions.solver": "Solving and simulating",
    "reactions.analysis": "pH sweeps and titrations",
    "reactions.fitting": "Fitting",
    "reactions.formulation": "Buffer recipes",
    "reactions.simulator": "Column solver",
    "reactions.common": {"variable": "Components and data", "function": "Equilibria"},
    "reactions.plots": {"variable": "Style", "function": "Figures"},
}
OTHER = "Other"

# A value longer than this shows as its type
LONGEST_VALUE = 100


@dataclass(frozen=True)
class Member:
    """A public method or property of a class, or an attribute with a docstring."""

    name: str
    signature: str
    docstring: str = ""


@dataclass(frozen=True)
class Entry:
    """A public name of a module, as the reference page shows it."""

    name: str
    kind: str                                   # "class", "function" or "variable"
    group: str
    signature: str
    docstring: str = ""                         # Markdown
    source: str = ""                            # a link to the lines that define it
    bases: tuple[str, ...] = ()
    members: tuple[Member, ...] = ()
    attributes: tuple[str, ...] = ()            # public attributes with no docstring
    inherited: tuple[tuple[str, tuple[str, ...]], ...] = ()   # each base, its public names

    def matches(self, query: str) -> bool:
        """Whether each word of query is in the name, the heading, the docstring or a member."""
        text = " ".join([self.name, self.group, self.docstring, *self.attributes,
                         *(f"{member.name} {member.docstring}" for member in self.members)])
        text = text.lower()
        return all(word in text for word in query.lower().split())


@dataclass(frozen=True)
class Reference:
    """The public names of a module under their headings, in the order the module has them."""

    module: str
    docstring: str
    groups: tuple[tuple[str, tuple[Entry, ...]], ...]

    @property
    def entries(self) -> list[Entry]:
        return [entry for _, entries in self.groups for entry in entries]

    def search(self, query: str) -> list[tuple[str, list[Entry]]]:
        """The headings and entries that match query; all of them for an empty one."""
        found = [(heading, [entry for entry in entries if entry.matches(query)])
                 for heading, entries in self.groups]
        return [(heading, entries) for heading, entries in found if entries]


_PATHS = re.compile(r"\breactions\.(?:[a-z_]\w*\.)*(?=[A-Za-z_])")


def short(text: str) -> str:
    """text with the package's module paths dropped: reactions.core.Component reads Component."""
    return _PATHS.sub("", text)


def _markdown(doc: pdoc.doc.Doc) -> str:
    return pdoc.docstrings.convert(doc.docstring, "google", doc.source_file).strip()


def _assignment(path: Path, name: str) -> Optional[int]:
    """The line of a module that assigns name, or None."""
    pattern = re.compile(rf"{re.escape(name)}\s*(?::[^=]*)?=(?!=)")
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if pattern.match(line):
            return number
    return None


def _variable_lines(doc: pdoc.doc.Variable, module: str) -> tuple[Optional[Path], Optional[tuple]]:
    """Where a variable is assigned: in module, or else the first module of the package
    that assigns it, as for a name the package imports from one of its modules."""
    package = Path(reactions.__file__).parent
    first = Path(importlib.import_module(module).__file__)
    for path in [first] + sorted(p for p in package.glob("*.py") if p != first):
        line = _assignment(path, doc.name)
        if line is not None:
            return path, (line, line)
    return None, None


def _source(doc: pdoc.doc.Doc, module: str) -> str:
    """A link to the lines that define doc, or "" where they are not in the package."""
    path, lines = doc.source_file, doc.source_lines
    if isinstance(doc, pdoc.doc.Variable):
        # pdoc has no lines for a variable: its assignment gives them
        path, lines = _variable_lines(doc, module)
    if path is None or lines is None:
        return ""
    try:
        relative = Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return ""
    start, end = lines
    anchor = f"L{start}" if start == end else f"L{start}-L{end}"
    return f"{REPOSITORY}/blob/main/{relative}#{anchor}"


def _heading(doc: pdoc.doc.Doc, module: str) -> str:
    """The heading of doc in module. pdoc takes the module of an instance from its class, so
    a variable goes under the module that has it."""
    heading = GROUPS.get(module if isinstance(doc, pdoc.doc.Variable) else doc.taken_from[0], OTHER)
    return heading.get(doc.kind, OTHER) if isinstance(heading, dict) else heading


def _public(name: str) -> bool:
    return not name.startswith("_")


def _variable_signature(doc: pdoc.doc.Variable) -> str:
    value = doc.default_value_str
    if value and len(value) <= LONGEST_VALUE and "\n" not in value:
        return short(f"{doc.name}{doc.annotation_str} = {value}")
    if doc.annotation_str or not value:
        return short(doc.name + doc.annotation_str)
    return f"{doc.name}: {type(doc.default_value).__name__}"


def _variable_docstring(doc: pdoc.doc.Variable) -> str:
    """The docstring of a variable, or for a component with none, the species it has."""
    if doc.docstring or not isinstance(doc.default_value, reactions.Component):
        return _markdown(doc)
    names = ", ".join(f"`{species.name}`" for species in doc.default_value.species)
    return f"The component `{doc.default_value.name}`, with the species {names}."


def _class_entry(doc: pdoc.doc.Class, module: str) -> Entry:
    bases = tuple(qualname for _, qualname, _ in doc.bases)
    init = doc.members.get("__init__")
    if init is None or init.taken_from[0] == "builtins":
        signature = f"class {doc.name}" + (f"({', '.join(bases)})" if bases else "")
    else:
        signature = short(doc.name + str(init.signature_without_self))
    members, attributes = [], []
    for member in doc.own_members:
        if not _public(member.name):
            continue
        if isinstance(member, pdoc.doc.Function):
            members.append(Member(member.name, short(member.name + str(member.signature_without_self)),
                                  _markdown(member)))
        elif member.docstring:
            members.append(Member(member.name, short(member.name + member.annotation_str),
                                  _markdown(member)))
        else:
            attributes.append(member.name)
    inherited = []
    for (module, qualname), found in doc.inherited_members.items():
        names = tuple(member.name for member in found if _public(member.name))
        if module.split(".")[0] == "reactions" and names:
            inherited.append((qualname, names))
    return Entry(doc.name, "class", _heading(doc, module), signature, _markdown(doc),
                 _source(doc, module), bases, tuple(members), tuple(attributes), tuple(inherited))


def _entry(doc: pdoc.doc.Doc, module: str) -> Entry:
    if isinstance(doc, pdoc.doc.Class):
        return _class_entry(doc, module)
    if isinstance(doc, pdoc.doc.Function):
        return Entry(doc.name, "function", _heading(doc, module),
                     short(doc.name + str(doc.signature)), _markdown(doc), _source(doc, module))
    return Entry(doc.name, "variable", _heading(doc, module), _variable_signature(doc),
                 _variable_docstring(doc), _source(doc, module))


def reference(name: str) -> Reference:
    """The public names of a module, as pdoc finds them: those in __all__, if it has one."""
    module = pdoc.doc.Module(importlib.import_module(name))
    listed = getattr(module.obj, "__all__", None)
    groups: dict[str, list[Entry]] = {}
    for member in module.members.values():
        if listed is None and not _public(member.name):
            continue
        entry = _entry(member, name)
        groups.setdefault(entry.group, []).append(entry)
    return Reference(name, _markdown(module),
                     tuple((heading, tuple(entries)) for heading, entries in groups.items()))
