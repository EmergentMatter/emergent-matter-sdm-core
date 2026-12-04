"""Sources: where a param's value came from, and why a value or a rule is there.

A :class:`Source` is one of two things, told apart by its ``kind``:

- a pointer to the document a value was read from: a path relative to the authoring
  repository, or an http(s) URL, with an optional content hash and the date it was read. A
  purchased servo's ``mass`` param of 5.5 g, for example, points at the maker's data sheet.
- the reason a value or a rule is there: the designer chose it, a builder's solve set it, a
  manufacturing process's rule or an approved requirement demands it. A reason may point at
  what it cites (a process preset's rule, a requirement's line) or be a note alone.

Every param and every constraint should have one. The SDF pane and the node network show
them, the validity audit reports a param without one, and a constraint whose source is a
process rule or an approved requirement is soft: a design may cross it and is told so.

A source never carries the document it points at, so a ``.sdm`` file
can be shared without the data sheet, drawing or test report it cites. The checks here
hold to that: the URI must be a relative path, an http(s) URL or a reference into one of
our packages (``data:`` and ``file:`` URIs are refused, the first because it embeds content
and the second because it names a path on one machine), only the listed keys are accepted,
and the note is short.

Sources live in the part's free-form metadata, under ``metadata["sources"]["params"]`` keyed
by param name and ``metadata["sources"]["constraints"]`` keyed by constraint name. The
``.sdm`` param record closes its properties in every schema version, so a ``source`` key on
the param itself would need a new schema version, which only the public package can cut.
Part metadata is an open object in every version, so a part carrying sources validates
against the version it already had, and readers that do not know about sources load it
unchanged. Nothing that compiles or binds a part reads these entries.

Call :func:`validate_sources` after loading a part whose sources you rely on. The public
loader does not know about them and does not check them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Literal, get_args
from urllib.parse import urlsplit

from software_defined_matter.model import Part

SourceKind = Literal[
    # A document the value was read from.
    "manufacturer",  # the maker's data sheet or drawing
    "retailer",  # a seller's listing
    "computed",  # the authoring repository's own code or notebook
    "measured",  # a measurement or test report
    "assumed",  # a stand-in until one of the above exists
    # Why the value or the rule is there.
    "design",  # the designer's choice; the note says why
    "derived",  # an expression of other params (implied by the param's ``expr``)
    "solve",  # set by a builder's recorded solve; the note names it
    "process",  # a manufacturing process's rule; the uri names the preset and the rule
    "requirement",  # an approved requirement; the uri names its line
]
#: Every accepted ``kind``, derived from :data:`SourceKind`.
SOURCE_KINDS: tuple[str, ...] = get_args(SourceKind)
#: The kinds whose constraints are soft: a design may cross one, and is told which and why.
SOFT_KINDS: tuple[str, ...] = ("process", "requirement")

#: The key in ``Part.metadata`` that holds every source.
METADATA_KEY = "sources"
#: The section under :data:`METADATA_KEY` that holds param sources, keyed by param name.
PARAMS_SECTION = "params"
#: The section under :data:`METADATA_KEY` that holds constraint sources, keyed by name.
CONSTRAINTS_SECTION = "constraints"
_SECTIONS = (PARAMS_SECTION, CONSTRAINTS_SECTION)

# Long enough for any real URL or repository path. A pointer longer than this is more
# likely pasted content than an address.
MAX_URI_CHARS = 2048
# A note says why the source applies ("table 3, at 6 V"), or is the reason itself (why the
# designer chose a width, which solve set a count, the data sheet a process rule cites). A
# few sentences at most; anything longer belongs in a document the source points at.
MAX_NOTE_CHARS = 500

# A package reference names data inside one of our packages: ``<distribution>:<id>#<field>``,
# such as ``emergent-matter-sdm-processes:formlabs_fuse1_pa12#min_clearance``. It names data,
# never holds it, and resolves the same on every machine that has the package.
_PACKAGE_SCHEME = re.compile(r"emergent-matter-[a-z0-9]+(?:-[a-z0-9]+)*")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KEYS = ("uri", "sha256", "read", "kind", "note")


class SourceError(ValueError):
    """A source pointer, or the metadata section that holds them, is malformed."""


def _check_uri(uri: object) -> None:
    _check_uri_text(uri)
    assert isinstance(uri, str)  # _check_uri_text refuses anything else
    _check_uri_form(uri)


def _check_uri_text(uri: object) -> None:
    if not isinstance(uri, str) or not uri.strip():
        raise SourceError(f"Source.uri: expected a non-empty string, got {uri!r}.")
    if uri != uri.strip() or any(c in uri for c in "\r\n\t"):
        raise SourceError(
            f"Source.uri: expected no surrounding or control whitespace, got {uri!r}."
        )
    if len(uri) > MAX_URI_CHARS:
        raise SourceError(
            f"Source.uri: expected at most {MAX_URI_CHARS} characters, got {len(uri)}. "
            "A source points at a document and does not hold it."
        )


def _check_uri_form(uri: str) -> None:
    parts = urlsplit(uri)
    if parts.scheme in ("http", "https"):
        if not parts.netloc:
            raise SourceError(f"Source.uri: expected an http(s) URL with a host, got {uri!r}.")
        return
    if _PACKAGE_SCHEME.fullmatch(parts.scheme):
        if parts.netloc or not parts.path or "/" in parts.path:
            raise SourceError(
                f"Source.uri: expected a package reference <package>:<id>#<field>, got {uri!r}."
            )
        return
    # A Windows drive path parses as a one-letter scheme, so test it before the scheme.
    if PureWindowsPath(uri).drive or PurePosixPath(uri).is_absolute():
        raise SourceError(
            f"Source.uri: expected a path relative to the authoring repository, got the "
            f"absolute path {uri!r}."
        )
    if parts.scheme:
        raise SourceError(
            f"Source.uri: expected a relative path, an http(s) URL or an emergent-matter-* "
            f"package reference, got scheme {parts.scheme!r} in {uri!r}."
        )
    if ".." in PurePosixPath(uri.replace("\\", "/")).parts:
        raise SourceError(
            f"Source.uri: expected a path inside the authoring repository, got {uri!r}, "
            "which climbs out of it with '..'."
        )


def _check_optional_str(field: str, value: object) -> None:
    if value is not None and not isinstance(value, str):
        raise SourceError(f"Source.{field}: expected a string or None, got {value!r}.")


@dataclass(frozen=True)
class Source:
    """Where a value came from, or why a value or a rule is there: never the content.

    A source has a ``uri``, a ``note`` or both: a reason the designer gives may be a note
    alone, and a data sheet a bare pointer.

    Attributes:
        uri: A path relative to the authoring repository (``datasheets/servo.pdf``), an
            http(s) URL, or a package reference
            (``emergent-matter-sdm-processes:formlabs_fuse1_pa12#min_clearance``).
        sha256: Lower-case hex SHA-256 of the document as read, so a reader can tell
            whether the document behind the pointer has changed.
        read: The date the value was read, as an ISO date (``2026-11-24``).
        kind: What the source is: one of :data:`SOURCE_KINDS`.
        note: Where in the source the value is, or the reason itself, at most
            :data:`MAX_NOTE_CHARS` characters.
    """

    uri: str | None = None
    sha256: str | None = None
    read: str | None = None
    kind: SourceKind | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.uri is None and self.note is None:
            raise SourceError("Source: expected a uri, a note or both, got neither.")
        if self.uri is not None:
            _check_uri(self.uri)
        for field in ("sha256", "read", "kind", "note"):
            _check_optional_str(field, getattr(self, field))
        if self.sha256 is not None and not _SHA256.fullmatch(self.sha256):
            raise SourceError(
                f"Source.sha256: expected 64 lower-case hex digits, got {self.sha256!r}."
            )
        if self.read is not None:
            try:
                ok = bool(_ISO_DATE.fullmatch(self.read)) and bool(date.fromisoformat(self.read))
            except ValueError:
                ok = False
            if not ok:
                raise SourceError(
                    f"Source.read: expected an ISO date YYYY-MM-DD, got {self.read!r}."
                )
        if self.kind is not None and self.kind not in SOURCE_KINDS:
            raise SourceError(
                f"Source.kind: expected one of {list(SOURCE_KINDS)}, got {self.kind!r}."
            )
        if self.note is not None and len(self.note) > MAX_NOTE_CHARS:
            raise SourceError(
                f"Source.note: expected at most {MAX_NOTE_CHARS} characters, got "
                f"{len(self.note)}. Put the detail in the source and point at it."
            )

    def to_dict(self) -> dict[str, str]:
        """The wire form: whichever keys are set."""
        out = {}
        for key in _KEYS:
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out

    @classmethod
    def from_dict(cls, d: object) -> Source:
        """Read the wire form, refusing any key not in the pointer's fixed set.

        Raises:
            SourceError: If ``d`` is not a dict, has neither ``uri`` nor ``note``, has an
                unknown key or holds a malformed value.
        """
        if not isinstance(d, dict):
            raise SourceError(f"Source: expected a dict, got {type(d).__name__}.")
        extra = sorted(set(d) - set(_KEYS))
        if extra:
            raise SourceError(
                f"Source: expected only the keys {list(_KEYS)}, got unexpected {extra}."
            )
        return cls(**d)


def _section(part: Part, which: str, *, create: bool) -> dict[str, Any] | None:
    sources = part.metadata.get(METADATA_KEY)
    if sources is None:
        if not create:
            return None
        sources = part.metadata[METADATA_KEY] = {}
    if not isinstance(sources, dict):
        raise SourceError(
            f"Part {part.name!r}: metadata[{METADATA_KEY!r}] must be a dict, got "
            f"{type(sources).__name__}."
        )
    section = sources.get(which)
    if section is None:
        if not create:
            return None
        section = sources[which] = {}
    if not isinstance(section, dict):
        raise SourceError(
            f"Part {part.name!r}: metadata[{METADATA_KEY!r}][{which!r}] must be a dict, got "
            f"{type(section).__name__}."
        )
    return section


def _names(part: Part, which: str) -> set[str]:
    if which == PARAMS_SECTION:
        return set(part.params)
    return {c.name for c in part.constraints}


def _set(part: Part, which: str, name: str, source: Source | None) -> None:
    what = "param" if which == PARAMS_SECTION else "constraint"
    if name not in _names(part, which):
        raise KeyError(f"Part {part.name!r} has no {what} {name!r}.")
    if source is None:
        section = _section(part, which, create=False)
        if section is not None:
            section.pop(name, None)
            if not section:
                del part.metadata[METADATA_KEY][which]
            if not part.metadata[METADATA_KEY]:
                del part.metadata[METADATA_KEY]
        return
    section = _section(part, which, create=True)
    assert section is not None  # create=True always returns a section
    section[name] = source.to_dict()


def _get(part: Part, which: str, name: str) -> Source | None:
    section = _section(part, which, create=False)
    if section is None or name not in section:
        return None
    what = "param" if which == PARAMS_SECTION else "constraint"
    try:
        return Source.from_dict(section[name])
    except SourceError as exc:
        raise SourceError(f"Part {part.name!r}, {what} {name!r}: {exc}") from exc


def set_param_source(part: Part, name: str, source: Source | None) -> None:
    """Record where param ``name`` came from, or forget it when ``source`` is ``None``.

    Raises:
        KeyError: If ``part`` has no param ``name``.
    """
    _set(part, PARAMS_SECTION, name, source)


def param_source(part: Part, name: str) -> Source | None:
    """Where param ``name`` came from, or ``None`` if the part does not say."""
    return _get(part, PARAMS_SECTION, name)


def set_constraint_source(part: Part, name: str, source: Source | None) -> None:
    """Record why constraint ``name`` is there, or forget it when ``source`` is ``None``.

    Raises:
        KeyError: If ``part`` has no constraint ``name``.
    """
    _set(part, CONSTRAINTS_SECTION, name, source)


def constraint_source(part: Part, name: str) -> Source | None:
    """Why constraint ``name`` is there, or ``None`` if the part does not say."""
    return _get(part, CONSTRAINTS_SECTION, name)


def validate_sources(part: Part) -> dict[str, dict[str, Source]]:
    """Check every source on ``part`` and return them by section, then by name.

    Raises:
        SourceError: If the metadata holds an unknown section, a source for a param or
            constraint the part does not define, or a malformed source.
    """
    sources = part.metadata.get(METADATA_KEY)
    if isinstance(sources, dict):
        unknown = sorted(set(sources) - set(_SECTIONS))
        if unknown:
            raise SourceError(
                f"Part {part.name!r}: metadata[{METADATA_KEY!r}] expected only "
                f"{list(_SECTIONS)}, got unexpected {unknown}."
            )
    out: dict[str, dict[str, Source]] = {}
    for which in _SECTIONS:
        section = _section(part, which, create=False)
        if section is None:
            continue
        dangling = sorted(set(section) - _names(part, which))
        if dangling:
            what = "params" if which == PARAMS_SECTION else "constraints"
            raise SourceError(
                f"Part {part.name!r}: sources name {what} the part does not define: {dangling}."
            )
        found = {name: _get(part, which, name) for name in section}
        out[which] = {name: src for name, src in found.items() if src is not None}
    return out


__all__ = [
    "CONSTRAINTS_SECTION",
    "MAX_NOTE_CHARS",
    "MAX_URI_CHARS",
    "METADATA_KEY",
    "PARAMS_SECTION",
    "SOFT_KINDS",
    "SOURCE_KINDS",
    "Source",
    "SourceError",
    "SourceKind",
    "constraint_source",
    "param_source",
    "set_constraint_source",
    "set_param_source",
    "validate_sources",
]
