"""A classification: a tree of codes with labels and levels (COICOP 2018, a national variant, ISIC, CPC).

    coicop = Classification.read("coicop.csv")                  # columns code, label (and parent, if given)
    coicop = Classification.from_codes(["01", "01.1", "01.1.1"], labels=[...])
    coicop.leaves                                               # the elementary aggregates' codes
    coicop.children("01.1"), coicop.level("01.1.1"), coicop.codes_at(1)

Every code has one parent; codes without one hang from the root (``root="all"`` by default, labelled "All items"),
which is level 0. Without a parent column, a code's parent is the longest other code that it starts with: ``01.1.101``
under ``01.1.1``, under ``01.1``, under ``01``; this suits COICOP and most national variants. Core's ``CodeList`` holds
groups, not a tree with levels, so the plugin has its own (docs/design/official-statistics.md, section 3.2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from pymetrix.errors import DataError, SpecificationError

__all__ = ["Classification"]


@dataclass(frozen=True)
class Classification:
    """A tree of codes: ``codes`` and their ``parents`` (``None`` for the root's children) and ``labels``, in order;
    ``root`` the all-items code above them; ``level_names`` names levels 1, 2, ... (division, group, class...)."""

    codes: tuple[str, ...]
    parents: tuple[str | None, ...]
    labels: tuple[str, ...] = ()
    root: str = "all"
    root_label: str = "All items"
    name: str = ""
    level_names: tuple[str, ...] = ()
    _kids: dict[str, tuple[str, ...]] = field(init=False, repr=False, compare=False, default_factory=dict)
    _up: dict[str, str] = field(init=False, repr=False, compare=False, default_factory=dict)

    def __post_init__(self) -> None:
        codes = tuple(str(c) for c in self.codes)
        parents = tuple(None if p is None or (isinstance(p, float) and pd.isna(p)) or str(p) in ("", self.root) else str(p)
                        for p in self.parents)
        labels = tuple(str(x) for x in self.labels) if self.labels else codes
        if not (len(codes) == len(parents) == len(labels)):
            raise SpecificationError(f"{len(codes)} codes, {len(parents)} parents and {len(labels)} labels: give one of each")
        if len(set(codes)) != len(codes):
            seen: set[str] = set()
            dup = sorted({c for c in codes if c in seen or seen.add(c)})  # type: ignore[func-returns-value]
            raise SpecificationError(f"codes appear twice in the classification: {', '.join(dup[:10])}")
        if self.root in codes:
            raise SpecificationError(f"{self.root!r} is the root (all items); give the classification's own codes below it")
        known = set(codes)
        orphans = sorted({p for p in parents if p is not None and p not in known})
        if orphans:
            raise SpecificationError(f"parents that are not codes of the classification: {', '.join(orphans[:10])}")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "level_names", tuple(str(x) for x in self.level_names))
        up = {c: (p if p is not None else self.root) for c, p in zip(codes, parents)}
        kids: dict[str, list[str]] = {self.root: []}
        for c in codes:
            kids.setdefault(c, [])
        for c in codes:
            kids[up[c]].append(c)
        for c in codes:  # a cycle would never reach the root
            seen = {c}
            node = up[c]
            while node != self.root:
                if node in seen:
                    raise SpecificationError(f"the classification has a cycle through {c!r}")
                seen.add(node)
                node = up[node]
        object.__setattr__(self, "_up", up)
        object.__setattr__(self, "_kids", {k: tuple(v) for k, v in kids.items()})

    # -- construction ---------------------------------------------------------------------------------------------

    @classmethod
    def from_codes(cls, codes: Sequence[str], labels: Sequence[str] | None = None, *, root: str = "all",
                   root_label: str = "All items", name: str = "", level_names: Sequence[str] = ()) -> Classification:
        """The tree implied by the codes themselves: each code's parent is the longest other code it starts with."""
        codes = [str(c) for c in codes]
        parents = [_prefix_parent(c, codes) for c in codes]
        return cls(tuple(codes), tuple(parents), tuple(labels or ()), root=root, root_label=root_label, name=name,
                   level_names=tuple(level_names))

    @classmethod
    def from_table(cls, table: Any, *, code: str = "code", label: str | None = "label", parent: str | None = None,
                   root: str = "all", root_label: str = "All items", name: str = "",
                   level_names: Sequence[str] = ()) -> Classification:
        """From a table (a DataFrame, or a CSV or Excel file) with a ``code`` column, optionally ``label`` and
        ``parent`` columns; without a parent column, parents are inferred from the codes (``from_codes``)."""
        frame = _table(table)
        for col in [code, *([parent] if parent else [])]:
            if col not in frame.columns:
                raise DataError(f"the classification table has no column {col!r} (it has {', '.join(map(str, frame.columns))})")
        codes = [str(c).strip() for c in frame[code]]
        labels = [str(x) for x in frame[label]] if label and label in frame.columns else None
        if parent is None and "parent" in frame.columns:
            parent = "parent"
        if parent is None:
            return cls.from_codes(codes, labels, root=root, root_label=root_label, name=name, level_names=level_names)
        parents = [None if pd.isna(p) or str(p).strip() == "" else str(p).strip() for p in frame[parent]]
        return cls(tuple(codes), tuple(parents), tuple(labels or ()), root=root, root_label=root_label, name=name,
                   level_names=tuple(level_names))

    read = from_table

    # -- the tree -------------------------------------------------------------------------------------------------

    def __contains__(self, code: object) -> bool:
        return code == self.root or code in self._up

    def __len__(self) -> int:
        return len(self.codes)

    def _check(self, code: str) -> str:
        code = str(code)
        if code not in self:
            raise SpecificationError(f"{code!r} is not a code of the classification")
        return code

    def parent(self, code: str) -> str | None:
        """The code above ``code`` (the root for a top-level code; ``None`` for the root)."""
        code = self._check(code)
        return None if code == self.root else self._up[code]

    def children(self, code: str | None = None) -> tuple[str, ...]:
        """The codes directly below ``code`` (the root's, by default)."""
        return self._kids[self._check(code if code is not None else self.root)]

    def ancestors(self, code: str) -> tuple[str, ...]:
        """The codes above ``code``, nearest first, ending with the root."""
        code = self._check(code)
        out = []
        while code != self.root:
            code = self._up[code]
            out.append(code)
        return tuple(out)

    def level(self, code: str) -> int:
        """0 for the root, 1 for its children (divisions in COICOP), and so on."""
        return len(self.ancestors(code))

    def label(self, code: str) -> str:
        code = self._check(code)
        return self.root_label if code == self.root else self.labels[self.codes.index(code)]

    @property
    def leaves(self) -> tuple[str, ...]:
        """The codes with nothing below them: the elementary aggregates, in the classification's order."""
        return tuple(c for c in self.codes if not self._kids[c])

    @property
    def depth(self) -> int:
        """The deepest level."""
        return max((self.level(c) for c in self.codes), default=0)

    def leaves_under(self, code: str) -> tuple[str, ...]:
        """The leaves at or below ``code``."""
        code = self._check(code)
        if code != self.root and not self._kids[code]:
            return (code,)
        out: list[str] = []
        for k in self._kids[code]:
            out += self.leaves_under(k)
        return tuple(out)

    def codes_at(self, level: int) -> tuple[str, ...]:
        """The codes at ``level`` (0: the root)."""
        if level == 0:
            return (self.root,)
        return tuple(c for c in self.codes if self.level(c) == level)

    def partition(self, level: int) -> dict[str, tuple[str, ...]]:
        """The leaves grouped by their code at ``level`` (a leaf above that level stands for itself): codes that
        together cover every leaf once, for contributions and tables at one level."""
        if level < 1:
            return {self.root: self.leaves}
        out: dict[str, list[str]] = {}
        for leaf in self.leaves:
            chain = (leaf, *self.ancestors(leaf))[:-1]  # leaf up to the top-level code
            at = next((c for c in chain if self.level(c) == level), leaf if self.level(leaf) < level else chain[-1])
            out.setdefault(at, []).append(leaf)
        return {k: tuple(v) for k, v in out.items()}

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """A row per code: its label, parent, level and whether it is a leaf (an elementary aggregate); ``view``: one
        of its views by title."""
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        return pd.DataFrame({"label": self.labels, "parent": [self._up[c] for c in self.codes],
                             "level": [self.level(c) for c in self.codes],
                             "leaf": [not self._kids[c] for c in self.codes]},
                            index=pd.Index(self.codes, name="code"))

    @property
    def provenance(self) -> Any:
        """What the classification is: its name, the numbers of codes, leaves and levels, and the level names (a
        specification read from a table: no data sample)."""
        from pymetrix.metadata import Provenance

        spec = {"name": self.name, "codes": len(self.codes), "leaves": len(self.leaves), "levels": self.depth,
                "level_names": list(self.level_names), "root": self.root}
        return Provenance.from_inputs(spec, {"type": "classification", "plugin": "pymetrix-official-stats"},
                                      wraps="pymetrix_official_stats.Classification")

    def summary(self) -> Any:
        from pymetrix.output import Table

        rows = [["codes", str(len(self.codes))], ["elementary aggregates (leaves)", str(len(self.leaves))],
                ["levels", str(self.depth)]]
        for i in range(1, self.depth + 1):
            name = self.level_names[i - 1] if i - 1 < len(self.level_names) else f"level {i}"
            rows.append([name, str(len(self.codes_at(i)))])
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Classification{': ' + self.name if self.name else ''}")


def _prefix_parent(code: str, codes: Sequence[str]) -> str | None:
    best = None
    for other in codes:
        if other != code and code.startswith(other) and (best is None or len(other) > len(best)):
            best = other
    return best


def _table(table: Any) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table.reset_index() if table.index.name is not None else table
    path = Path(table)
    if not path.is_file():
        raise DataError(f"no file {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
