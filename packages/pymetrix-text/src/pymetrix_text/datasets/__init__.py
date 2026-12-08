"""The text plugin's example data, written for it (docs/design/text-plugin.md, section 10), made by
``packages/pymetrix-text/scripts/make_example_corpus.py`` with a fixed seed:

- ``fictional_mpc.jsonl``: the statements and press conferences of the Bank of Meridia, a fictional central bank,
  2015-2026 (``Corpus.example("fictional_mpc")``);
- ``hawkish_dovish.csv`` and ``jargon.csv``: small word lists written for the example (``Dictionary.example``);
- ``fictional_mpc_macro.parquet``: the fictional economy's Bank Rate, inflation, unemployment and 10-year yield,
  monthly (``Dataset.example("fictional_mpc_macro")``).

No central bank's text and no published word list is shipped.
"""

from __future__ import annotations

from pathlib import Path

from pymetrix.extension import ExampleDataset, register

from .. import PLUGIN

HERE = Path(__file__).parent
CORPORA = {"fictional_mpc": "fictional_mpc.jsonl"}
DICTIONARIES = {"hawkish_dovish": "hawkish_dovish.csv", "jargon": "jargon.csv"}


def _path(name: str, files: dict[str, str], what: str) -> Path:
    from pymetrix.errors import NotFoundError

    if name not in files:
        raise NotFoundError(f"no example {what} {name!r}; there are {', '.join(sorted(files))}")
    return HERE / files[name]


def corpus_path(name: str) -> Path:
    """The file of an example corpus."""
    return _path(name, CORPORA, "corpus")


def dictionary_path(name: str) -> Path:
    """The file of an example word list."""
    return _path(name, DICTIONARIES, "word list")


register("datasets", ExampleDataset(
    "fictional_mpc_macro", "simulated: the Bank of Meridia's economy (a fictional central bank), monthly 2015-2026: Bank "
                           "Rate, CPI inflation, unemployment and the 10-year yield; with pymetrix-text's example corpus",
    HERE / "fictional_mpc_macro.parquet"), name="fictional_mpc_macro", plugin=PLUGIN)
