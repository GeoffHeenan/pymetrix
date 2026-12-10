"""The example data: written for the plugin by its script with a fixed seed (docs/design/text-plugin.md, section 10),
which gives the committed files again, and with the known properties the other tests rely on."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix_text import Corpus, Dictionary, tone
from pymetrix_text.datasets import HERE

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_example_corpus.py"


def test_the_script_gives_the_committed_files(tmp_path):
    spec = importlib.util.spec_from_file_location("make_example_corpus", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(tmp_path)
    for name in ("fictional_mpc.jsonl", "hawkish_dovish.csv", "jargon.csv"):
        assert (tmp_path / name).read_bytes() == (HERE / name).read_bytes(), name
    made, kept = Dataset.read(str(tmp_path / "fictional_mpc_macro.parquet")), Dataset.example("fictional_mpc_macro")
    pd.testing.assert_frame_equal(made.frame, kept.frame)


def test_the_corpus_and_its_properties():
    corpus = Corpus.example("fictional_mpc")
    kinds = pd.Series([d.meta["role"] for d in corpus]).value_counts().to_dict()
    assert kinds == {"statement": 60, "question": 60, "answer": 60, "opening": 20}
    assert corpus.fields == ["event", "outlet", "decision", "rate", "style", "kind", "role", "speaker"]
    statements = corpus.where(kind="statement")
    t = tone(statements, Dictionary.example("hawkish_dovish"), negation=3)
    decision = pd.Series({d.id: d.meta["decision"] for d in statements})
    by_decision = t.frame["net"].groupby(decision).mean()
    assert by_decision["raise"] > 0.5 and by_decision["cut"] < -0.5  # a policy cycle the tone follows
    assert sorted({d.meta["decision"] for d in statements}) == ["cut", "hold", "raise"]
    rates = [d.meta["rate"] for d in statements]
    assert rates[0] == 3.0 and min(rates) == 0.5 and max(rates) == 4.0
    macro = Dataset.example("fictional_mpc_macro")
    assert str(macro.frame.index[0]) == "2015-01" and str(macro.frame.index[-1]) == "2026-12"
    assert "fictional" in macro.meta.license and np.isfinite(macro.frame.to_numpy()).all()
