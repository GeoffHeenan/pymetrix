"""Extension API 1.14: what the official-statistics plugin needs from core (docs/design/official-statistics.md,
section 3.5, items 6 to 10), under public names in ``pymetrix.extension``: large Parquet data, balancing, seasonal
adjustment as a call, and the confidentiality marker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pymetrix import Dataset


# -- 1. large Parquet data -----------------------------------------------------------------------------------------------


@pytest.fixture
def quotes(tmp_path):
    rng = np.random.default_rng(1)
    n = 2_400
    df = pd.DataFrame({"outlet": np.arange(n) // 24, "month": np.tile(np.arange(24), n // 24),
                       "price": rng.uniform(1, 10, n), "weight": rng.uniform(0, 1, n)})
    path = tmp_path / "quotes.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=240)  # sorted by outlet
    return path, df


def test_the_parquet_names_are_the_io_modules_own(quotes):
    from pymetrix import extension as ext
    from pymetrix.io import selection

    assert ext.scan_parquet is selection.scan and ext.parquet_fingerprint is selection.fingerprint
    assert ext.ParquetScan is selection.ParquetScan and ext.ColumnSummary is selection.ColumnSummary
    assert ext.read_selected is selection.read_part
    for name in ("read_selected", "scan_parquet", "parquet_fingerprint", "ParquetScan", "ColumnSummary"):
        assert name in ext.__all__
    assert "pymetrix.io" not in ext.STABLE and "pymetrix.io.selection" not in ext.STABLE  # exposed, not made stable


def test_read_selected_reads_part_and_records_the_read(quotes):
    from pymetrix.extension import parquet_fingerprint, read_selected, scan_parquet

    path, df = quotes
    s = scan_parquet(path)
    assert s.rows == len(df) and s.row_groups == 10 and s.table().loc["outlet", "max"] == df.outlet.max()
    got = read_selected(path, columns=["price"], where="outlet < 20 and price > 5", entity=["outlet", "month"])
    expected = df[(df.outlet < 20) & (df.price > 5)]
    assert list(got.names) == ["price"] and len(got.frame) == len(expected)
    assert np.allclose(np.sort(got.frame["price"].to_numpy()), np.sort(expected.price.to_numpy()))
    load = got.meta.extra["loads"][-1]
    assert load["source"] == str(path) and load["selection"]["row_groups_read"] == 2  # outlets 0 to 19: two of ten
    assert "_selection" not in got.meta.extra  # moved into the load, as Dataset.read moves it
    assert got.meta.vintage["policy"] == "file" and got.meta.vintage["fingerprint"] == parquet_fingerprint(path)
