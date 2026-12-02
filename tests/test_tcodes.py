"""FRED-MD transformation codes: each code against its formula, applied per series from a mapping or a FRED-MD file."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import PyMetrixError
from pymetrix.tcodes import TCODES, TransformCodeError, apply_tcodes, read_tcodes, tcode_transform


def _series():
    rng = np.random.default_rng(0)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, 30))), index=pd.period_range("2020-01", periods=30, freq="M"), name="x")


@pytest.mark.parametrize("code", sorted(TCODES))
@pytest.mark.reference("tcode_transform", ref="the FRED-MD transformation formulas",
                       what="transformed series", tol="1e-12")
def test_each_code_matches_its_formula(code):
    x = _series()
    v = x.to_numpy()
    lx = np.log(v)
    t = np.arange(len(v))
    expected = {
        1: v,
        2: np.where(t >= 1, v - np.roll(v, 1), np.nan),
        3: np.where(t >= 2, v - 2 * np.roll(v, 1) + np.roll(v, 2), np.nan),
        4: lx,
        5: np.where(t >= 1, lx - np.roll(lx, 1), np.nan),
        6: np.where(t >= 2, lx - 2 * np.roll(lx, 1) + np.roll(lx, 2), np.nan),
        7: np.where(t >= 2, (v / np.roll(v, 1) - 1) - (np.roll(v, 1) / np.roll(v, 2) - 1), np.nan),
    }[code]
    got = tcode_transform(x, code)
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(tcode_transform(x, code, scale=100).to_numpy(), 100 * expected, rtol=1e-12, equal_nan=True)
    assert got.index.equals(x.index) and got.name == "x"


def test_codes_by_series_keep_metadata_and_record_the_code():
    data = Dataset.example("sample_monthly")
    out = apply_tcodes(data, {"ip": 5, "PMI": 1, "retail": 5}, scale={"ip": 1200})
    np.testing.assert_allclose(out.frame["ip"].to_numpy(), 1200 * np.log(data.frame["ip"]).diff().to_numpy(), equal_nan=True)
    np.testing.assert_allclose(out.frame["retail"].to_numpy(), np.log(data.frame["retail"]).diff().to_numpy(), equal_nan=True)
    assert out.frame["pmi"].equals(data.frame["pmi"]) and out.frame["emp"].equals(data.frame["emp"])  # level / no code: as they were
    assert out.variables["ip"].extra["tcode"] == 5 and out.variables["ip"].extra["scale"] == 1200.0
    assert out.variables["ip"].release_lag == data.variables["ip"].release_lag == 45  # as_of still knows when it is published
    assert out.meta.extra["tcodes"] == {"ip": 5, "pmi": 1, "retail": 5}
    assert apply_tcodes(data, {"ip": 5}, drop=True).names == ["ip"]
    with pytest.raises(TransformCodeError, match="not a transformation code"):
        apply_tcodes(data, {"ip": 8})
    with pytest.raises(TransformCodeError, match="which the data do not have"):
        apply_tcodes(data, {"gdp": 5})
    assert issubclass(TransformCodeError, PyMetrixError)


def test_codes_from_a_fred_md_file(tmp_path):
    path = tmp_path / "fred-md.csv"
    path.write_text("sasdate,INDPRO,UNRATE,CPIAUCSL\nTransform:,5,2,6\n1/1/2020,100,3.5,250\n2/1/2020,101,3.6,251\n", encoding="utf-8")
    assert read_tcodes(path) == {"INDPRO": 5, "UNRATE": 2, "CPIAUCSL": 6}
    frame = pd.DataFrame({"indpro": [100.0, 101, 103], "unrate": [3.5, 3.6, 3.4], "cpiaucsl": [250.0, 251, 253]},
                         index=pd.period_range("2020-01", periods=3, freq="M", name="time"))
    out = apply_tcodes(Dataset.from_frame(frame), path)
    np.testing.assert_allclose(out.frame["unrate"].to_numpy(), [np.nan, 0.1, -0.2], equal_nan=True, atol=1e-12)
    bad = tmp_path / "plain.csv"
    bad.write_text("date,x\n2020-01,1\n", encoding="utf-8")
    with pytest.raises(TransformCodeError, match="Transform"):
        read_tcodes(bad)


def test_logs_of_values_at_or_below_zero_are_missing_with_a_warning():
    x = pd.Series([1.0, 2.0, -1.0, 4.0], name="z")
    with pytest.warns(RuntimeWarning, match="z: 1 value"):
        got = tcode_transform(x, 5)
    assert np.isnan(got.iloc[2]) and np.isnan(got.iloc[3]) and np.isclose(got.iloc[1], np.log(2))
