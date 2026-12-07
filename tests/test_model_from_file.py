"""Model.from_file: dispatch by extension to the Dynare, IRIS and EViews readers."""

from pathlib import Path

import pytest

from pymetrix.errors import SpecificationError
from pymetrix.models import Model
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.models.dynare import read_mod
except (ImportError, LookupError):  # the plugin is not installed
    read_mod = missing("read_mod")
from pymetrix.models.eviews import read_eviews, read_eviews_xml


FIXTURES = Path(__file__).parent / "fixtures"
# the New Keynesian model in IRIS's syntax, as packages/pymetrix-macro/tests/test_iris.py writes it
IRIS_NK = """
%{
  The three-equation New Keynesian model of test_dynare, written for IRIS.
%}
!transition_variables
    "Output gap" y, "Inflation" pi, i, r
!transition_shocks
    ey, epi, ei
!parameters
    sig = 1, bet = 0.99, kap = 0.1, rho = 0.8, phi
    std_ey, std_epi = 0.3, std_ei = 0.2
!measurement_variables
    "Observed output gap" obs_y, obs_pi
!measurement_shocks
    me_pi
!transition_equations
    "IS curve" y = y{+1} - sig*(i - pi{+1}) + ey;
    'Phillips' pi = bet*pi{+1} + kap*y + epi;   % a comment
    i = rho*i{-1} + (1-rho)*(phi*pi + 0.5*y) + ei;
    r = i - pi{+1} !! r = i - pi;
!measurement_equations
    obs_y = y;
    obs_pi = 2 + 4*pi + me_pi;
"""


def test_dynare_mod():
    path = FIXTURES / "dynare" / "rbc_order2.mod"
    model = Model.from_file(path)
    assert isinstance(model, Model)
    assert model.endogenous == read_mod(path).model.endogenous


def test_iris_model_with_reader_options(tmp_path):
    path = tmp_path / "nk.model"
    path.write_text(IRIS_NK, encoding="utf-8")
    model = Model.from_file(str(path), params={"phi": 1.5})
    assert isinstance(model, Model) and model.endogenous == ("y", "pi", "i", "r")


def test_eviews_program(tmp_path):
    path = tmp_path / "small.PRG"  # the extension in any case
    path.write_text((FIXTURES / "eviews" / "small_model.prg").read_text(encoding="utf-8"), encoding="utf-8")
    model = Model.from_file(path)
    assert isinstance(model, Model)
    assert model.endogenous == ("cap", "ur", "q", "i", "k", "prod", "le", "rhi", "co", "fd", "m", "x")
    assert model.endogenous == read_eviews(path.read_text(encoding="utf-8")).model.endogenous


def test_eviews_xml():
    path = FIXTURES / "eviews" / "frbus_excerpt.xml"
    model = Model.from_file(path)
    assert isinstance(model, Model) and model.endogenous == read_eviews_xml(path).model.endogenous


def test_errors(tmp_path):
    with pytest.raises(SpecificationError, match=r"cannot tell the format of 'm\.txt'.*\.mod, \.model, \.prg, \.xml"):
        Model.from_file(tmp_path / "m.txt")
    with pytest.raises(FileNotFoundError, match="no model file"):
        Model.from_file(tmp_path / "missing.mod")
    with pytest.raises(SpecificationError, match="read_mod takes no options"):
        Model.from_file(FIXTURES / "dynare" / "rbc_order2.mod", params={"a": 1})
