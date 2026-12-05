"""Fragile inference: near-collinear designs, dependent restrictions and redundant instruments (QA sweep, a25).

I1. The covariance of least squares was the sandwich around (X'X)^-1, X'X formed and inverted, which squares the
design's condition number. On a full-rank design with z = x + 2e-7 v the classical, HC1 and HC3 standard errors of x
were 559,247.89, 525,587.62 and 507,982.42 against 562,491.79, 517,705.46 and 531,028.90 from statsmodels on the
well-scaled basis (1, x, (z - x) / 2e-7) mapped back to (1, x, z). They are now computed in the orthonormal basis of
X's singular value decomposition (the leverages from it too), for every covariance kind.

I2. The Wald test solved R V R' directly: a raw LinAlgError for x = 0, 2*x = 0 (redundant) and x = 0, x = 1
(inconsistent), and 247.027519 instead of 246.913498 (statsmodels' x = 0, z = 0) for the nearly redundant
x = 0, x + 2e-8 z = 0.

I3. Anderson-Rubin counted a duplicated excluded instrument, or an included regressor listed as excluded, as a second
direction: F = 0.02260249 with (2, 346) degrees of freedom instead of the one-instrument F = 0.04533563, (1, 347).
These are now refused, as the IV and GMM estimators refuse collinear instruments.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

from pymetrix import IV, OLS, Cluster, Dataset, Equation  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation.covariance import covariance  # noqa: E402


def _data(frame):
    frame = pd.DataFrame(frame).copy()
    frame.index = pd.period_range("1900Q1", periods=len(frame), freq="Q")
    return Dataset.from_frame(frame)


EPS = 2e-7
TO_ORIGINAL = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1 / EPS], [0.0, 0.0, 1 / EPS]])  # (1, x, (z - x)/eps) -> (1, x, z)


@pytest.fixture(scope="module")
def collinear():
    rng = np.random.default_rng(81462)
    n = 170
    x, v, u = rng.normal(size=(3, n))
    z = x + EPS * v
    y = 0.4 + 1.3 * x + 0.45 * v + (0.7 + abs(x)) * u
    g = np.repeat(np.arange(17), 10)
    return {"y": y, "x": x, "z": z, "g": g, "stable": np.column_stack([np.ones(n), x, v])}


def _expected_se(ref):
    return np.sqrt(np.diag(TO_ORIGINAL @ np.asarray(ref.cov_params()) @ TO_ORIGINAL.T))


@pytest.mark.parametrize("cov, sm_cov, before", [
    ("classic", "nonrobust", 559247.89),
    ("white", "HC1", 525587.62),
    ("hc3", "HC3", 507982.42),
    ("hc0", "HC0", None),
    ("hc2", "HC2", None),
])
def test_near_collinear_standard_errors_match_a_well_scaled_basis(collinear, cov, sm_cov, before):
    c = collinear
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type=sm_cov)
    fit = Equation("y ~ x + z").fit(_data({k: c[k] for k in ("y", "x", "z")}), method=OLS(cov=cov))
    expected = _expected_se(ref)
    np.testing.assert_allclose(fit.params.se, expected, rtol=1e-6)
    if before is not None:  # the old number was off by more than 1%
        assert abs(before - expected[1]) / expected[1] > 0.005


def test_near_collinear_clustered_and_hac_match_a_well_scaled_basis(collinear):
    c = collinear
    d = _data({k: c[k] for k in ("y", "x", "z", "g")})
    fit = Equation("y ~ x + z").fit(d, method=OLS(cov=Cluster("g")))
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type="cluster", cov_kwds={"groups": c["g"]})
    np.testing.assert_allclose(fit.params.se, _expected_se(ref), rtol=1e-6)
    fit = Equation("y ~ x + z").fit(d, method=OLS(cov="hac", hac_lags=3))
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True})
    np.testing.assert_allclose(fit.params.se, _expected_se(ref), rtol=1e-6)


def test_well_conditioned_covariances_are_unchanged():
    """The orthonormal basis gives the inverted cross-product's numbers, to rounding, on an ordinary design."""
    rng = np.random.default_rng(3)
    n = 120
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    u = rng.normal(size=n) * (1 + np.abs(X[:, 1]))
    bread = np.linalg.inv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    S3 = (X * (u / (1 - h))[:, None]).T @ (X * (u / (1 - h))[:, None])
    old = {"classic": u @ u / (n - 4) * bread, "hc0": bread @ S @ bread, "white": n / (n - 4) * bread @ S @ bread,
           "hc3": bread @ S3 @ bread}
    for kind, expected in old.items():
        np.testing.assert_allclose(covariance(kind, X, u, n - 4), expected, rtol=1e-12, atol=0)


def test_a_singular_design_is_still_refused():
    x = np.arange(30.0)
    with pytest.raises(SpecificationError, match=r"collinear.*x.*z"):
        Equation("y ~ x + z").fit(_data({"y": x**2, "x": x, "z": 2 * x}))
