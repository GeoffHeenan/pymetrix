"""The limited models' classic standard errors against exact Hessians.

pymetrix's Hessian for these models is numerical: the derivative of the analytic score where the model has one
(``numdiff.jacobian_scaled``, steps from the scores' outer product), otherwise the second difference of the log
likelihood (``numdiff.hessian_scaled``). Either way its steps are set by the curvature in each parameter, with
Richardson extrapolation; steps sized by the parameters' values lost digits when a regressor ran into the thousands
or the sample was large (standard errors off by about 5e-7 through the score, 1e-6 to 1e-5 without it). Checked here
against two exact Hessians: the multinomial logit's closed form, -sum (diag(p) - p p') kron x x', and statsmodels'
analytic Hessian of the NB2 negative binomial."""

import numpy as np
import pytest
import statsmodels.api as sm

import pymetrix as pmx
from pymetrix.estimation import limited
from pymetrix.estimation.numdiff import hessian_scaled, jacobian_scaled


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 20_000
    income = rng.gamma(4.0, 800.0, n)  # in the thousands: a coefficient near 1e-4
    age = rng.uniform(20, 70, n)
    X = np.column_stack([np.ones(n), income, age, rng.integers(0, 2, n)])
    eta = X @ np.array([-0.5, 2e-4, 0.02, 0.3])
    counts = rng.negative_binomial(1.5, 1.5 / (1.5 + np.exp(eta))).astype(float)
    u = np.column_stack([np.zeros(n), eta - 1.0, 0.5 * eta]) + rng.gumbel(size=(n, 3))
    return X, counts, np.argmax(u, axis=1).astype(float)


def _classic(model, y):
    w = np.ones(len(y))
    theta, _, _ = limited.maximise(model.loglike, model.start, w, 200, 1e-12,
                                   model.score if model.score_in_fit else None)
    cov = limited.covariance("classic", model.loglike, theta, w, [], score=model.score)
    return theta, np.sqrt(np.diag(cov))


def test_multinomial_against_the_closed_form(data):
    X, _, outcome = data
    model = limited.build(pmx.Multinomial(), outcome, X, ["const", "income", "age", "d"])
    theta, se = _classic(model, outcome)
    k = X.shape[1]
    B = theta.reshape(2, k)
    expo = np.exp(np.column_stack([X @ b for b in B]))
    P = expo / (1 + expo.sum(axis=1, keepdims=True))
    H = np.zeros((2 * k, 2 * k))
    for a in range(2):
        for b in range(2):
            H[a * k:(a + 1) * k, b * k:(b + 1) * k] = -(X * (P[:, a] * ((a == b) - P[:, b]))[:, None]).T @ X
    np.testing.assert_allclose(se, np.sqrt(np.diag(np.linalg.inv(-H))), rtol=1e-9)


def test_nb2_against_statsmodels_analytic_hessian(data):
    X, counts, _ = data
    model = limited.build(pmx.NegativeBinomial(), counts, X, ["const", "income", "age", "d"])
    theta, se = _classic(model, counts)
    reference = sm.NegativeBinomial(counts, X, loglike_method="nb2").fit(disp=0, method="newton", maxiter=200)
    np.testing.assert_allclose(theta[:-1], reference.params[:-1], rtol=1e-8)
    J = np.eye(len(theta))
    J[-1, -1] = reference.params[-1]  # statsmodels' Hessian is in alpha, pymetrix's theta has log alpha
    exact = np.sqrt(np.diag(np.linalg.inv(-(J @ reference.model.hessian(reference.params) @ J))))
    np.testing.assert_allclose(se, exact, rtol=1e-9)


def test_scaled_hessian_of_a_quadratic_is_exact():
    A = np.array([[4.0, 1.0, 0.0], [1.0, 3e6, 2e3], [0.0, 2e3, 5e-4]])
    x = np.array([1.0, 1e-4, 300.0])
    np.testing.assert_allclose(hessian_scaled(lambda t: -0.5 * t @ A @ t, x), -A, rtol=1e-7, atol=1e-9)


def test_scaled_jacobian_of_a_quadratics_gradient_is_exact():
    A = np.array([[4.0, 1.0, 0.0], [1.0, 3e6, 2e3], [0.0, 2e3, 5e-4]])
    x = np.array([1.0, 1e-4, 300.0])
    np.testing.assert_allclose(jacobian_scaled(lambda t: -A @ t, x, np.diag(A)), -A, rtol=1e-7, atol=1e-9)


def test_both_derivatives_agree_where_the_model_has_a_score(data):
    """The NB2 Hessian from its score and from second differences of its log likelihood."""
    X, counts, _ = data
    model = limited.build(pmx.NegativeBinomial(), counts, X, ["const", "income", "age", "d"])
    w = np.ones(len(counts))
    theta, _, _ = limited.maximise(model.loglike, model.start, w, 200, 1e-12, model.score)
    with_score = limited.covariance("classic", model.loglike, theta, w, [], score=model.score)
    without = limited.covariance("classic", model.loglike, theta, w, [])
    np.testing.assert_allclose(np.diag(without), np.diag(with_score), rtol=1e-6)
