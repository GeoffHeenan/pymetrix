"""K-means cluster analysis (pymetrix.clusters): Lloyd's algorithm from k-means++ starts, the silhouette, the choice of
k, by dates and by series.

Cross-checks against scikit-learn (skipped where it is not installed): the same partition and centres as ``KMeans``
on well-separated data; from the same starting centres, the same within-cluster sum of squares to 1e-8; over several
starts, a sum of squares no higher than ``KMeans``'s with as many starts; the silhouette equal to
``silhouette_score`` and ``silhouette_samples`` to 1e-10. And by hand: the silhouette of a small example."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, kmeans, kmeans_k
from pymetrix.clusters import _plus_plus, lloyd, silhouette_samples
from pymetrix.errors import PyMetrixError


def _separated(seed: int = 1, n: int = 150) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0], [0.0, 6.0, 6.0]])
    truth = rng.integers(0, 3, n)
    X = centres[truth] + 0.5 * rng.standard_normal((n, 3))
    index = pd.period_range("2000-01", periods=n, freq="M", name="time")
    return pd.DataFrame(X, index=index, columns=["a", "b", "c"]), truth


def _generic(seed: int = 2, n: int = 200, p: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.period_range("2000-01", periods=n, freq="M", name="time")
    return pd.DataFrame(rng.standard_normal((n, p)), index=index, columns=[f"x{j}" for j in range(p)])


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    table = pd.crosstab(a, b)
    return bool(((table > 0).sum(axis=1) == 1).all() and ((table > 0).sum(axis=0) == 1).all())


@pytest.mark.reference("kmeans", ref="scikit-learn KMeans", what="labels, centres and inertia", tol="1e-10")
def test_well_separated_data_give_scikit_learns_clusters():
    sklearn = pytest.importorskip("sklearn.cluster")
    frame, truth = _separated()
    km = kmeans(frame, ["a", "b", "c"], k=3, standardize=False, seed=0)
    sk = sklearn.KMeans(3, n_init=10, random_state=0).fit(frame.to_numpy())
    assert _same_partition(km.labels.to_numpy(), sk.labels_) and _same_partition(km.labels.to_numpy(), truth)
    # the centres, matched up to the clusters' numbering
    matched = {int(c): int(np.argmin(((sk.cluster_centers_ - km.centroids.loc[c].to_numpy()) ** 2).sum(axis=1))) for c in km.centroids.index}
    for c, j in matched.items():
        np.testing.assert_allclose(km.centroids.loc[c].to_numpy(), sk.cluster_centers_[j], rtol=1e-10, atol=1e-10)
    assert km.inertia == pytest.approx(sk.inertia_, rel=1e-10)
    np.testing.assert_allclose(km.within.sum(), km.inertia)
    assert list(km.sizes) == [int((km.labels == c).sum()) for c in km.sizes.index] and km.sizes.sum() == len(frame)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_from_the_same_starts_lloyd_equals_scikit_learn(k):
    """The same k-means++ centres handed to scikit-learn's Lloyd (tol 0): the same partition and sum of squares."""
    sklearn = pytest.importorskip("sklearn.cluster")
    X = _generic().to_numpy()
    start = _plus_plus(X, k, np.random.default_rng(k))
    labels, centres, inertia, rounds, converged = lloyd(X, start, 300)
    sk = sklearn.KMeans(k, init=start, n_init=1, algorithm="lloyd", tol=0.0, max_iter=300).fit(X)
    assert converged and abs(inertia - sk.inertia_) < 1e-8
    assert _same_partition(labels, sk.labels_)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_on_generic_data_no_worse_than_scikit_learn(k):
    """Over many starts, a within-cluster sum of squares no higher than scikit-learn's best of ten."""
    sklearn = pytest.importorskip("sklearn.cluster")
    frame = _generic()
    km = kmeans(frame, list(frame.columns), k=k, standardize=False, starts=50, seed=0)
    sk = sklearn.KMeans(k, n_init=10, random_state=0).fit(frame.to_numpy())
    assert km.inertia <= sk.inertia_ + 1e-9 * sk.inertia_
    assert km.converged and min(km.inertias) == pytest.approx(km.inertia, rel=1e-14)


@pytest.mark.reference("kmeans", ref="scikit-learn silhouette_score", what="silhouette", tol="1e-10")
def test_silhouette_equals_scikit_learns():
    metrics = pytest.importorskip("sklearn.metrics")
    for frame, k in [(_separated()[0], 3), (_generic(), 4), (_generic(5, 60, 2), 5)]:
        km = kmeans(frame, list(frame.columns), k=k, seed=3)
        X = ((frame - frame.mean()) / frame.std()).to_numpy()
        assert abs(km.mean_silhouette - metrics.silhouette_score(X, km.labels.to_numpy())) < 1e-10
        np.testing.assert_allclose(km.silhouette.to_numpy(), metrics.silhouette_samples(X, km.labels.to_numpy()), atol=1e-10)


def test_silhouette_by_hand():
    """Five points on a line, clusters {0, 1} and {4, 5, 7}; a third cluster of one point has silhouette 0."""
    X = np.array([[0.0], [1.0], [4.0], [5.0], [7.0]])
    labels = np.array([0, 0, 1, 1, 1])
    a0, b0 = 1.0, (4 + 5 + 7) / 3
    a2, b2 = (1 + 3) / 2, (4 + 3) / 2
    a4, b4 = (3 + 2) / 2, (7 + 6) / 2
    want = [(b0 - a0) / b0, ((3 + 4 + 6) / 3 - 1) / ((3 + 4 + 6) / 3), (b2 - a2) / b2, ((5 + 4) / 2 - (1 + 2) / 2) / ((5 + 4) / 2),
            (b4 - a4) / b4]
    np.testing.assert_allclose(silhouette_samples(X, labels), want, rtol=1e-14)
    alone = silhouette_samples(X, np.array([0, 0, 1, 1, 2]))
    assert alone[4] == 0.0
    with pytest.raises(PyMetrixError, match="two clusters"):
        silhouette_samples(X, np.zeros(5, int))


def test_the_same_seed_gives_the_same_clusters():
    frame = _generic()
    one = kmeans(frame, list(frame.columns), k=4, seed=7, starts=3)
    two = kmeans(frame, list(frame.columns), k=4, seed=7, starts=3)
    assert one.labels.equals(two.labels) and one.centroids.equals(two.centroids) and one.inertias == two.inertias
    other = kmeans(frame, list(frame.columns), k=4, seed=8, starts=3)
    assert other.inertias != one.inertias  # other starts
    # clusters numbered in the order they first appear
    first = list(dict.fromkeys(one.labels.tolist()))
    assert first == sorted(first) == [1, 2, 3, 4]


def test_standardised_centres_and_centres_in_units():
    frame, _ = _separated()
    frame["b"] *= 100.0  # in other units: standardising makes it count as the others do
    km = kmeans(Dataset.from_frame(frame), ["a", "b", "c"], k=3)
    z = (frame - frame.mean()) / frame.std()
    for c in km.centroids.index:
        members = km.labels == c
        np.testing.assert_allclose(km.centroids.loc[c].to_numpy(), z[members.to_numpy()].mean().to_numpy(), atol=1e-12)
        np.testing.assert_allclose(km.centres.loc[c].to_numpy(), frame[members.to_numpy()].mean().to_numpy(), rtol=1e-12)
    assert km.provenance is not None and km.provenance.seed == 0


def test_by_series_groups_series_that_move_together():
    rng = np.random.default_rng(4)
    index = pd.period_range("2000Q1", periods=80, freq="Q", name="time")
    f1, f2 = rng.standard_normal(80).cumsum(), rng.standard_normal(80).cumsum()
    frame = pd.DataFrame({"a1": f1 + 0.2 * rng.standard_normal(80), "a2": 3 * f1 + rng.standard_normal(80),
                          "b1": f2 + 0.2 * rng.standard_normal(80), "b2": -1 + f2 + 0.3 * rng.standard_normal(80),
                          "a3": 10 + f1}, index=index)
    km = kmeans(Dataset.from_frame(frame), list(frame.columns), k=2, by="series")
    assert km.labels["a1"] == km.labels["a2"] == km.labels["a3"] != km.labels["b1"] == km.labels["b2"]
    assert list(km.centroids.columns) == [str(p) for p in index] and km.centroids.shape == (2, 80)
    with pytest.raises(PyMetrixError, match="no dates"):
        km.regime()


def test_missing_dates_dropped_or_refused():
    frame = _generic()
    frame.iloc[[3, 50], 1] = np.nan
    km = kmeans(Dataset.from_frame(frame), list(frame.columns), k=3)
    assert km.dropped == (str(frame.index[3]), str(frame.index[50])) and len(km.labels) == len(frame) - 2
    assert "Left out for missing values: 2 dates" in " ".join(km.summary().notes)
    with pytest.raises(PyMetrixError, match="missing value"):
        kmeans(Dataset.from_frame(frame), list(frame.columns), k=3, missing="refuse")
    with pytest.raises(PyMetrixError, match="k is between 2"):
        kmeans(frame, list(frame.columns), k=1)
    with pytest.raises(PyMetrixError, match="no series"):
        kmeans(Dataset.from_frame(frame), ["nope"], k=2)


def test_choosing_k():
    frame, _ = _separated()
    choice = kmeans_k(Dataset.from_frame(frame), ["a", "b", "c"], k=range(2, 7), starts=5)
    t = choice.to_frame()
    assert list(t.index) == [2, 3, 4, 5, 6] and choice.best == 3  # three well-separated clusters
    for k in t.index:
        one = kmeans(Dataset.from_frame(frame), ["a", "b", "c"], k=k, starts=5)
        assert t.loc[k, "within SS"] == pytest.approx(one.inertia, rel=1e-12)
        assert t.loc[k, "silhouette"] == pytest.approx(one.mean_silhouette, rel=1e-12)
    assert (t["within SS"].diff().dropna() < 0).all()  # more clusters, less within
    assert len(choice.plot().panels) == 2 and "k = 3" in " ".join(choice.table().notes)


def test_views_and_figures():
    from pymetrix.views import view_sections

    frame, _ = _separated()
    km = kmeans(Dataset.from_frame(frame), ["a", "b", "c"], k=3)
    titles = [t for t, _ in view_sections(km)]
    assert titles[:5] == ["Summary", "Graph", "Centres", "Clusters", "Centres in units"]
    assert km.centroid_plot().panels[0].layers[0].values.shape == (3, 3)
    assert km.summary().to_frame()["size"].sum() == len(frame)
    assert km.regime().index.equals(frame.index)
    assert "3 clusters of 150 dates" in repr(km)
