"""Decision trees, extra trees and support vector machines; the classifiers; and the settings search. Each learner and
classifier against scikit-learn (or XGBoost, LightGBM) called directly on the same expanding-window folds with the
same seeds; the scores (log loss, Brier score, ROC area, accuracy) and the confusion table against sklearn.metrics;
the tree table against the fitted tree's own arrays; the settings search against fitting each combination directly;
the dialogs' recorded calls replayed."""

import warnings

import numpy as np
import pandas as pd
import pytest

sklearn = pytest.importorskip("sklearn")

import sklearn.calibration  # noqa: E402, F811
import sklearn.compose  # noqa: E402
import sklearn.ensemble  # noqa: E402
import sklearn.metrics  # noqa: E402
import sklearn.model_selection  # noqa: E402
import sklearn.neighbors  # noqa: E402
import sklearn.pipeline  # noqa: E402
import sklearn.preprocessing  # noqa: E402
import sklearn.svm  # noqa: E402
import sklearn.tree  # noqa: E402

from pymetrix import (Dataset, DecisionTree, DecisionTreeClassifier, Equation, ExtraTrees, ExtraTreesClassifier,  # noqa: E402
                      GradientBoostingClassifier, NearestNeighboursClassifier, RandomForest, RandomForestClassifier, SupportVectorClassifier,
                      SupportVectorMachine, classification_scores, tune_learner)
from pymetrix.errors import SpecificationError  # noqa: E402

FORMULA = "y ~ x1 + x2 + x3"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 180
    idx = pd.period_range("1975Q1", periods=n, freq="Q", name="time")
    X = rng.normal(size=(n, 3))
    frame = pd.DataFrame(X, index=idx, columns=["x1", "x2", "x3"])
    frame["y"] = X[:, 0] + 0.6 * X[:, 1] ** 2 - 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)
    p = 1 / (1 + np.exp(-(1.4 * X[:, 0] - X[:, 1] - 0.4)))
    frame["event"] = (rng.uniform(size=n) < p).astype(float)
    frame["regime"] = np.where(X[:, 0] + 0.3 * rng.normal(size=n) > 0.6, "boom",
                               np.where(X[:, 0] + 0.3 * rng.normal(size=n) < -0.6, "bust", "calm"))
    return Dataset.from_frame(frame)


def _X(data):
    return data.frame[["x1", "x2", "x3"]].to_numpy()


def _scaled(model):
    return sklearn.pipeline.make_pipeline(sklearn.preprocessing.StandardScaler(), model)


def _folds(n, k):
    return list(sklearn.model_selection.TimeSeriesSplit(n_splits=k).split(np.zeros(n)))


# ---------------------------------------------------------------------------------------------
# regression: decision tree, extra trees, support vector machine


REGRESSORS = [
    (DecisionTree(max_depth=3, min_leaf=4, seed=2),
     lambda: sklearn.tree.DecisionTreeRegressor(max_depth=3, min_samples_leaf=4, random_state=2)),
    (DecisionTree(max_depth=None, min_leaf=2, pruning=0.02, min_split=6, criterion="absolute_error", seed=1),
     lambda: sklearn.tree.DecisionTreeRegressor(max_depth=None, min_samples_leaf=2, random_state=1, ccp_alpha=0.02, min_samples_split=6,
                                                criterion="absolute_error")),
    (ExtraTrees(trees=40, seed=3),
     lambda: sklearn.ensemble.ExtraTreesRegressor(n_estimators=40, min_samples_leaf=5, max_features=0.5, random_state=3)),
    (ExtraTrees(trees=30, seed=3, min_leaf=2, max_features=1.0, max_depth=5, min_split=4, bootstrap=True, max_samples=0.7, pruning=0.001),
     lambda: sklearn.ensemble.ExtraTreesRegressor(n_estimators=30, min_samples_leaf=2, max_features=1.0, random_state=3, max_depth=5,
                                                  min_samples_split=4, bootstrap=True, max_samples=0.7, ccp_alpha=0.001)),
    (SupportVectorMachine(),
     lambda: sklearn.compose.TransformedTargetRegressor(_scaled(sklearn.svm.SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                                                        transformer=sklearn.preprocessing.StandardScaler())),
    (SupportVectorMachine(kernel="poly", C=3.0, epsilon=0.2, gamma=0.5, degree=2, coef0=1.0),
     lambda: sklearn.compose.TransformedTargetRegressor(_scaled(sklearn.svm.SVR(kernel="poly", C=3.0, epsilon=0.2, gamma=0.5, degree=2, coef0=1.0)),
                                                        transformer=sklearn.preprocessing.StandardScaler())),
    (SupportVectorMachine(kernel="linear", C=0.5, folds=4),
     lambda: sklearn.compose.TransformedTargetRegressor(_scaled(sklearn.svm.SVR(kernel="linear", C=0.5, epsilon=0.1)),
                                                        transformer=sklearn.preprocessing.StandardScaler())),
]


@pytest.mark.reference("DecisionTree", "ExtraTrees", "SupportVectorMachine", ref="scikit-learn (wrapped), fitted directly on the same folds",
                       what="in-sample predictions and cross-validated RMSE under every setting", tol="1e-12")
@pytest.mark.parametrize("method, direct", REGRESSORS, ids=lambda m: type(m).__name__ if not callable(m) or hasattr(m, "folds") else "")
def test_regression_learners_are_scikit_learn_on_the_same_folds(data, method, direct):
    X, y = _X(data), data.frame["y"].to_numpy()
    fit = Equation(FORMULA).fit(data, method=method)
    assert fit.fitted.to_numpy() == pytest.approx(direct().fit(X, y).predict(X), rel=1e-12, abs=1e-12)
    errors = [y[test] - direct().fit(X[train], y[train]).predict(X[test]) for train, test in _folds(len(y), method.folds)]
    assert fit.cv_rmse == pytest.approx(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))), rel=1e-12)
    assert np.isfinite(fit.stats["cv_r2"]) and fit.provenance.seed == getattr(method, "seed", None)


def test_defaults_are_not_passed_and_settings_are_checked(data):
    record = Equation(FORMULA).fit(data, method=DecisionTree()).provenance.options["stages"]["model"]
    assert record == {"max_depth": 4, "min_samples_leaf": 5, "random_state": 0}
    record = Equation(FORMULA).fit(data, method=ExtraTrees(trees=10)).provenance.options["stages"]["model"]
    assert set(record) == {"n_estimators", "min_samples_leaf", "max_features", "random_state"}
    with pytest.raises(SpecificationError, match="bootstrap"):
        ExtraTrees(max_samples=0.5)
    with pytest.raises(SpecificationError, match="C is above 0"):
        SupportVectorMachine(C=0)


@pytest.mark.reference("DecisionTree", ref="the fitted scikit-learn tree's own arrays (tree_, apply)", what="the tree table: splits, counts, leaf predictions",
                       tol="exact")
def test_the_tree_table_is_the_fitted_tree(data):
    X = _X(data)
    fit = Equation(FORMULA).fit(data, method=DecisionTree(max_depth=3))
    table = fit.tree().to_frame()
    tree = fit.model.tree_
    assert len(table) == tree.node_count  # every node once: the root, then each branch depth first
    assert table["observations"].iloc[0] == len(X) and table["prediction"].iloc[0] == pytest.approx(data.frame["y"].mean())
    leaves = table[table["leaf"] == "yes"]
    assert len(leaves) == tree.n_leaves and leaves["observations"].sum() == len(X)
    ids, counts = np.unique(fit.model.apply(X), return_counts=True)  # each leaf's observations and mean outcome
    means = {i: data.frame["y"].to_numpy()[fit.model.apply(X) == i].mean() for i in ids}
    assert sorted(leaves["observations"]) == sorted(counts)
    assert sorted(leaves["prediction"]) == pytest.approx(sorted(means.values()))
    first = f"x{tree.feature[0] + 1} <= {tree.threshold[0]:.6g}"
    assert table.index[1] == "|--- " + first
    assert len(fit.tree(max_depth=1).rows) == 3  # the root and its two branches
    from pymetrix.views import view_sections

    assert "Tree" in [name for name, _ in view_sections(fit)]
    with pytest.raises(SpecificationError, match="one tree"):
        Equation(FORMULA).fit(data, method=RandomForest(trees=10)).tree()


def test_tree_shap_reads_the_new_trees(data):
    pytest.importorskip("shap")
    for method in (DecisionTree(max_depth=3), ExtraTrees(trees=10)):
        sv = Equation(FORMULA).fit(data, method=method).shap()
        assert sv.explainer == "tree" and sv.additivity_error < 1e-8


# ---------------------------------------------------------------------------------------------
# classifiers


def _cv_proba(make, X, codes, K, folds):
    """Out-of-fold probabilities as pymetrix forms them: windows whose training periods hold one class are skipped,
    and a window that lacks a class gives it probability 0."""
    out, tested = [], []
    for train, test in _folds(len(codes), folds):
        present = np.unique(codes[train])
        if len(present) < 2:
            continue
        P = np.zeros((len(test), K))
        P[:, present] = make().fit(X[train], np.searchsorted(present, codes[train])).predict_proba(X[test])
        out.append(P)
        tested.append(test)
    return np.vstack(out), np.concatenate(tested)


def _classifiers():
    yield (DecisionTreeClassifier(max_depth=3, min_leaf=4, seed=1),
           lambda: sklearn.tree.DecisionTreeClassifier(max_depth=3, min_samples_leaf=4, random_state=1))
    yield (DecisionTreeClassifier(max_depth=None, pruning=0.01, criterion="entropy", balanced=True, min_split=5),
           lambda: sklearn.tree.DecisionTreeClassifier(max_depth=None, min_samples_leaf=5, random_state=0, class_weight="balanced", ccp_alpha=0.01,
                                                       criterion="entropy", min_samples_split=5))
    yield (RandomForestClassifier(trees=40, seed=2, balanced=True, max_depth=6),
           lambda: sklearn.ensemble.RandomForestClassifier(n_estimators=40, min_samples_leaf=5, max_features=0.5, random_state=2,
                                                           class_weight="balanced", max_depth=6))
    yield (ExtraTreesClassifier(trees=40, seed=4, min_leaf=2, criterion="log_loss"),
           lambda: sklearn.ensemble.ExtraTreesClassifier(n_estimators=40, min_samples_leaf=2, max_features=0.5, random_state=4,
                                                         criterion="log_loss"))
    yield (GradientBoostingClassifier(trees=40, seed=5, depth=2, min_leaf=3, max_features=0.7),
           lambda: sklearn.ensemble.GradientBoostingClassifier(n_estimators=40, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=5,
                                                               min_samples_leaf=3, max_features=0.7))
    yield (NearestNeighboursClassifier(k=7, distance_weighted=True, power=1),
           lambda: _scaled(sklearn.neighbors.KNeighborsClassifier(n_neighbors=7, weights="distance", p=1)))
    yield (SupportVectorClassifier(C=2.0, gamma=0.3),
           lambda: sklearn.calibration.CalibratedClassifierCV(_scaled(sklearn.svm.SVC(kernel="rbf", C=2.0, gamma=0.3)), method="sigmoid", cv=5,
                                                              ensemble=False))
    yield (SupportVectorClassifier(kernel="poly", degree=2, coef0=1.0, balanced=True, calibration_folds=3),
           lambda: sklearn.calibration.CalibratedClassifierCV(_scaled(sklearn.svm.SVC(kernel="poly", C=1.0, class_weight="balanced", degree=2,
                                                                                      coef0=1.0)), method="sigmoid", cv=3, ensemble=False))


@pytest.mark.reference("DecisionTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier",
                       "NearestNeighboursClassifier", "SupportVectorClassifier",
                       ref="scikit-learn (wrapped; SVC calibrated by CalibratedClassifierCV), fitted directly on the same folds and seeds",
                       what="in-sample and cross-validated probabilities, binary and three classes", tol="1e-12")
@pytest.mark.parametrize("outcome", ["event", "regime"])
@pytest.mark.parametrize("method, direct", list(_classifiers()), ids=lambda m: type(m).__name__ if hasattr(m, "folds") else "")
def test_classifiers_are_scikit_learn_on_the_same_folds(data, method, direct, outcome):
    _check_classifier(data, method, direct, outcome)


def _check_classifier(data, method, direct, outcome):
    X = _X(data)
    raw = data.frame[outcome].to_numpy()
    classes = sorted(set(raw), key=str)
    codes = np.searchsorted(np.array(classes), raw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing deprecated on the way (SVC's probability=True is)
        fit = Equation(f"{outcome} ~ x1 + x2 + x3").fit(data, method=method)
    assert fit.classes == tuple(str(int(c)) if isinstance(c, float) else c for c in classes)
    model = direct().fit(X, codes)
    assert fit.probabilities().to_numpy() == pytest.approx(model.predict_proba(X), rel=1e-12, abs=1e-12)
    P, tested = _cv_proba(direct, X, codes, len(classes), method.folds)
    assert fit.cv_proba.to_numpy() == pytest.approx(P, rel=1e-12, abs=1e-12)
    assert list(fit.cv_proba.index) == list(data.frame.index[tested])
    assert fit.stats["cv_log_loss"] == pytest.approx(sklearn.metrics.log_loss(codes[tested], P, labels=range(len(classes))), rel=1e-12)
    assert fit.provenance.resolved["classes"] == list(fit.classes) and fit.provenance.seed == getattr(method, "seed", None)


@pytest.mark.reference("XGBoostClassifier", "LightGBMClassifier", ref="xgboost.XGBClassifier and lightgbm.LGBMClassifier, fitted directly on the same folds",
                       what="in-sample and cross-validated probabilities, binary and three classes", tol="1e-12")
def test_xgboost_and_lightgbm_classifiers_are_their_libraries(data):
    from pymetrix import LightGBMClassifier, XGBoostClassifier

    cases = []
    if __import__("importlib.util").util.find_spec("xgboost"):
        import xgboost

        cases.append((XGBoostClassifier(trees=30, depth=2, seed=3, l2=2.0),
                      lambda: xgboost.XGBClassifier(n_estimators=30, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=3, reg_lambda=2.0,
                                                    n_jobs=1, tree_method="hist")))
    if __import__("importlib.util").util.find_spec("lightgbm"):
        import lightgbm

        cases.append((LightGBMClassifier(trees=30, leaves=7, min_leaf=5, seed=3),
                      lambda: lightgbm.LGBMClassifier(n_estimators=30, learning_rate=0.05, num_leaves=7, min_child_samples=5, subsample=0.8,
                                                      subsample_freq=1, random_state=3, n_jobs=1, deterministic=True, force_row_wise=True,
                                                      verbosity=-1)))
    if not cases:
        pytest.skip("neither xgboost nor lightgbm is installed")
    for method, direct in cases:
        for outcome in ("event", "regime"):
            _check_classifier(data, method, direct, outcome)


@pytest.mark.reference("classification_scores", "FittedClassifier", ref="sklearn.metrics (log_loss, brier_score_loss, roc_auc_score, accuracy_score)",
                       what="log loss, Brier score, ROC area and accuracy, binary and multiclass", tol="1e-12")
def test_the_scores_are_sklearn_metrics(data):
    metrics = sklearn.metrics
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=60)
    P = np.column_stack([1 - (p := np.clip(rng.uniform(size=60), 0, 1)), p])
    P[0] = [1.0, 0.0]  # a certain probability: clipped, as scikit-learn clips it
    s = classification_scores(P, y, threshold=0.4)
    assert s["log_loss"] == pytest.approx(metrics.log_loss(y, P), rel=1e-12)
    assert s["brier"] == pytest.approx(metrics.brier_score_loss(y, P[:, 1]), rel=1e-12)
    assert s["auc"] == pytest.approx(metrics.roc_auc_score(y, P[:, 1]), rel=1e-12)
    assert s["accuracy"] == pytest.approx(metrics.accuracy_score(y, (P[:, 1] >= 0.4).astype(int)))
    y3 = rng.integers(0, 3, size=80)
    P3 = rng.dirichlet([1, 1, 1], size=80)
    s3 = classification_scores(P3, y3)
    assert s3["log_loss"] == pytest.approx(metrics.log_loss(y3, P3), rel=1e-12)
    assert s3["auc"] == pytest.approx(metrics.roc_auc_score(y3, P3, multi_class="ovr", average="macro"), rel=1e-12)
    assert s3["brier"] == pytest.approx(np.mean(np.sum((P3 - np.eye(3)[y3]) ** 2, axis=1)), rel=1e-12)  # Brier (1950): summed over classes
    if "scale_by_half" in __import__("inspect").signature(metrics.brier_score_loss).parameters:  # scikit-learn 1.7 on
        assert s3["brier"] == pytest.approx(metrics.brier_score_loss(y3, P3, scale_by_half=False), rel=1e-12)
    assert s3["accuracy"] == pytest.approx(metrics.accuracy_score(y3, P3.argmax(axis=1)))
    # a fit's scores: the cross-validated ones on the scored periods, the in-sample ones on every period
    fit = Equation("event ~ x1 + x2 + x3").fit(data, method=RandomForestClassifier(trees=30, seed=1))
    y_all = data.frame["event"].to_numpy().astype(int)
    yc = y_all[[data.frame.index.get_loc(i) for i in fit.cv_proba.index]]
    table = fit.scores(threshold=0.3).to_frame()
    assert table.loc["Brier score", "cross-validated"] == pytest.approx(metrics.brier_score_loss(yc, fit.cv_proba.iloc[:, 1]), rel=1e-12)
    assert table.loc["ROC area (AUC)", "in-sample"] == pytest.approx(metrics.roc_auc_score(y_all, fit.predict()), rel=1e-12)
    assert table.loc["observations", "cross-validated"] == len(yc)


@pytest.mark.reference("FittedClassifier", ref="sklearn.metrics (confusion_matrix, roc_curve, roc_auc_score)",
                       what="confusion counts at a threshold and the ROC curve and area of the cross-validated probabilities", tol="exact")
def test_confusion_and_roc_are_sklearn_metrics(data):
    metrics = sklearn.metrics
    fit = Equation("event ~ x1 + x2 + x3").fit(data, method=GradientBoostingClassifier(trees=30, seed=2))
    p = fit.cv_proba["1"].to_numpy()
    y = data.frame["event"].reindex(fit.cv_proba.index).to_numpy().astype(int)
    table = fit.confusion(threshold=0.35)
    tn, fp, fn, tp = metrics.confusion_matrix(y, (p >= 0.35).astype(int)).ravel()
    assert (table.tp, table.fp, table.fn, table.tn) == (tp, fp, fn, tn)
    roc = fit.roc()
    assert roc.auc == pytest.approx(metrics.roc_auc_score(y, p), rel=1e-12)
    fpr, tpr, _ = metrics.roc_curve(y, p, drop_intermediate=False)
    curve = roc.curve
    assert set(zip(np.round(curve["false-alarm rate"], 12), np.round(curve["hit rate"], 12))) == set(zip(np.round(fpr, 12), np.round(tpr, 12)))
    inside = fit.confusion(sample="in-sample")
    assert inside.n == len(data.frame)
    three = Equation("regime ~ x1 + x2 + x3").fit(data, method=RandomForestClassifier(trees=30, seed=1))
    counts = three.confusion().to_frame()
    yc = np.searchsorted(np.array(three.classes), data.frame["regime"].reindex(three.cv_proba.index).to_numpy())
    assert counts.to_numpy() == pytest.approx(metrics.confusion_matrix(yc, three.cv_proba.to_numpy().argmax(axis=1)))
    assert list(counts.index) == ["boom", "bust", "calm"] and three.roc(cls="bust").auc == pytest.approx(
        metrics.roc_auc_score(yc == 1, three.cv_proba["bust"]), rel=1e-12)


def test_outcomes_keep_their_names_and_windows_with_one_class_are_not_scored(data):
    frame = data.frame.copy()
    frame["up"] = frame["x1"] > 0  # true/false
    frame["late"] = np.where(np.arange(len(frame)) >= 60, frame["event"], 0.0)  # the first windows see one class only
    d = Dataset.from_frame(frame)
    fit = Equation("up ~ x2 + x3").fit(d, method=DecisionTreeClassifier())
    assert fit.classes == ("False", "True") and fit.positive == "True" and fit.predict().name == "P(True)"
    assert list(fit.outcome.cat.categories) == ["False", "True"]
    assert set(fit.classify().dropna()) <= {"False", "True"}
    late = Equation("late ~ x1 + x2 + x3").fit(d, method=RandomForestClassifier(trees=20))
    assert late.skipped and "all 0" in late.skipped[0] and len(late.cv_proba) < len(d.frame) - 30
    assert "not scored" in " ".join(late.summary().notes)
    three = Equation("regime ~ x1 + x2 + x3").fit(d, method=DecisionTreeClassifier())
    new = three.probabilities(d, ("2010Q1", "2010Q4"))
    assert list(new.columns) == ["P(boom)", "P(bust)", "P(calm)"] and new.sum(axis=1).to_numpy() == pytest.approx(1.0)
    assert three.tree().columns[-3:] == ["P(boom)", "P(bust)", "P(calm)"]
    with pytest.raises(SpecificationError, match="regression learner"):
        Equation("y ~ x1 + x2").fit(d, method=RandomForestClassifier(trees=10))
    with pytest.raises(Exception, match="classes"):
        three.positive
    with pytest.raises(SpecificationError, match="weights"):
        Equation("event ~ x1").fit(d, method=DecisionTreeClassifier(), weights="x2")


# ---------------------------------------------------------------------------------------------
# the settings search


@pytest.mark.reference("tune_learner", ref="each combination fitted directly (the learner against scikit-learn above)",
                       what="cross-validated RMSE and log loss of every combination, the choice and its refit", tol="exact")
def test_the_settings_search_is_each_combination_fitted_directly(data):
    grid = {"min_leaf": [2, 8], "max_features": [0.5, 1.0]}
    tuned = tune_learner(FORMULA, data, ExtraTrees(trees=20, seed=7, folds=4), grid)
    for _, row in tuned.results.iterrows():
        own = Equation(FORMULA).fit(data, method=ExtraTrees(trees=20, seed=7, folds=4, min_leaf=int(row["min_leaf"]),
                                                             max_features=float(row["max_features"])))
        assert row["cross-validated RMSE"] == own.cv_rmse
    best = tuned.results.loc[tuned.results["cross-validated RMSE"].idxmin()]
    assert best["rank"] == 1 and tuned.best == {"min_leaf": int(best["min_leaf"]), "max_features": float(best["max_features"])}
    assert tuned.fit.cv_rmse == best["cross-validated RMSE"] and tuned.method.min_leaf == tuned.best["min_leaf"]
    assert tuned.provenance.seed == 7 and tuned.provenance.method["tuning"]["combinations"] == 4
    assert len(tuned.summary().rows) == 4 and tuned.summary().index[0] == "1"
    clf = tune_learner("event ~ x1 + x2 + x3", data, DecisionTreeClassifier(seed=1), {"max_depth": [1, 2, 4]}, score="brier")
    for _, row in clf.results.iterrows():
        own = Equation("event ~ x1 + x2 + x3").fit(data, method=DecisionTreeClassifier(seed=1, max_depth=int(row["max_depth"])))
        assert row["cross-validated Brier score"] == own.scores_of("cv")["brier"]
        assert row["cross-validated log loss"] == own.scores_of("cv")["log_loss"]
    assert clf.results.loc[clf.results["rank"] == 1, "cross-validated Brier score"].iloc[0] == clf.results["cross-validated Brier score"].min()
    auc = tune_learner("event ~ x1 + x2 + x3", data, DecisionTreeClassifier(seed=1), {"max_depth": [1, 2, 4]}, score="auc")
    assert auc.results.loc[auc.results["rank"] == 1, "cross-validated ROC area"].iloc[0] == auc.results["cross-validated ROC area"].max()
    with pytest.raises(SpecificationError, match="no setting"):
        tune_learner(FORMULA, data, ExtraTrees(), {"leaves": [1]})
    with pytest.raises(SpecificationError, match="ranked by"):
        tune_learner(FORMULA, data, ExtraTrees(), {"min_leaf": [1]}, score="auc")
    with pytest.raises(SpecificationError, match="folds"):
        tune_learner(FORMULA, data, ExtraTrees(), {"folds": [3, 4]})


def test_the_dialogs_record_calls_that_replay(data):
    from pymetrix.commands import FitEquation, Session, TuneLearner
    from pymetrix.views import view_sections

    session = Session()
    session.objects["data"] = data
    session.run(TuneLearner("y ~ x1 + x2", "min_leaf=[3, 10]", method="DecisionTree", method_settings="max_depth=3, folds=3"))
    record = session.history[-1]
    assert "tune_learner(" in record.code and "DecisionTree(max_depth=3, folds=3)" in record.code and "{'min_leaf': [3, 10]}" in record.code
    namespace = dict(session.namespace) | {"data": data}
    exec(record.code, namespace)
    name = record.outputs[0]
    assert namespace[name].results.equals(session[name].results)
    assert [s for s, _ in view_sections(session[name])][:3] == ["Summary", "Graph", "Chosen fit"]
    session.run(FitEquation("regime ~ x1 + x2", method="RandomForestClassifier", method_settings="trees=20, seed=3"))
    record = session.history[-1]
    assert "method=RandomForestClassifier(trees=20, seed=3)" in record.code
    fit = session[record.outputs[0]]
    assert fit.classes == ("boom", "bust", "calm")
    assert "Confusion" in [s for s, _ in view_sections(fit)]
    assert TuneLearner("y ~ x1", "", method="DecisionTree").validate(session) == ["give at least one setting to search, e.g. min_leaf=[2, 5, 10]"]
