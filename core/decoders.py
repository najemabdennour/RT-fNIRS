# core/decoders.py
"""
Registry of scikit-learn classifiers available as decoders, a factory to
build them, and the shared cross-validation and per-fold scoring used by the
Decoder tab and core.feature_importance.
"""
import os
import time
import warnings
from collections import Counter
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              BaggingClassifier, AdaBoostClassifier, GradientBoostingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

RANDOM_STATE = 12345
# Decoder key -> factory returning a fresh, unfitted classifier
DECODER_REGISTRY = {
    "svm": lambda: CalibratedClassifierCV(SVC(class_weight='balanced', random_state=RANDOM_STATE), ensemble=False),
    # max_iter=1000 on purpose (measured on real sets, 3096 features): sample-level files never
    # converge (still not at 10000), and extra iterations only cost time (~linearly) and lowered F1
    # (62.8% at 1000 vs 53.8% at 3000); trial-averaged files need ~5000 to converge, for < 1 F1 point.
    # Non-convergence is reported in the Decoder tab console.
    "svmlinear": lambda: LinearSVC(dual=True, C=1, max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
    "decisiontree": lambda: DecisionTreeClassifier(max_depth=15, class_weight='balanced', random_state=RANDOM_STATE),
    "extratree": lambda: ExtraTreeClassifier(max_depth=15, class_weight='balanced', random_state=RANDOM_STATE),
    "randomforest": lambda: RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=RANDOM_STATE),
    "extratrees": lambda: ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=RANDOM_STATE),
    "bagging": lambda: BaggingClassifier(n_estimators=50, random_state=RANDOM_STATE),
    "gradientboosting": lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE),
    "adaboost": lambda: AdaBoostClassifier(random_state=RANDOM_STATE),
    "naivebayes": lambda: GaussianNB(),
    "kneighbors": lambda: KNeighborsClassifier(),
    "mlp": lambda: MLPClassifier(max_iter=500, random_state=RANDOM_STATE),
    "sgd": lambda: SGDClassifier(random_state=RANDOM_STATE),
    "logisticregression": lambda: LogisticRegression(solver='lbfgs', max_iter=1000, random_state=RANDOM_STATE)
}


# joblib's notice when an aborted parallel evaluation drops its pending folds - expected, not a problem.
warnings.filterwarnings("ignore", message=r".*tasks which were still being processed by the workers have been cancelled",
                        category=UserWarning)

# Warnings from other threads caught while a fold ran, already shown again (shown once per location).
_REEMITTED = set()

# Decoders whose fit can use every CPU core (n_jobs) - used when training the final model.
PARALLEL_FIT_DECODERS = ["randomforest", "extratrees"]

# Decoders exposing feature_importances_ after fitting (usable for tree importance ranking).
TREE_DECODERS = ["extratrees", "randomforest", "gradientboosting", "decisiontree", "extratree", "adaboost"]


class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    First step of a decoder trained on a channel selection: keeps only the
    given feature columns, by name, from a DataFrame. The saved model then
    carries its own selection - the live pipeline can pass every channel, in
    any order, and the model picks its features.

    Args:
        columns: the feature column names to keep (in this order).
    """

    def __init__(self, columns=None):
        """Stores the columns to keep (sklearn convention: no other work here)."""
        self.columns = columns

    def fit(self, X, y=None):
        """Records the input column names; X must be a DataFrame holding every selected column."""
        self._check(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Returns X's selected columns (a DataFrame, in the stored order)."""
        self._check(X)
        return X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        """Names of the kept features."""
        return np.asarray(self.columns, dtype=object)

    def _check(self, X):
        """Raises a clear error when X is not a DataFrame or lacks selected columns."""
        if not hasattr(X, 'columns'):
            raise TypeError("ColumnSelector needs a DataFrame with named feature columns.")
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f"{len(missing)} feature(s) the model was trained on are missing from the input, "
                           f"e.g. {missing[:5]} - the live pipeline must produce the same channels.")


def decoder_selection(preprocessing=False, selected_method="extratrees", feature_columns=None):
    """
    Builds a fresh, unfitted decoder for a DECODER_REGISTRY key.

    With preprocessing=True, returns a Pipeline of VarianceThreshold followed
    by the classifier. Otherwise returns the bare classifier, except for
    'extratrees', which is wrapped in a single-step Pipeline. Feature scaling
    is not done here; it belongs to the offline pipeline's 'scaling' step.

    feature_columns: optional list of feature names (a channel selection,
    see core.feature_importance). The pipeline then starts with a
    ColumnSelector keeping only those columns, so it must be fitted on and
    given DataFrames.

    Raises ValueError for an unknown key.
    """
    if selected_method not in DECODER_REGISTRY:
        raise ValueError(f"Selected decoder method key '{selected_method}' is not registered.")

    classifier = DECODER_REGISTRY[selected_method]()

    if feature_columns is not None:
        steps = [ColumnSelector(list(feature_columns))] + ([VarianceThreshold()] if preprocessing else [])
        return make_pipeline(*steps, classifier)

    if preprocessing:
        return make_pipeline(VarianceThreshold(), classifier)

    if selected_method == "extratrees":
        return make_pipeline(ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=RANDOM_STATE))

    return classifier


def build_cv(method):
    """
    Cross-validation splitter for a Decoder-tab strategy name.

    'leaveonegroupout': one run left out per fold (groups = run).
    'stratifiedshufflesplit': 10 stratified random splits (10% test), seeded
    with RANDOM_STATE so results are reproducible.
    """
    if method == "leaveonegroupout":
        return LeaveOneGroupOut()
    return StratifiedShuffleSplit(n_splits=10, random_state=RANDOM_STATE)


def score_fold(model, X_test, y_test):
    """
    Macro F1 and ROC AUC of a fitted model on one test fold.

    ROC AUC uses predict_proba's second column when available, else the hard
    predictions (binary labels); it is NaN when undefined (a single-class
    test fold). Returns (f1, auc), both in [0, 1].
    """
    y_pred = model.predict(X_test)
    try:
        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except (AttributeError, IndexError):
            auc = roc_auc_score(y_test, y_pred)
    except ValueError:  # e.g. a test fold holding a single class: AUC is undefined
        auc = float('nan')
    return f1_score(y_test, y_pred, average='macro'), auc


def set_fit_n_jobs(model, n_jobs):
    """
    Sets n_jobs on a PARALLEL_FIT_DECODERS classifier (bare, or the last step
    of a Pipeline); other models are left unchanged. Use n_jobs=-1 to fit on
    every core, then None before saving, so live single-trial predictions
    do not pay the thread start-up cost. Returns True if it was set.
    """
    estimator = model.steps[-1][1] if hasattr(model, 'steps') else model
    if isinstance(estimator, (RandomForestClassifier, ExtraTreesClassifier)):
        estimator.set_params(n_jobs=n_jobs)
        return True
    return False


def parallel_fold_jobs(n_folds):
    """Worker processes for parallel folds: one per fold, at most the CPU count."""
    return max(1, min(n_folds, os.cpu_count() or 1))


def _is_fit_warning(record):
    """
    True when a caught warning came from model fitting/scoring (library code
    or this module) rather than from another thread of the application.
    """
    filename = (record.filename or "").replace(os.sep, "/")
    return "-packages/" in filename or filename.endswith("core/decoders.py")


def _summarize_warning(record):
    """'Category: first line of the message' (shortened) for console summaries."""
    text = str(record.message).strip().splitlines()[0] if str(record.message).strip() else ""
    return f"{record.category.__name__}: {text[:160]}"


def _run_fold(decoder_key, X, y, train_idx, test_idx, fold, test_groups):
    """
    Fits and scores one cross-validation fold (runs in a worker process
    when folds are parallel). Warnings raised by the fit are caught and
    returned in the record (as 'warnings': {summary: count}); unrelated
    warnings from other threads are shown again as usual.
    """
    info = {'fold': fold, 'n_train': len(train_idx), 'n_test': len(test_idx), 'test_groups': test_groups}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = decoder_selection(preprocessing=True, selected_method=decoder_key)
        t0 = time.perf_counter()
        model.fit(_take(X, train_idx), _take(y, train_idx))
        info['fit_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        info['f1'], info['auc'] = score_fold(model, _take(X, test_idx), _take(y, test_idx))
        info['score_s'] = time.perf_counter() - t0
    own = [w for w in caught if _is_fit_warning(w)]
    for w in caught:  # warnings filters are process-wide: give back the ones that are not ours
        key = (w.category, str(w.message), w.filename, w.lineno)
        if not _is_fit_warning(w) and key not in _REEMITTED:  # once per location, like the default filter
            _REEMITTED.add(key)
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)
    info['warnings'] = dict(Counter(_summarize_warning(w) for w in own))
    return info


def _take(data, idx):
    """Row subset by position, for DataFrames/Series or numpy arrays."""
    return data.iloc[idx] if hasattr(data, 'iloc') else data[idx]


class EvaluationCancelled(Exception):
    """Raised by cross_validate_decoder when its callback asks to stop."""


def cross_validate_decoder(decoder_key, X, y, groups, cv_method, callback=None, n_jobs=1):
    """
    Cross-validates one registered decoder, fold by fold, reporting as it goes.

    Each fold fits a fresh decoder_selection(preprocessing=True) pipeline on
    the training part and scores it with score_fold on the test part.

    Args:
        decoder_key: a DECODER_REGISTRY key.
        X, y: features (DataFrame) and labels (Series).
        groups: CV groups (run per sample), used by leave-one-group-out.
        cv_method: a build_cv strategy name.
        callback: optional callback(phase, fold, n_folds, info), returning
            False to stop (raises EvaluationCancelled). Sequential runs call
            'fit' before each fold (info has fold, n_train, n_test,
            test_groups) and 'done' after it (info is the fold record). Parallel runs call 'start' once
            (fold 0; info has n_jobs) and then 'done' as each fold finishes,
            in completion order. info['n_done'] counts finished folds.
        n_jobs: 1 runs folds one after another on this thread; >1 runs up
            to that many folds at once in separate processes (joblib/loky;
            large arrays are shared through memory-mapping). Results match
            the sequential run up to floating-point differences (the worker
            processes use fewer BLAS threads, which can move where an
            iterative solver such as lbfgs stops on a flat optimum).

    Returns:
        Fold records sorted by fold: fold, n_train, n_test, test_groups, f1,
        auc (in [0, 1]; auc may be NaN), fit_s, score_s, and warnings (dict
        of 'Category: message' -> count, raised while fitting/scoring).
    """
    groups = np.asarray(groups)
    splits = list(build_cv(cv_method).split(X, y, groups=groups))
    n_folds = len(splits)
    jobs = [(fold, train, test, sorted(np.unique(groups[test]).tolist()))
            for fold, (train, test) in enumerate(splits, start=1)]

    def report(phase, fold, info):
        """Calls the callback; stops the evaluation if it returns False."""
        if callback is not None and callback(phase, fold, n_folds, info) is False:
            raise EvaluationCancelled()

    records = []
    if n_jobs is None or n_jobs <= 1 or n_folds <= 1:
        for fold, train_idx, test_idx, test_groups in jobs:
            report('fit', fold, {'fold': fold, 'n_train': len(train_idx), 'n_test': len(test_idx),
                                 'test_groups': test_groups, 'n_done': len(records)})
            info = _run_fold(decoder_key, X, y, train_idx, test_idx, fold, test_groups)
            records.append(info)
            report('done', fold, {**info, 'n_done': len(records)})
        return records

    n_jobs = min(n_jobs, n_folds)
    report('start', 0, {'n_jobs': n_jobs, 'n_done': 0, 'n_train': len(jobs[0][1]), 'n_test': len(jobs[0][2])})
    # numpy arrays (not DataFrames) so joblib memory-maps them instead of pickling a copy per task.
    X_arr, y_arr = np.ascontiguousarray(np.asarray(X)), np.asarray(y)
    tasks = (delayed(_run_fold)(decoder_key, X_arr, y_arr, train, test, fold, tg) for fold, train, test, tg in jobs)
    results = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(tasks)
    try:
        for info in results:
            records.append(info)
            report('done', info['fold'], {**info, 'n_done': len(records)})
    finally:
        if hasattr(results, 'close'):
            results.close()  # on cancel: drop the folds not started yet
    return sorted(records, key=lambda r: r['fold'])
