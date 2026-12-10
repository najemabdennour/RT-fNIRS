# core/decoders.py
"""
Registry of scikit-learn classifiers available as decoders, a factory to
build them, and the shared cross-validation and per-fold scoring used by the
Decoder tab and core.feature_importance.
"""
import numpy as np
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
    "svmlinear": lambda: LinearSVC(dual=True, C=1, class_weight='balanced', random_state=RANDOM_STATE),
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
    predictions (binary labels). Returns (f1, auc), both in [0, 1].
    """
    y_pred = model.predict(X_test)
    try:
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    except (AttributeError, IndexError):
        auc = roc_auc_score(y_test, y_pred)
    return f1_score(y_test, y_pred, average='macro'), auc
