# core/feature_importance.py
"""
Feature / channel importance ranking and selection for the Decoder tab.

Ranks every feature - or every channel, grouping a channel's features (its
two wavelengths, or HbO/HbR) with core.montage.pair_key - by how much a
decoder relies on it, across cross-validation folds:

  'tree'         impurity importance (feature_importances_) of a tree
                 ensemble fitted on each training fold. Fast. A channel's
                 importance is the sum of its features'.
  'permutation'  drop in macro F1 on each held-out fold when a feature (or
                 all features of a channel together) is randomly permuted.
                 Works with any registered decoder and measures what
                 generalizes; slower.

Each fold's importances are normalized to sum to 100 %, then averaged; the
spread across folds and how often an item is in a fold's top k show how
stable the ranking is. select() turns a ranking into a channel selection
(top N, top %, importance threshold, cumulative importance), and
nested_selection_evaluation() measures a selection's effect honestly, by
ranking and selecting inside each outer training fold only.

No Qt dependency. Long loops report through progress(done, total, message);
a progress callback returning False cancels with RankingCancelled.
"""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from core.decoders import DECODER_REGISTRY, RANDOM_STATE, decoder_selection, score_fold
from core.montage import pair_key

METHODS = ('tree', 'permutation')
LEVELS = ('channel', 'feature')
SELECTION_MODES = {
    'top_n': "Top N",
    'top_percent': "Top % of all",
    'threshold': "Importance at or above (%)",
    'cumulative': "Cumulative importance up to (%)",
}
# Permuted copies predicted per decoder call (bounds memory, amortizes call overhead).
_PERMUTATION_BATCH = 64


class RankingCancelled(Exception):
    """Raised when the progress callback asks to stop."""


@dataclass
class ImportanceResult:
    """
    A cross-validated importance ranking.

    Attributes:
        names: ranked items (channels or features), in input order.
        groups: item name -> its feature columns.
        fold_importance: (folds x items) importances, each row summing to 100 %.
        fold_scores: macro F1 of the ranking model on each held-out fold.
        method, level, decoder_key: how the ranking was made.
        n_repeats: permutation repeats (permutation method).
    """
    names: list
    groups: dict
    fold_importance: np.ndarray
    fold_scores: list
    method: str
    level: str
    decoder_key: str
    n_repeats: int = 0
    _order: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        """Fixes the ranking order: mean importance descending, ties by name."""
        mean = self.fold_importance.mean(axis=0)
        self._order = np.array(sorted(range(len(self.names)), key=lambda i: (-mean[i], self.names[i])), dtype=int)

    @property
    def mean_importance(self):
        """Mean importance (%) per item, in input order."""
        return self.fold_importance.mean(axis=0)

    def ranked(self, top_k=None):
        """
        The ranking table, best first: rank, name, importance_pct (mean over
        folds), std_pct (spread over folds), cumulative_pct, n_features and,
        with top_k, in_top_k_pct (% of folds where the item was in that
        fold's top top_k).
        """
        mean = self.mean_importance[self._order]
        table = pd.DataFrame({
            'rank': np.arange(1, len(self._order) + 1),
            'name': [self.names[i] for i in self._order],
            'importance_pct': mean,
            'std_pct': self.fold_importance.std(axis=0)[self._order],
            'cumulative_pct': np.cumsum(mean),
            'n_features': [len(self.groups[self.names[i]]) for i in self._order],
        })
        if top_k:
            table['in_top_k_pct'] = self.top_frequency(top_k)[self._order]
        return table

    def top_frequency(self, k):
        """% of folds in which each item (input order) is among that fold's k most important."""
        k = int(min(max(k, 0), len(self.names)))
        if k == 0 or not len(self.fold_importance):
            return np.zeros(len(self.names))
        top = np.argsort(-self.fold_importance, axis=1, kind='stable')[:, :k]
        counts = np.bincount(top.ravel(), minlength=len(self.names))
        return 100.0 * counts / len(self.fold_importance)

    def select(self, mode, value):
        """
        Item names chosen by a selection rule, best first.

        mode: 'top_n' (the value best items), 'top_percent' (value % of all
        items, at least one), 'threshold' (items with mean importance >= value
        %), 'cumulative' (the fewest best items whose importance adds up to
        at least value %).
        """
        names = [self.names[i] for i in self._order]
        mean = self.mean_importance[self._order]
        if mode == 'top_n':
            k = int(value)
        elif mode == 'top_percent':
            k = math.ceil(len(names) * float(value) / 100) if value > 0 else 0
            k = max(k, 1) if value > 0 else 0
        elif mode == 'threshold':
            k = int(np.sum(mean >= float(value)))
        elif mode == 'cumulative':
            if value <= 0:
                k = 0
            else:
                k = int(np.searchsorted(np.cumsum(mean), float(value) - 1e-9) + 1)
        else:
            raise ValueError(f"Unknown selection mode '{mode}'.")
        return names[:max(0, min(k, len(names)))]

    def features_of(self, names):
        """The feature columns of the given items, in ranking order of the items."""
        return [col for name in names for col in self.groups[name]]


def group_features(columns, level):
    """item name -> feature columns: one item per feature, or per channel (core.montage.pair_key)."""
    if level not in LEVELS:
        raise ValueError(f"Unknown level '{level}' (use {LEVELS}).")
    groups = {}
    for col in columns:
        groups.setdefault(pair_key(col) if level == 'channel' else col, []).append(col)
    return groups


def _macro_f1(y_true, y_pred):
    """
    Macro F1 of each row of y_pred (segments x samples, integer class codes)
    against y_true (samples), averaged over the classes present in y_true or
    that row's predictions - the same as sklearn's f1_score(average='macro'),
    vectorized over rows.
    """
    y_pred = np.atleast_2d(y_pred)
    classes = np.union1d(np.unique(y_true), np.unique(y_pred))
    scores = np.zeros((y_pred.shape[0], len(classes)))
    present = np.zeros_like(scores, dtype=bool)
    for j, c in enumerate(classes):
        true_c = (y_true == c)[None, :]
        pred_c = y_pred == c
        tp = np.sum(pred_c & true_c, axis=1)
        fp = np.sum(pred_c & ~true_c, axis=1)
        fn = np.sum(~pred_c & true_c, axis=1)
        denom = 2 * tp + fp + fn
        with np.errstate(invalid='ignore', divide='ignore'):
            scores[:, j] = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
        present[:, j] = true_c.any() | pred_c.any(axis=1)
    return (scores * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def _normalize(importance):
    """Clips negatives to 0 and rescales to sum to 100 % (all zeros stay zeros)."""
    imp = np.clip(np.asarray(importance, dtype=float), 0, None)
    total = imp.sum()
    return 100.0 * imp / total if total > 0 else imp


def _report(progress, done, total, message):
    """Calls the progress callback, raising RankingCancelled if it returns False."""
    if progress is not None and progress(done, total, message) is False:
        raise RankingCancelled()


def rank_features(X, y, groups=None, cv=None, method='tree', decoder_key='extratrees',
                  level='channel', n_repeats=5, progress=None):
    """
    Cross-validated feature or channel importance ranking.

    Args:
        X: DataFrame of features (signal columns only).
        y: labels (array or Series, same length as X).
        groups: CV groups (e.g. the 'run' column) for group-aware splitters.
        cv: an sklearn splitter (default: 10 seeded stratified shuffle splits, 30 % test).
        method: 'tree' (decoder_key must expose feature_importances_) or
            'permutation' (any registered decoder).
        decoder_key: core.decoders.DECODER_REGISTRY key of the ranking model.
        level: 'channel' or 'feature'.
        n_repeats: permutations per item and fold ('permutation' only).
        progress: optional callable(done, total, message) -> False to cancel.
    Returns:
        ImportanceResult.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}' (use {METHODS}).")
    if decoder_key not in DECODER_REGISTRY:
        raise ValueError(f"Unknown decoder '{decoder_key}'.")
    columns = list(X.columns)
    item_groups = group_features(columns, level)
    names = list(item_groups)
    col_pos = {c: i for i, c in enumerate(columns)}
    item_of_feature = np.empty(len(columns), dtype=int)
    for j, name in enumerate(names):
        for col in item_groups[name]:
            item_of_feature[col_pos[col]] = j

    values = X.to_numpy(dtype=float)
    classes, y_codes = np.unique(np.asarray(y), return_inverse=True)
    cv = cv if cv is not None else StratifiedShuffleSplit(n_splits=10, test_size=0.3, random_state=RANDOM_STATE)
    splits = list(cv.split(values, y_codes, groups=groups))
    if not splits:
        raise ValueError("The cross-validation produced no folds (check the number of runs / trials).")
    rng = np.random.default_rng(RANDOM_STATE)

    fold_importance, fold_scores = [], []
    for f, (train, test) in enumerate(splits):
        _report(progress, f, len(splits), f"Fold {f + 1}/{len(splits)}: fitting {decoder_key}...")
        if method == 'tree':
            model = DECODER_REGISTRY[decoder_key]()
            model.fit(values[train], y_codes[train])
            if not hasattr(model, 'feature_importances_'):
                raise ValueError(f"'{decoder_key}' has no feature_importances_; use permutation importance.")
            feature_imp = np.asarray(model.feature_importances_, dtype=float)
            item_imp = np.bincount(item_of_feature, weights=feature_imp, minlength=len(names))
            fold_scores.append(float(_macro_f1(y_codes[test], model.predict(values[test]))[0]))
        else:
            model = decoder_selection(preprocessing=True, selected_method=decoder_key)
            model.fit(values[train], y_codes[train])
            item_imp, baseline = _permutation_importance(
                model, values[test], y_codes[test], item_groups, names, col_pos, n_repeats, rng,
                lambda done, total: _report(progress, f + done / max(total, 1), len(splits),
                                            f"Fold {f + 1}/{len(splits)}: permuting {done}/{total} items..."))
            fold_scores.append(baseline)
        fold_importance.append(_normalize(item_imp))
    _report(progress, len(splits), len(splits), "Ranking done.")
    return ImportanceResult(names=names, groups=item_groups, fold_importance=np.array(fold_importance),
                            fold_scores=fold_scores, method=method, level=level, decoder_key=decoder_key,
                            n_repeats=n_repeats if method == 'permutation' else 0)


def _permutation_importance(model, X_test, y_test, item_groups, names, col_pos, n_repeats, rng, progress):
    """
    Mean drop in macro F1 on one test fold when each item's features are
    permuted together (the same row permutation for all of them).

    Permuted copies of the test fold are stacked and predicted in batches of
    _PERMUTATION_BATCH items per decoder call, and scored with the vectorized
    _macro_f1 - far fewer calls than one predict and one f1_score per copy.

    Returns:
        (mean score drop per item (input order), baseline macro F1).
    """
    n_test = len(X_test)
    baseline = float(_macro_f1(y_test, model.predict(X_test))[0])
    drops = np.zeros(len(names))
    if n_test < 2:
        return drops, baseline
    cols = [np.array([col_pos[c] for c in item_groups[name]]) for name in names]
    for start in range(0, len(names), _PERMUTATION_BATCH):
        batch = range(start, min(start + _PERMUTATION_BATCH, len(names)))
        scores = np.zeros(len(batch))
        for _ in range(n_repeats):
            stacked = np.tile(X_test, (len(batch), 1))
            for b, j in enumerate(batch):
                perm = rng.permutation(n_test)
                block = slice(b * n_test, (b + 1) * n_test)
                stacked[block, cols[j]] = X_test[perm][:, cols[j]]
            pred = model.predict(stacked).reshape(len(batch), n_test)
            scores += _macro_f1(y_test, pred)
        drops[list(batch)] = baseline - scores / n_repeats
        progress(batch.stop, len(names))
    return drops, baseline


def nested_selection_evaluation(X, y, groups, outer_cv, decoder_keys, method='tree', ranking_key='extratrees',
                                level='channel', mode='top_n', value=10, n_repeats=3, progress=None):
    """
    Honest estimate of a channel selection's effect on each decoder.

    For every outer fold, the ranking is computed on the outer training data
    only (inner 5-fold - 3 for permutation - stratified shuffle split), the
    selection rule is applied, and each decoder is fitted on the training data
    with all features and with the selected ones and scored on the outer test
    fold. The test trials never influence which channels are kept.

    Returns:
        (summary, selections): summary is a DataFrame per decoder with
        f1_all, f1_selected, auc_all, auc_selected (%, mean over outer folds)
        and n_selected (mean items kept); selections lists the items chosen
        in each outer fold (to judge how stable the selection is).
    """
    values = X
    y = np.asarray(y)
    splits = list(outer_cv.split(values, y, groups=groups))
    if not splits:
        raise ValueError("The cross-validation produced no folds.")
    inner_splits = 3 if method == 'permutation' else 5
    records = {key: {'f1_all': [], 'f1_selected': [], 'auc_all': [], 'auc_selected': []} for key in decoder_keys}
    selections = []
    for f, (train, test) in enumerate(splits):
        def inner_progress(done, total, message, f=f):
            """Maps the inner ranking's progress onto this outer fold's share of the total."""
            _report(progress, f + 0.8 * done / max(total, 1), len(splits),
                    f"Outer fold {f + 1}/{len(splits)}: {message}")
            return True
        inner_cv = StratifiedShuffleSplit(n_splits=inner_splits, test_size=0.3, random_state=RANDOM_STATE)
        result = rank_features(X.iloc[train], y[train], None, inner_cv, method, ranking_key, level,
                               n_repeats, inner_progress)
        chosen = result.select(mode, value)
        selections.append(chosen)
        features = result.features_of(chosen)
        for key in decoder_keys:
            _report(progress, f + 0.8, len(splits), f"Outer fold {f + 1}/{len(splits)}: scoring {key}...")
            full = decoder_selection(preprocessing=True, selected_method=key).fit(X.iloc[train], y[train])
            f1, auc = score_fold(full, X.iloc[test], y[test])
            records[key]['f1_all'].append(f1)
            records[key]['auc_all'].append(auc)
            if features:
                sel = decoder_selection(preprocessing=True, selected_method=key, feature_columns=features)
                sel.fit(X.iloc[train], y[train])
                f1, auc = score_fold(sel, X.iloc[test], y[test])
            else:
                f1, auc = np.nan, np.nan
            records[key]['f1_selected'].append(f1)
            records[key]['auc_selected'].append(auc)
    _report(progress, len(splits), len(splits), "Nested evaluation done.")
    summary = pd.DataFrame([
        {'decoder': key, **{m: 100 * np.nanmean(v) if np.isfinite(v).any() else np.nan for m, v in r.items()},
         'n_selected': float(np.mean([len(s) for s in selections]))}
        for key, r in records.items()
    ])
    return summary, selections
