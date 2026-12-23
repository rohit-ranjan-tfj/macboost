"""macboost — gradient boosted trees on Apple-silicon GPUs (Metal).

Scikit-learn-compatible estimators backed by the Swift/Metal core:

    from macboost import MacBoostRegressor
    model = MacBoostRegressor(n_estimators=200, max_depth=6)
    model.fit(X_train, y_train, eval_set=(X_valid, y_valid),
              early_stopping_rounds=50)
    preds = model.predict(X_test)

Parameter names follow the dialect LightGBM's and XGBoost's sklearn wrappers
share; the well-known native spellings (num_iterations, eta, gamma,
lambda_l2, ...) are accepted as aliases. get_params/set_params implement the
scikit-learn estimator protocol, so clone, Pipeline, GridSearchCV and
cross_val_score work.

Calibration folds into the trees: model.fold(A, B) applies margin' = A*margin
+ B in place (Platt, temperature, prior shift), and classifier.calibrate(X, y)
fits it on held-out rows. The result is an ordinary model file.

An affine input projection (PCA, scalers) can be stored in the model too:
MacBoostRegressor(projection=Projection.from_pca(...)) or
model.set_projection(...). Raw-width X goes in at fit and predict.
"""

import numpy as np

from . import _core, _interop
from ._core import MacBoostError

# scikit-learn is optional: when present, inheriting its base classes gives
# full estimator-protocol compliance (__sklearn_tags__, clone, CV tooling).
try:
    from sklearn.base import BaseEstimator as _SkBase
    from sklearn.base import ClassifierMixin as _SkClassifier
    from sklearn.base import RegressorMixin as _SkRegressor
except ImportError:
    class _SkBase: pass
    class _SkRegressor: pass
    class _SkClassifier: pass

from .projection import Projection


__all__ = ["MacBoostRegressor", "MacBoostClassifier", "MacBoostRanker", "MacBoostError", "Dataset",
           "fit_many", "segment_scores", "SegmentScores", "segment_quantile_codes",
           "Projection"]
__version__ = "1.6.3"

# Native LightGBM / XGBoost spellings -> canonical macboost names.
_ALIASES = {
    "num_trees": "n_estimators",
    "num_iterations": "n_estimators",
    "seed": "random_state",
    "lambda_l1": "reg_alpha",
    "reg_alpha_l1": "reg_alpha",
    "random_seed": "random_state",
    "num_boost_round": "n_estimators",
    "num_round": "n_estimators",
    "eta": "learning_rate",
    "shrinkage_rate": "learning_rate",
    "lambda_l2": "reg_lambda",
    "reg_lambda_l2": "reg_lambda",
    "gamma": "min_split_gain",
    "min_split_loss": "min_split_gain",
    "min_gain_to_split": "min_split_gain",
    "min_sum_hessian_in_leaf": "min_child_weight",
    "max_bins": "max_bin",
    "max_leaves": "num_leaves",
    "categorical_feature": "categorical_features",
    "top_rate": "goss_top_rate",
    "other_rate": "goss_other_rate",
    "bagging_fraction": "subsample",
    "feature_fraction": "colsample_bytree",
    "colsample": "colsample_bytree",
    "feature_fraction_bynode": "colsample_bynode",
    "eval_metric": "metric",
    "scale_pos_weight": "scale_pos_weight",
    "monotone_constraints": "monotone_constraints",
    "tweedie_variance_power": "tweedie_variance_power",
}

_PARAM_NAMES = (
    "n_estimators", "max_depth", "learning_rate", "num_leaves", "reg_lambda",
    "min_child_weight", "min_split_gain", "max_bin", "categorical_features", "projection",
    "cat_smooth", "cat_l2", "min_data_per_group", "max_cat_threshold",
    "early_stopping_rounds", "verbose",
    "goss", "goss_top_rate", "goss_other_rate",
    "objective", "alpha", "tweedie_variance_power", "scale_pos_weight",
    "subsample", "colsample_bytree", "monotone_constraints", "metric",
    "importance_type", "feature_selection", "selection_rounds",
    "selection_estimators", "selection_alpha", "allowed_features", "random_state",
    "reg_alpha", "max_delta_step", "colsample_bylevel", "colsample_bynode",
    "interaction_constraints", "booster", "rate_drop", "skip_drop", "one_drop",
    "sample_type", "normalize_type", "bin_mode",
)


def _canonical(name):
    return _ALIASES.get(name, name)


class Dataset:
    """Bin once, train many (fork). The features are binned on the GPU when the
    Dataset is built and stay there; every fit on it skips binning. So does
    every fit on a `subset` of its rows or columns (a fold, a feature set) and
    on Datasets put side by side with `hstack` or `add_columns`: those are
    built from the bins, fit exactly like a Dataset binned from the same
    values, and share memory with the Dataset they come from where they can.

    X: float array (NaN = missing), or uint8 / int8 integer codes, which are
    binned straight from the 8-bit values and never widened to float: a
    5M x 2000 int8 matrix needs 10 GB as codes, 40 GB as float32. Every row
    is counted, so features with at most max_bin - 1 distinct codes get one
    bin per code (thresholds in code units: predict on the same codes).
    `missing_code` marks a missing value in integer input.

    bin_mode: "quantile" (default: XGBoost-style quantile edges, one bin per
    value when a feature has few distinct values), "levels" (one bin per
    distinct value for every numeric feature; an error if one has more than
    max_bin - 1) or "segment_quantile" (each value becomes its quantile level
    within its own `segment`, max_bin - 1 levels: `segment_quantile_codes`.
    Thresholds are then in level units, so predict on
    `segment_quantile_codes(X_new, segment_new, levels=max_bin - 1)`).

    reference: another Dataset whose binning to reuse (validation / test sets:
    `Dataset(Xv, yv, reference=train)`). edges: the same from an array, another
    Dataset's `.edges` (pass categorical_features again). `ds.edges` can be
    saved and given back later, without the Dataset it came from.

    edge_rows: rows (indices or a boolean mask) the bin edges are computed
    from, e.g. the training period; every row is binned with those edges.
    Without it the edges come from all rows (floats: a strided sample of up
    to 200,000 of them).

    `ds.info` reports how the Dataset is binned and whether a fit reads it on
    the 4-bit histogram path.

    label / weight / group (query group sizes, ranking) / segment (one id per row;
    metric="corr" / "spearman" is then the mean over segments) travel with the rows.
    """

    def __init__(self, X, label=None, *, weight=None, group=None, segment=None,
                 reference=None, edges=None, edge_rows=None, max_bin=256, bin_mode="quantile",
                 categorical_features=None, missing_code=None, feature_names=None):
        if not _core.native_available():
            raise MacBoostError("Dataset requires the native Metal core")
        if sum(v is not None for v in (reference, edges, edge_rows)) > 1:
            raise ValueError("give at most one of reference, edges and edge_rows")
        names = feature_names
        if names is None and hasattr(X, "columns"):
            names = [str(c) for c in X.columns]
        X = _interop.to_numpy(X)
        if reference is not None:
            bin_mode, max_bin = reference._bin_mode, reference._handle.max_bin
            if missing_code is None:
                missing_code = reference._missing_code      # same codes, same meaning
        if str(bin_mode) == "segment_quantile":
            if segment is None:
                raise ValueError('bin_mode="segment_quantile" needs segment')
            X = segment_quantile_codes(X, segment, levels=min(int(max_bin) - 1, 255))
            missing_code = 255
        self._missing_code = missing_code
        self._bin_mode = str(bin_mode)
        cfg = {"num_bins": int(max_bin),
               "bin_mode": "quantile" if self._bin_mode == "segment_quantile" else self._bin_mode}
        if categorical_features:
            cfg["categorical_features"] = [int(f) for f in categorical_features]
        if missing_code is not None:
            cfg["missing_code"] = int(missing_code)
        if edge_rows is not None:
            edge_rows = np.asarray(_interop.to_numpy(edge_rows))
            if edge_rows.dtype == bool:
                if edge_rows.shape[0] != np.shape(X)[0]:
                    raise ValueError("boolean edge_rows mask length differs from X")
                edge_rows = np.flatnonzero(edge_rows)
        ref = None if reference is None else reference._handle
        if edges is not None:
            ref = _core.dataset_from_edges(cfg, edges)
        self._handle = _core.dataset_create(cfg, X, ref, edge_rows)
        self._set_meta(label, weight, group, segment, names)

    def _set_meta(self, label, weight, group, segment, names):
        n = self._handle.rows
        def arr(v, what, dtype=np.float32):
            if v is None:
                return None
            a = np.asarray(_interop.to_numpy(v), dtype=dtype)
            if a.shape[0] != n:
                raise ValueError(f"{what} has {a.shape[0]} rows, the Dataset has {n}")
            return a
        self.label = arr(label, "label")
        self.weight = arr(weight, "weight")
        self.segment = arr(segment, "segment", np.int64) if segment is not None else None
        self.group = None if group is None else np.asarray(group, dtype=np.int64)
        if self.group is not None and int(self.group.sum()) != n:
            raise ValueError(f"group sizes sum to {int(self.group.sum())}, the Dataset has {n} rows")
        self.feature_names = names

    @property
    def num_row(self):
        return self._handle.rows

    @property
    def num_col(self):
        return self._handle.cols

    @property
    def num_bins(self):
        """Bins in use (16 when every feature fits: the 4-bit histogram path)."""
        return self._handle.num_bins

    @property
    def shape(self):
        return (self._handle.rows, self._handle.cols)

    @property
    def nbytes(self):
        """Bytes of the binned matrix: per row, 8 for every 16 columns stored at 4 bits
        and 8 for every 8 stored at 8 bits (see `info`)."""
        return self._handle.nbytes

    @property
    def shared_nbytes(self):
        """How many of those bytes are the memory of the Dataset this one was built
        from (`hstack`, `add_columns`, a column `subset`), mapped again, not copied."""
        return self._handle.shared_nbytes

    @property
    def edges(self):
        """Upper bin edges, (n_features, num_bins - 2) float32, in the input's units:
        a value falls in the first bin whose edge is not below it, values above
        every edge in the top bin. `Dataset(X, edges=ds.edges)` bins X the same way."""
        return _core.dataset_edges(self._handle)

    @property
    def info(self):
        """How this Dataset is binned and stored, which is how a fit reads it (a new
        dict each time):

        rows, cols, max_bin (asked for), num_bins (in use);
        compacted: every column fitted in 16 bins, so num_bins is 16;
        bins_per_column: values each column can tell apart (the missing bin not counted);
        lanes: "4-bit" (16 columns per 8-byte word: half the memory and the fast path),
          "mixed" (num_bins > 16: the columns with at most 15 bins are stored at 4 bits,
          the others at 8) or "8-bit";
        columns_4bit, columns_8bit: how many columns are stored each way;
        nbytes, shared_nbytes: size of the binned matrix, and how much of it is the
          memory of the Dataset it was built from (not a copy)."""
        lanes, four = _core.dataset_lanes(self._handle)
        e = self.edges
        return {
            "rows": self.num_row, "cols": self.num_col,
            "max_bin": self._handle.max_bin, "num_bins": self.num_bins,
            "compacted": self.num_bins < self._handle.max_bin and self.num_bins == 16,
            "bins_per_column": (np.diff(e, axis=1) != 0).sum(axis=1) + 2,
            "lanes": ("8-bit", "4-bit", "mixed")[lanes],
            "columns_4bit": int(four.sum()), "columns_8bit": int((~four).sum()),
            "nbytes": self.nbytes, "shared_nbytes": self.shared_nbytes,
        }

    def subset(self, rows=None, cols=None):
        """These rows and columns (indices or boolean masks; None keeps all), binned
        already: no re-binning. Labels, weights and segments follow the rows; query
        groups follow when the rows keep whole groups contiguous.

        A fit on the result equals a fit on a Dataset binned from those columns alone.
        The result is a copy the size of what was selected, with one exception: when
        every row is kept, the leading columns that stay in place (cols = 0, 1, 2, ...)
        share this Dataset's memory."""
        def index(v, n, what):
            if v is None:
                return None
            idx = np.asarray(v)
            if idx.dtype == bool:
                if idx.shape[0] != n:
                    raise ValueError(f"boolean {what} mask length differs from the Dataset")
                idx = np.flatnonzero(idx)
            return idx.astype(np.int64).ravel()
        idx, cidx = index(rows, self.num_row, "row"), index(cols, self.num_col, "column")
        out = Dataset.__new__(Dataset)
        out._handle = (self._handle if idx is None and cidx is None
                       else _core.dataset_take(self._handle, idx, cidx))
        out._missing_code, out._bin_mode = self._missing_code, self._bin_mode
        group = self.group
        if idx is None:
            idx = slice(None)
        elif group is not None:
            gid = np.repeat(np.arange(len(self.group)), self.group)[idx]
            starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
            if len(np.unique(gid)) != len(starts):
                raise ValueError("subset splits or reorders query groups")
            group = np.diff(np.r_[starts, len(idx)])
        names = self.feature_names
        if names is not None and cidx is not None:
            names = [names[c] for c in cidx]
        out._set_meta(None if self.label is None else self.label[idx],
                      None if self.weight is None else self.weight[idx],
                      group, None if self.segment is None else self.segment[idx], names)
        return out

    @staticmethod
    def hstack(datasets):
        """The columns of several Datasets side by side (same rows, same max_bin),
        binned already: no re-binning. Label, weight, group and segment are the first
        Dataset's.

        A fit on the result equals a fit on a Dataset binned from the concatenated
        matrix. The first Dataset's memory is shared, not copied, where the result
        stores its columns as the first does: the same bin count (`num_bins`: 16 when
        every column has at most 15 distinct values, else max_bin) and lanes, and with
        mixed lanes its 4-bit columns. `shared_nbytes` says how much; the rest is
        copied in behind it."""
        datasets = list(datasets)
        if not datasets:
            raise ValueError("hstack needs at least one Dataset")
        first = datasets[0]
        handle = first._handle
        for d in datasets[1:]:
            handle = _core.dataset_hstack(handle, d._handle)
        out = Dataset.__new__(Dataset)
        out._handle = handle
        out._missing_code, out._bin_mode = first._missing_code, first._bin_mode
        names = None
        if all(d.feature_names is not None for d in datasets):
            names = [n for d in datasets for n in d.feature_names]
        out._set_meta(first.label, first.weight, first.group, first.segment, names)
        return out

    def add_columns(self, X, *, categorical_features=None, feature_names=None):
        """A new Dataset: this one with the columns of X behind it. X is binned the way
        this Dataset was (max_bin, bin_mode, missing_code) and joined with `hstack`, so
        this Dataset's memory is shared where `hstack` shares it, and it stays usable
        on its own.
        categorical_features indexes the columns of X."""
        extra = Dataset(X, max_bin=self._handle.max_bin, bin_mode=self._bin_mode,
                        segment=self.segment if self._bin_mode == "segment_quantile" else None,
                        categorical_features=categorical_features,
                        missing_code=self._missing_code, feature_names=feature_names)
        return Dataset.hstack([self, extra])

    def __repr__(self):
        return f"Dataset({self.num_row} x {self.num_col}, {self.num_bins} bins)"


def segment_quantile_codes(X, segment, levels=5):
    """Each value's quantile level within its own segment: uint8 codes 0 .. levels - 1
    per column, 255 for NaN (pass `missing_code=255` with them).

    Within a segment, a column's values are cut at the mass points 1/levels,
    2/levels, ... of that segment alone (the rule the "quantile" bin mode uses, so
    ties share a level), which puts every segment on the same scale whatever its
    own level or spread: levels=5 gives per-segment quintiles. A model trained on the
    codes predicts on codes made the same way from the new rows and their segments."""
    X = np.asarray(_interop.to_numpy(X), dtype=np.float32)
    segment = np.asarray(_interop.to_numpy(segment)).ravel()
    if X.ndim != 2 or len(segment) != X.shape[0]:
        raise ValueError("X must be 2-dimensional with one segment id per row")
    levels = int(levels)
    if not 2 <= levels <= 255:
        raise ValueError("levels must be in 2...255")
    out = np.empty(X.shape, dtype=np.uint8)
    order = np.argsort(segment, kind="stable")
    starts = np.flatnonzero(np.r_[True, segment[order][1:] != segment[order][:-1]])
    steps = np.arange(1, levels)
    for a, b in zip(starts, np.r_[starts[1:], len(order)]):
        rows = order[a:b]
        block = X[rows]
        ranked = np.sort(block, axis=0)                               # NaN sorts last
        count = (~np.isnan(block)).sum(axis=0)
        codes = np.empty(block.shape, dtype=np.uint8)
        for j in range(X.shape[1]):
            m = int(count[j])
            if m:
                cuts = ranked[np.minimum(m - 1, steps * m // levels), j]
                codes[:, j] = np.searchsorted(cuts, block[:, j], side="left")
        codes[np.isnan(block)] = 255
        out[rows] = codes
    return out


class SegmentScores:
    """Per-segment correlation summary: segments, per_segment, mean, std, sharpe
    (mean / std), and max_drawdown of the cumulative per-segment score."""

    def __init__(self, segments, per_segment):
        self.segments = segments
        self.per_segment = per_segment
        self.mean = float(np.mean(per_segment)) if len(per_segment) else float("nan")
        self.std = float(np.std(per_segment, ddof=1)) if len(per_segment) > 1 else float("nan")
        self.sharpe = self.mean / self.std if self.std and self.std > 0 else float("nan")
        cum = np.cumsum(per_segment)
        self.max_drawdown = float(np.max(np.maximum.accumulate(np.r_[0.0, cum])[1:] - cum)) \
            if len(per_segment) else float("nan")

    def __repr__(self):
        return (f"SegmentScores({len(self.segments)} segments: mean {self.mean:.5f}, std {self.std:.5f}, "
                f"sharpe {self.sharpe:.3f}, max_drawdown {self.max_drawdown:.5f})")


def segment_scores(y_true, y_pred, segment, method="spearman"):
    """Correlation of predictions and targets within each segment:
    method "spearman" (rank, ties averaged) or "pearson".
    Segments where either side is constant are skipped. Matches the per-segment
    metric="corr" / "spearman" used for early stopping."""
    from scipy.stats import rankdata
    y_true = np.asarray(_interop.to_numpy(y_true), dtype=np.float64).ravel()
    y_pred = np.asarray(_interop.to_numpy(y_pred), dtype=np.float64).ravel()
    segment = np.asarray(_interop.to_numpy(segment)).ravel()
    if not (len(y_true) == len(y_pred) == len(segment)):
        raise ValueError("y_true, y_pred and segment must have the same length")
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    order = np.argsort(segment, kind="stable")
    uniq, starts = np.unique(segment[order], return_index=True)
    bounds = np.r_[starts, len(segment)]
    keep, vals = [], []
    for k, e in enumerate(uniq):
        idx = order[bounds[k]:bounds[k + 1]]
        a, b = y_pred[idx], y_true[idx]
        if method == "spearman":
            a, b = rankdata(a), rankdata(b)
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        if den > 0:
            keep.append(e)
            vals.append(float((a * b).sum() / den))
    return SegmentScores(np.asarray(keep), np.asarray(vals))


def fit_many(estimators, X, y=None, *, n_jobs=None, **fit_kwargs):
    """Fit several estimators on the same data at once (fork) and return them.

    The data is binned once into a shared Dataset when the estimators agree on
    binning (max_bin, bin_mode, categorical_features; no projection, feature
    selection or warm start), then the fits run on n_jobs threads (default:
    up to 4). Each fit has its own Metal queue, so one fit's CPU work and GPU
    waits overlap the others' GPU work: small and medium datasets, which
    leave the GPU idle between dependent kernels, gain the most. Every model
    equals its own sequential fit exactly. fit_kwargs go to every fit
    (eval_set, sample_weight, ...).

    y may be a list with one target per estimator (a regressor and a classifier
    on the same rows), and X a list with one Dataset per estimator."""
    import concurrent.futures as _cf
    estimators = list(estimators)
    if not estimators:
        return []
    n = len(estimators)
    each_X = (isinstance(X, (list, tuple)) and len(X) == n
              and all(isinstance(d, Dataset) for d in X))
    each_y = (isinstance(y, (list, tuple)) and len(y) == n
              and all(v is None or np.ndim(v) >= 1 for v in y))
    data, target = X, y
    key = lambda e: (e.max_bin, getattr(e, "bin_mode", "quantile"),
                     tuple(e.categorical_features or ()))
    if (not each_X and not isinstance(X, Dataset) and len(estimators) > 1
            and len({key(e) for e in estimators}) == 1
            and not any(e.projection is not None or e.feature_selection for e in estimators)
            and fit_kwargs.get("init_model") is None):
        e0 = estimators[0]
        ev = fit_kwargs.get("eval_set")
        data = Dataset(X, max_bin=e0.max_bin, bin_mode=getattr(e0, "bin_mode", "quantile"),
                       categorical_features=e0.categorical_features)
        if ev is not None:
            ev = ev[0] if isinstance(ev, list) else ev
            if not isinstance(ev, Dataset) and not isinstance(ev[0], Dataset):
                fit_kwargs = dict(fit_kwargs, eval_set=(Dataset(ev[0], reference=data),
                                                        _interop.to_numpy(ev[1])))
    jobs = n_jobs or min(4, len(estimators))
    with _cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(e.fit, data[i] if each_X else data, target[i] if each_y else target,
                            **fit_kwargs) for i, e in enumerate(estimators)]
        return [f.result() for f in futs]


def _dataset_eval(ev):
    """eval_set entry -> (X, y, segments) with a Dataset's handle and metadata."""
    if isinstance(ev, Dataset):
        return ev._handle, ev.label, ev.segment
    Xv, yv = ev
    if isinstance(Xv, Dataset):
        return Xv._handle, (Xv.label if yv is None else _interop.to_numpy(yv)), Xv.segment
    return _interop.to_numpy(Xv), _interop.to_numpy(yv), None


class FeatureSelection:
    """Result of Boruta shadow selection. decision: 2=confirmed,
    1=tentative, 0=rejected per feature."""

    def __init__(self, hits, decision, gain_ratio, rounds):
        self.hits = hits
        self.decision = decision
        self.gain_ratio = gain_ratio
        self.rounds = rounds

    @property
    def confirmed_(self):
        return np.nonzero(self.decision == 2)[0]

    @property
    def tentative_(self):
        return np.nonzero(self.decision == 1)[0]

    @property
    def rejected_(self):
        return np.nonzero(self.decision == 0)[0]

    def __repr__(self):
        return (f"FeatureSelection(confirmed={[int(f) for f in self.confirmed_]}, "
                f"tentative={[int(f) for f in self.tentative_]}, "
                f"rejected={[int(f) for f in self.rejected_]}, rounds={self.rounds})")


class _BaseBooster:
    _objective = "regression"

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1,
                 num_leaves=None,
                 reg_lambda=1.0, min_child_weight=1.0, min_split_gain=0.0,
                 max_bin=256, categorical_features=None, cat_smooth=10.0,
                 cat_l2=10.0, min_data_per_group=100, max_cat_threshold=32,
                 early_stopping_rounds=0, verbose=False,
                 goss=False, goss_top_rate=0.2, goss_other_rate=0.1,
                 objective=None, alpha=0.9, tweedie_variance_power=1.5,
                 scale_pos_weight=1.0, subsample=1.0, colsample_bytree=1.0,
                 monotone_constraints=None, metric="auto",
                 importance_type="gain", projection=None, feature_selection=False,
                 selection_rounds=20, selection_estimators=None,
                 selection_alpha=0.05,
                 allowed_features=None, random_state=None, reg_alpha=0.0,
                 max_delta_step=0.0, colsample_bylevel=1.0, colsample_bynode=1.0,
                 interaction_constraints=None, booster="gbtree", rate_drop=0.0,
                 skip_drop=0.0, one_drop=False, sample_type="uniform",
                 normalize_type="tree", bin_mode="quantile", **aliases):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.min_split_gain = min_split_gain
        self.max_bin = max_bin
        self.categorical_features = categorical_features
        self.cat_smooth = cat_smooth
        self.cat_l2 = cat_l2
        self.min_data_per_group = min_data_per_group
        self.max_cat_threshold = max_cat_threshold
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose
        self.goss = goss
        self.booster = booster
        self.rate_drop = rate_drop
        self.skip_drop = skip_drop
        self.one_drop = one_drop
        self.sample_type = sample_type
        self.normalize_type = normalize_type
        self.bin_mode = bin_mode
        self.goss_top_rate = goss_top_rate
        self.goss_other_rate = goss_other_rate
        self.objective = objective
        self.alpha = alpha
        self.tweedie_variance_power = tweedie_variance_power
        self.scale_pos_weight = scale_pos_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.monotone_constraints = monotone_constraints
        self.metric = metric
        self.importance_type = importance_type
        self.projection = projection
        self.feature_selection = feature_selection
        self.selection_rounds = selection_rounds
        self.selection_estimators = selection_estimators
        self.selection_alpha = selection_alpha
        self.allowed_features = allowed_features
        self.random_state = random_state
        self.reg_alpha = reg_alpha
        self.max_delta_step = max_delta_step
        self.colsample_bylevel = colsample_bylevel
        self.colsample_bynode = colsample_bynode
        self.interaction_constraints = interaction_constraints
        self._handle = None
        self.classes_ = None
        for key, value in aliases.items():
            canon = _canonical(key)
            if canon not in _PARAM_NAMES:
                raise TypeError(f"unknown parameter '{key}'")
            setattr(self, canon, value)

    # -- scikit-learn estimator protocol ---------------------------------
    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in _PARAM_NAMES}

    def set_params(self, **params):
        for key, value in params.items():
            canon = _canonical(key)
            if canon not in _PARAM_NAMES:
                raise ValueError(f"unknown parameter '{key}' for {type(self).__name__}")
            setattr(self, canon, value)
        return self

    # ---------------------------------------------------------------------
    def _seed(self):
        """random_state as a non-negative int; None means 0 (the default
        sampling stream, identical to fits made before this parameter)."""
        rs = self.random_state
        if rs is None:
            return 0
        if isinstance(rs, (bool, np.bool_)) or not isinstance(rs, (int, np.integer)):
            raise TypeError("random_state must be an int or None")
        if rs < 0:
            raise ValueError("random_state must be >= 0")
        return int(rs) & 0xFFFFFFFFFFFFFFFF

    def _config(self, early_stopping_rounds, eval_every):
        objective = self._objective if callable(self.objective) else (
            self.objective or self._objective)
        cfg = {
            "num_trees": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "min_split_gain": self.min_split_gain,
            "num_bins": self.max_bin,
            "objective": objective,
            "cat_smooth": self.cat_smooth,
            "cat_l2": self.cat_l2,
            "min_data_per_group": self.min_data_per_group,
            "max_cat_threshold": self.max_cat_threshold,
            "early_stopping_rounds": early_stopping_rounds,
            "eval_every": eval_every,
            "verbose": self.verbose,
            "goss": self.goss,
            "goss_top_rate": self.goss_top_rate,
            "goss_other_rate": self.goss_other_rate,
            "alpha": self.alpha,
            "tweedie_variance_power": self.tweedie_variance_power,
            "scale_pos_weight": self.scale_pos_weight,
            "subsample": self.subsample,
            "feature_fraction": self.colsample_bytree,
            "seed": self._seed(),
            "reg_alpha": self.reg_alpha,
            "max_delta_step": self.max_delta_step,
            "colsample_bylevel": self.colsample_bylevel,
            "colsample_bynode": self.colsample_bynode,
        }
        if self.booster != "gbtree" or self.rate_drop or self.one_drop or self.skip_drop:
            # DART: booster="dart", or (XGBoost 3.4 style) dropout parameters on
            # the tree booster; XGBoost's parameter names.
            cfg.update(booster=str(self.booster), rate_drop=float(self.rate_drop),
                       skip_drop=float(self.skip_drop), one_drop=bool(self.one_drop),
                       sample_type=str(self.sample_type),
                       normalize_type=str(self.normalize_type))
        if self.bin_mode != "quantile":
            cfg["bin_mode"] = str(self.bin_mode)
        if self.metric and self.metric != "auto" and not callable(self.metric):
            cfg["metric"] = self.metric
        if self.monotone_constraints:
            cfg["monotone_constraints"] = list(self.monotone_constraints)
        ic = self.interaction_constraints
        if ic is not None:
            if isinstance(ic, str):                 # XGBoost string form "[[0, 1], [2]]"
                import json
                ic = json.loads(ic)
            cfg["interaction_constraints"] = [[int(f) for f in g] for g in ic]
        if self.categorical_features:
            cfg["categorical_features"] = list(self.categorical_features)
        if self.allowed_features is not None:
            cfg["allowed_features"] = [int(f) for f in self.allowed_features]
        if self.num_leaves:
            cfg["num_leaves"] = int(self.num_leaves)
        proj = Projection.coerce(self.projection)
        if proj is not None:
            cfg["projection"] = proj.to_dict()
        cfg.update(getattr(self, "_fit_extra", None) or {})
        return cfg

    def select_features(self, X, y, sample_weight=None, rounds=None,
                        estimators=None, alpha=None, seed=0):
        """Boruta shadow-feature selection, GPU-resident: each round
        trains on [X | permuted copies of X] (shadows exist only as GPU
        bin bytes) and a feature is confirmed / rejected by a binomial
        test on how often its gain beats the best shadow. Returns a
        FeatureSelection; use fit(feature_selection=True) to select and
        train in one call.

        The probe models default to min(n_estimators, 100) rounds —
        Boruta needs gain-vs-shadow votes, not converged ensembles.
        Override with `estimators` (or `selection_estimators` in the
        constructor) to trade selection cost against vote stability."""
        if not _core.native_available():
            raise MacBoostError(
                "feature selection requires the native Metal core "
                "(Apple silicon, macOS 15+)")
        cfg = self._config(0, 0)
        cfg.pop("allowed_features", None)
        X, y = _interop.to_numpy(X), _interop.to_numpy(y)
        proj = Projection.coerce(cfg.pop("projection", None))
        if proj is not None:                 # select in projected space
            X = proj.apply(X)
        sample_weight = _interop.to_numpy(sample_weight)
        y = self._encode_labels(y)
        if self.classes_ is not None and len(self.classes_) > 2:
            cfg["objective"] = "multiclass"
            cfg["num_class"] = len(self.classes_)
        if estimators is None:
            estimators = self.selection_estimators
        hits, decision, ratio = _core.select_features(
            cfg, X, y, sample_weight,
            rounds=rounds if rounds is not None else self.selection_rounds,
            trees=int(estimators) if estimators else 0,
            alpha=alpha if alpha is not None else self.selection_alpha,
            seed=seed)
        return FeatureSelection(hits=hits, decision=decision, gain_ratio=ratio,
                                rounds=rounds if rounds is not None
                                else self.selection_rounds)

    def fit(self, X, y=None, eval_set=None, early_stopping_rounds=None, eval_every=0,
            sample_weight=None, init_model=None, eval_segment=None):
        if not _core.native_available():
            raise MacBoostError(
                "training requires the native Metal core (Apple silicon, "
                "macOS 15+). This install supports inference only — use "
                "load_model() to score models trained on a Mac.")
        """Train. X: (n, f) array; NaN marks missing values. Columns listed
        in categorical_features must hold integer category ids.

        eval_set: (X_valid, y_valid) tuple, or [(X_valid, y_valid)] in the
        LightGBM/XGBoost list style. early_stopping_rounds here overrides
        the constructor value (both places accepted, like XGBoost).

        X may be a Dataset (bin once, train many): y and sample_weight then
        default to its label and weight. eval_set may hold a Dataset built
        with reference=X. init_model: a fitted model (or a saved one's path) to
        continue from; on a Dataset its split thresholds must be the Dataset's
        bin edges, as they are when it was fitted on the same binning.
        eval_segment: per-row segment ids of the eval set, for
        the per-segment metrics (metric="corr" / "spearman": mean over segments);
        defaults to the eval Dataset's segment."""
        ds = X if isinstance(X, Dataset) else None
        if ds is not None:
            if self.feature_selection:
                raise ValueError("feature_selection needs raw X, not a Dataset")
            y = ds.label if y is None else y
            sample_weight = ds.weight if sample_weight is None else sample_weight
            if self.projection is not None:
                raise ValueError("projection needs raw X, not a Dataset")
            X = ds._handle
        else:
            X = _interop.to_numpy(X)
        if y is None:
            raise ValueError("y is required (or a Dataset with a label)")
        y = _interop.to_numpy(y)
        sample_weight = _interop.to_numpy(sample_weight)
        if isinstance(eval_set, list):
            if len(eval_set) != 1:
                raise ValueError("only a single eval_set is supported")
            eval_set = eval_set[0]
        if eval_set is not None:
            Xv, yv, ev_segment = _dataset_eval(eval_set)
            if yv is None:
                raise ValueError("the eval Dataset has no label")
            eval_set = (Xv, yv)
            eval_segment = ev_segment if eval_segment is None else eval_segment
        rounds = (self.early_stopping_rounds if early_stopping_rounds is None
                  else early_stopping_rounds)
        if rounds and eval_set is None:
            raise ValueError("early stopping requires an eval_set")
        selection = None
        if self.feature_selection:
            selection = self.select_features(X, y, sample_weight=sample_weight)
            keep = selection.confirmed_
            if len(keep) == 0:
                keep = np.concatenate([selection.confirmed_, selection.tentative_])
            if len(keep) == 0:
                raise MacBoostError(
                    "feature selection rejected every feature; the data "
                    "may carry no signal (inspect select_features() output)")
        cfg = self._config(rounds, eval_every)
        if self.feature_selection:
            cfg["allowed_features"] = [int(f) for f in keep]
        if eval_segment is not None and eval_set is not None:
            segment = np.asarray(_interop.to_numpy(eval_segment)).ravel()
            if len(segment) != len(np.asarray(eval_set[1])):
                raise ValueError("eval_segment must have one id per eval_set row")
            cfg["valid_segments"] = np.unique(segment, return_inverse=True)[1].astype(int).tolist()
        if ds is not None and ds.feature_names and getattr(self, "feature_names_in_", None) is None:
            self.feature_names_in_ = np.asarray(ds.feature_names, dtype=object)
        y = self._encode_labels(y)
        if eval_set is not None and self.classes_ is not None and len(self.classes_) > 0:
            ev = eval_set if not isinstance(eval_set, list) else eval_set[0]
            eval_set = (ev[0], self._transform_labels(ev[1]))
        if self.classes_ is not None and len(self.classes_) > 2:
            cfg["objective"] = "multiclass"
            cfg["num_class"] = len(self.classes_)
        import tempfile as _tmp
        init_path = None
        if init_model is not None:
            if isinstance(init_model, (str, bytes)) or hasattr(init_model, "__fspath__"):
                cfg["init_model"] = str(init_model)
            else:
                fd = _tmp.NamedTemporaryFile(suffix=".json", delete=False)
                init_path = fd.name
                fd.close()
                init_model.save_model(init_path)
                cfg["init_model"] = init_path
        try:
            self._handle = _core.train(
                cfg, X, y, eval_set, sample_weight,
                objective=self.objective if callable(self.objective) else None,
                metric=self.metric if callable(self.metric) else None)
        finally:
            if init_path:
                import os as _os
                _os.unlink(init_path)
        import warnings as _warnings
        for w in _core.warnings_of(self._handle):
            _warnings.warn(w, UserWarning, stacklevel=2)
        self.selection_result_ = selection
        self.selected_features_ = (None if selection is None
                                   else np.asarray(sorted(int(f) for f in keep)))
        return self

    def _num_trees_for(self, iteration_range):
        """XGBoost-style iteration_range=(0, n) -> number of trees to use."""
        if iteration_range is None:
            return None
        begin, end = (int(v) for v in iteration_range)
        if begin != 0:
            raise ValueError("iteration_range must start at 0")
        if end < 0:
            raise ValueError("iteration_range end must be >= 0")
        # Trees per round: classes (multiclass) or targets (multi-target).
        k = int(_core._lib.macboost_num_classes(self._handle.ptr)) if self._handle else 1
        return end * k if end > 0 else None    # (0, 0) means all, as in XGBoost

    def _raw_predict(self, X, iteration_range=None):
        X = _interop.to_numpy(X)
        if getattr(self, "_pymodel", None) is not None:
            if iteration_range is not None:
                raise NotImplementedError("iteration_range needs the native core")
            return self._pymodel.predict_raw(np.asarray(X, dtype=np.float32))
        if self._handle is None:
            raise MacBoostError("model is not fitted; call fit() or load_model()")
        return _core.predict(self._handle, X, self._num_trees_for(iteration_range))

    def apply(self, X, iteration_range=None):
        """Leaf reached in each tree: (n_samples, n_trees) int32, like
        XGBoost's apply()/pred_leaf. Values are the leaf's position in its
        tree's node heap (children of node i at 2i+1, 2i+2), unique per leaf
        within a tree; multiclass trees run round by round, class within
        round. iteration_range=(0, n) uses the first n rounds."""
        X = _interop.to_numpy(X)
        if getattr(self, "_pymodel", None) is not None:
            if iteration_range is not None:
                raise NotImplementedError("iteration_range needs the native core")
            return self._pymodel.apply(np.asarray(X, dtype=np.float32))
        if self._handle is None:
            raise MacBoostError("model is not fitted; call fit() or load_model()")
        return _core.predict_leaf(self._handle, X, self._num_trees_for(iteration_range))

    @property
    def evals_result_(self):
        """Validation metric after every boosting round, XGBoost-style:
        {"validation_0": {metric: [...]}}. Empty when fit had no eval_set.
        Covers all rounds run, including those after the best iteration
        that early stopping then removed."""
        if self._handle is None:
            return {}
        name, hist = _core.eval_history(self._handle)
        if len(hist) == 0:
            return {}
        return {"validation_0": {name: [float(v) for v in hist]}}

    def _encode_labels(self, y):
        y = np.asarray(y, dtype=np.float32)
        # (n, K) with K > 1: multi-target, one tree per target per round.
        return y if y.ndim == 2 and y.shape[1] > 1 else y.ravel()

    def _transform_labels(self, y):
        return y

    def feature_importance(self, importance_type=None):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.feature_importance(
                importance_type or self.importance_type)
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        return _core.feature_importance(
            self._handle, importance_type or self.importance_type)

    @property
    def feature_importances_(self):
        return self.feature_importance()

    def predict_contrib(self, X):
        """SHAP contributions, rows x (n_features + 1); the last column is
        the expected value. Rows sum to the raw prediction."""
        if getattr(self, "_pymodel", None) is not None:
            raise MacBoostError(
                "predict_contrib requires the native core; export the model "
                "or score contributions on a Mac")
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        return _interop.wrapper_for(X)(
            _core.predict_contrib(self._handle, _interop.to_numpy(X)))

    def fold(self, A, B=0.0):
        """Fold margin' = A*margin + B into the trees in place. B is a scalar
        or one value per class. Exact for Platt (A, B), temperature (1/T, 0)
        and prior shift (1, logit(target_rate) - logit(train_rate))."""
        A = float(A)
        if not (np.isfinite(A) and A > 0):
            raise ValueError("A must be finite and > 0")
        B = np.asarray(B, dtype=np.float64).ravel()
        if B.size == 0 or not np.all(np.isfinite(B)):
            raise ValueError("B must be finite")
        if getattr(self, "_pymodel", None) is not None:
            self._pymodel.fold(A, B)
        elif self._handle is None:
            raise MacBoostError("model is not fitted")
        else:
            _core.fold(self._handle, A, B)
        return self

    @property
    def calibration_(self):
        """Composed fold applied so far ({scale, offset, folds}) or None."""
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.calibration
        if self._handle is None:
            return None
        return _core.calibration(self._handle)

    def save_xgboost(self, path):
        """Export as an XGBoost JSON model (xgboost >= 1.6) for deployment
        anywhere xgboost runs: identical predictions, native categorical
        splits, real covers and gains so TreeSHAP works on the export."""
        from . import export
        export.save_xgboost(self, path)

    def save_onnx(self, path):
        """Export as an ONNX model (ai.onnx.ml TreeEnsemble) scoreable by
        onnxruntime on any platform. Requires the `onnx` package."""
        from . import export
        export.save_onnx(self, path)

    def save_model(self, path):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.save(path)
        if self._handle is None:
            raise MacBoostError("model is not fitted")
        _core.save(self._handle, path)

    @classmethod
    def load_model(cls, path):
        model = cls()
        if _core.native_available():
            model._handle = _core.load(path)
        else:
            # Pure-Python inference backend: works on any platform.
            from ._pyinfer import PyModel
            model._pymodel = PyModel(path)
        return model

    # pickle / deepcopy: the native handle travels as model bytes and is
    # rebuilt on the other side, falling back to the pure-Python scorer.
    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get("_handle") is not None:
            state["_model_bytes"] = _core.to_bytes(state.pop("_handle"))
        return state

    def __setstate__(self, state):
        blob = state.pop("_model_bytes", None)
        self.__dict__.update(state)
        self._handle = None
        if blob is not None:
            if _core.native_available():
                self._handle = _core.from_bytes(blob)
            else:
                from ._pyinfer import PyModel
                self._pymodel = PyModel(blob)

    @property
    def n_trees_(self):
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.num_trees
        return _core.num_trees(self._handle) if self._handle else 0

    @property
    def n_features_in_(self):
        """Raw input width (the projection's input width when one is set)."""
        if getattr(self, "_pymodel", None) is not None:
            pm = self._pymodel
            return pm.projection.input_width if pm.projection is not None else pm.num_features
        return _core.input_width(self._handle) if self._handle else 0

    def set_projection(self, projection):
        """Attach an affine input map (macboost.Projection or its dict form,
        None to clear) to a trained model whose trees were built on the
        projected columns. Raw-width X goes in from then on."""
        proj = Projection.coerce(projection)
        d = None if proj is None else proj.to_dict()
        if getattr(self, "_pymodel", None) is not None:
            pm = self._pymodel
            if proj is not None and proj.output_width != pm.num_features:
                raise ValueError(f"projection produces {proj.output_width} columns, "
                                 f"model has {pm.num_features} features")
            pm.projection = proj
            if d is None:
                pm._raw.pop("projection", None)
            else:
                pm._raw["projection"] = d
        elif self._handle is None:
            raise MacBoostError("model is not fitted")
        else:
            _core.set_projection(self._handle, d)
        return self

    @property
    def projection_(self):
        """The stored input projection (macboost.Projection) or None."""
        if getattr(self, "_pymodel", None) is not None:
            return self._pymodel.projection
        if self._handle is None:
            return None
        return Projection.from_dict(_core.projection(self._handle))

    # Back-compat spelling.
    n_features_ = n_features_in_

    @property
    def best_iteration_(self):
        best = _core.best_iteration(self._handle) if self._handle else 0
        return best or None


class MacBoostRegressor(_SkRegressor, _BaseBooster, _SkBase):
    _objective = "regression"
    _estimator_type = "regressor"

    def predict(self, X, iteration_range=None):
        """iteration_range=(0, n): use only the first n boosting rounds."""
        wrap = _interop.wrapper_for(X)
        if getattr(self, "_pymodel", None) is not None and iteration_range is None:
            return wrap(self._pymodel.predict(
                np.asarray(_interop.to_numpy(X), dtype=np.float32)))
        return wrap(self._raw_predict(X, iteration_range))

    def score(self, X, y):
        """R^2, per the scikit-learn regressor contract."""
        y = np.asarray(_interop.to_numpy(y), dtype=np.float64)
        pred = np.asarray(_interop.to_numpy(self.predict(X)), dtype=np.float64)
        if y.ndim == 2 and y.shape[1] > 1:         # multi-target: mean R^2 over targets
            ss_res = ((y - pred) ** 2).sum(axis=0)
            ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
            return float(np.mean(np.where(ss_tot > 0, 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1), 0.0)))
        y = y.ravel()
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class MacBoostClassifier(_SkClassifier, _BaseBooster, _SkBase):
    _objective = "binary"
    _estimator_type = "classifier"

    def _encode_labels(self, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("classifier needs at least 2 classes")
        if len(self.classes_) > 128:
            raise ValueError(
                f"y has {len(self.classes_)} distinct values — is it continuous? "
                "Use MacBoostRegressor for regression targets")
        return self._transform_labels(y)

    def _transform_labels(self, y):
        y = np.asarray(y).ravel()
        lookup = {c: i for i, c in enumerate(self.classes_)}
        return np.asarray([lookup[v] for v in y], dtype=np.float32)

    def _proba_np(self, X, iteration_range=None):
        raw = self._raw_predict(X, iteration_range).astype(np.float64)
        if raw.ndim == 2:                       # multiclass softmax
            e = np.exp(raw - raw.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        p = 1.0 / (1.0 + np.exp(-raw))
        return np.column_stack([1 - p, p])

    def predict_proba(self, X, iteration_range=None):
        """iteration_range=(0, n): use only the first n boosting rounds."""
        return _interop.wrapper_for(X)(self._proba_np(X, iteration_range))

    def predict(self, X, iteration_range=None):
        idx = np.argmax(self._proba_np(X, iteration_range), axis=1)
        classes = self.classes_ if self.classes_ is not None else np.array([0, 1])
        out = classes[idx]
        return _interop.wrapper_for(X)(out) if out.dtype.kind in "biuf" else out

    def fold_temperature(self, T):
        """Fold temperature scaling (margin / T) into the trees."""
        T = float(T)
        if not (np.isfinite(T) and T > 0):
            raise ValueError("T must be finite and > 0")
        return self.fold(1.0 / T, 0.0)

    def calibrate(self, X, y):
        """Fit a calibration on held-out rows (not the training rows) and
        fold it in. Binary: Platt scaling, returns {"method": "platt", "A",
        "B"}. Multiclass: temperature scaling, returns {"method":
        "temperature", "T"}. Use fold() directly to apply coefficients
        fitted elsewhere, e.g. on pooled out-of-fold margins."""
        from . import calibration as _cal
        raw = np.asarray(self._raw_predict(X), dtype=np.float64)
        y = self._transform_labels(_interop.to_numpy(y))
        if raw.ndim == 1:
            A, B = _cal.fit_platt(raw, y)
            self.fold(A, B)
            return {"method": "platt", "A": A, "B": B}
        T = _cal.fit_temperature(raw, y)
        self.fold_temperature(T)
        return {"method": "temperature", "T": T}

    def score(self, X, y):
        """Accuracy, per the scikit-learn classifier contract."""
        pred = _interop.to_numpy(self.predict(X))
        return float(np.mean(pred == np.asarray(_interop.to_numpy(y)).ravel()))


def _group_sizes(group, qid, n, what):
    """XGBRanker-style query groups -> sizes. qid must be sorted (rows of a
    query contiguous), as XGBoost requires."""
    if group is not None and qid is not None:
        raise ValueError(f"{what}: pass group or qid, not both")
    if group is not None:
        sizes = np.asarray(group, dtype=np.int64).ravel()
    elif qid is not None:
        q = np.asarray(_interop.to_numpy(qid)).ravel()
        if len(q) != n:
            raise ValueError(f"{what}: qid has {len(q)} entries, X has {n} rows")
        if len(q) > 1 and np.any(q[1:] < q[:-1]):
            raise ValueError(f"{what}: qid must be sorted (rows of a query contiguous)")
        _, sizes = np.unique(q, return_counts=True)
    else:
        return None
    if np.any(sizes <= 0) or sizes.sum() != n:
        raise ValueError(f"{what}: group sizes must be positive and sum to {n}")
    return [int(v) for v in sizes]


class MacBoostRanker(_BaseBooster, _SkBase):
    """Learning to rank, XGBoost LambdaMART semantics ("topk" pair method):
    objective "rank:ndcg" (default), "rank:pairwise" or "rank:map". Fit with
    query groups as group sizes or a sorted qid array (XGBRanker API);
    sample_weight is one weight per group. predict() returns raw scores.
    Default metric ndcg@k (map@k for rank:map), higher is better; set
    metric="ndcg@10" etc. for another cut-off."""
    _objective = "rank:ndcg"
    _estimator_type = "ranker"
    _RANK_PARAMS = ("lambdarank_num_pair_per_sample", "lambdarank_pair_method",
                    "ndcg_exp_gain", "lambdarank_score_normalization",
                    "lambdarank_normalization")

    def __init__(self, objective="rank:ndcg", lambdarank_num_pair_per_sample=None,
                 lambdarank_pair_method="topk", ndcg_exp_gain=True,
                 lambdarank_score_normalization=True, lambdarank_normalization=True,
                 **kwargs):
        super().__init__(objective=objective, **kwargs)
        self.lambdarank_num_pair_per_sample = lambdarank_num_pair_per_sample
        self.lambdarank_pair_method = lambdarank_pair_method
        self.ndcg_exp_gain = ndcg_exp_gain
        self.lambdarank_score_normalization = lambdarank_score_normalization
        self.lambdarank_normalization = lambdarank_normalization

    def get_params(self, deep=True):
        out = super().get_params(deep)
        out.update({k: getattr(self, k) for k in self._RANK_PARAMS})
        return out

    def set_params(self, **params):
        rank = {k: params.pop(k) for k in list(params) if k in self._RANK_PARAMS}
        for k, v in rank.items():
            setattr(self, k, v)
        return super().set_params(**params)

    def _config(self, early_stopping_rounds, eval_every):
        cfg = super()._config(early_stopping_rounds, eval_every)
        m = cfg.get("metric")
        if isinstance(m, str) and "@" in m:
            name, k = m.split("@", 1)
            cfg["metric"], cfg["eval_at"] = name, int(k)
        if self.lambdarank_num_pair_per_sample is not None:
            cfg["lambdarank_num_pair_per_sample"] = int(self.lambdarank_num_pair_per_sample)
        cfg["lambdarank_pair_method"] = str(self.lambdarank_pair_method)
        cfg["ndcg_exp_gain"] = bool(self.ndcg_exp_gain)
        cfg["lambdarank_score_normalization"] = bool(self.lambdarank_score_normalization)
        cfg["lambdarank_normalization"] = bool(self.lambdarank_normalization)
        return cfg

    def fit(self, X, y=None, *, group=None, qid=None, sample_weight=None, eval_set=None,
            eval_group=None, eval_qid=None, eval_sample_weight=None,
            early_stopping_rounds=None, eval_every=0, init_model=None):
        if isinstance(X, Dataset):
            y = X.label if y is None else y
            if group is None and qid is None:
                group = X.group
        else:
            X = _interop.to_numpy(X)
        y = _interop.to_numpy(y)
        extra = {}
        sizes = _group_sizes(group, qid, len(y), "training set")
        if sizes is not None:
            extra["group"] = sizes
        if sample_weight is not None:
            extra["group_weights"] = [float(v) for v in np.asarray(sample_weight).ravel()]
        if isinstance(eval_set, list):
            if len(eval_set) != 1:
                raise ValueError("only a single eval_set is supported")
            eval_set = eval_set[0]
        if eval_set is not None:
            unpack = lambda v: v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v
            ev = eval_set if isinstance(eval_set, Dataset) else tuple(eval_set)
            if isinstance(ev, Dataset) or isinstance(ev[0], Dataset):
                vd = ev if isinstance(ev, Dataset) else ev[0]
                if eval_group is None and eval_qid is None:
                    eval_group = vd.group
            _, yv, _ = _dataset_eval(ev)
            vs = _group_sizes(unpack(eval_group), unpack(eval_qid), len(yv), "eval_set")
            if vs is not None:
                extra["valid_group"] = vs
            if eval_sample_weight is not None:
                extra["valid_group_weights"] = [
                    float(v) for v in np.asarray(unpack(eval_sample_weight)).ravel()]
        self._fit_extra = extra
        try:
            return super().fit(X, y, eval_set=eval_set,
                               early_stopping_rounds=early_stopping_rounds,
                               eval_every=eval_every, init_model=init_model)
        finally:
            self._fit_extra = None

    def _encode_labels(self, y):
        return np.asarray(y, dtype=np.float32).ravel()

    def predict(self, X, iteration_range=None):
        """Raw ranking scores (higher ranks first)."""
        return _interop.wrapper_for(X)(self._raw_predict(X, iteration_range))
