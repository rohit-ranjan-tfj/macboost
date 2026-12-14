"""ctypes bridge to libmacboostc.dylib (the Swift core's C ABI)."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np


def _find_library() -> str:
    candidates = []
    if env := os.environ.get("MACBOOST_LIB"):
        candidates.append(Path(env))
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "libmacboostc.dylib")
    # Running from a source checkout: ../../.build/release relative to python/macboost.
    repo = pkg_dir.parent.parent
    candidates.append(repo / ".build" / "release" / "libmacboostc.dylib")
    for c in candidates:
        if c.is_file():
            return str(c)
    raise OSError(
        "libmacboostc.dylib not found. Build it with `swift build -c release` "
        "(or scripts/build_python.sh to bundle it), or set MACBOOST_LIB."
    )


_c_char_pp = ctypes.POINTER(ctypes.c_char_p)
_f32_p = ctypes.POINTER(ctypes.c_float)
# Custom objective / metric callbacks (macboost_train_ex).
_GRAD_FN = ctypes.CFUNCTYPE(ctypes.c_int32, _f32_p, ctypes.c_int64, _f32_p, _f32_p)
_METRIC_FN = ctypes.CFUNCTYPE(ctypes.c_int32, _f32_p, ctypes.c_int64,
                              ctypes.POINTER(ctypes.c_double))

_lib_instance = None


class _LazyLib:
    """Defers dylib loading so `import macboost` works on any platform;
    only training/native inference require the Metal core."""

    def __getattr__(self, name):
        global _lib_instance
        if _lib_instance is None:
            if os.environ.get("MACBOOST_FORCE_PYTHON"):
                raise OSError("MACBOOST_FORCE_PYTHON is set")
            _lib_instance = ctypes.CDLL(_find_library())
            _configure(_lib_instance)
        return getattr(_lib_instance, name)


def native_available() -> bool:
    try:
        _lib.macboost_num_trees   # noqa: B018 — probe the load
        return True
    except OSError:
        return False


_lib = _LazyLib()

def _configure(_lib):
    _lib.macboost_train.restype = ctypes.c_void_p
    _lib.macboost_train.argtypes = [
        ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
        _f32_p, _f32_p, _f32_p, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    _lib.macboost_select_features.restype = ctypes.c_int32
    _lib.macboost_select_features.argtypes = [
        ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), _f32_p,
        _c_char_pp,
    ]
    _lib.macboost_predict_contrib.restype = ctypes.c_int32
    _lib.macboost_predict_contrib.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    _lib.macboost_feature_importance.restype = ctypes.c_int32
    _lib.macboost_feature_importance.argtypes = [ctypes.c_void_p, ctypes.c_int32, _f32_p]
    _lib.macboost_predict.restype = ctypes.c_int32
    _lib.macboost_predict.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, _f32_p, _c_char_pp,
    ]
    # Fork additions: optional, so these bindings still load older builds
    # (e.g. older builds) that lack them.
    if hasattr(_lib, "macboost_train_ex"):
        _lib.macboost_train_ex.restype = ctypes.c_void_p
        _lib.macboost_train_ex.argtypes = [
            ctypes.c_char_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
            _f32_p, _f32_p, _f32_p, ctypes.c_int64, _f32_p,
            _GRAD_FN, _METRIC_FN, _c_char_pp,
        ]
    if hasattr(_lib, "macboost_dataset_create"):
        _vp = ctypes.c_void_p
        _lib.macboost_dataset_create.restype = _vp
        _lib.macboost_dataset_create.argtypes = [ctypes.c_char_p, _vp, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
                                                 _vp, _c_char_pp]
        _lib.macboost_dataset_free.restype = None
        _lib.macboost_dataset_free.argtypes = [_vp]
        _lib.macboost_dataset_shape.restype = None
        _lib.macboost_dataset_shape.argtypes = [_vp, ctypes.POINTER(ctypes.c_int64)]
        _lib.macboost_dataset_shares_binning.restype = ctypes.c_int32
        _lib.macboost_dataset_shares_binning.argtypes = [_vp, _vp]
        _lib.macboost_dataset_subset.restype = _vp
        _lib.macboost_dataset_subset.argtypes = [_vp, ctypes.POINTER(ctypes.c_int64),
                                                 ctypes.c_int64, _c_char_pp]
        if hasattr(_lib, "macboost_dataset_take"):
            _i64_p = ctypes.POINTER(ctypes.c_int64)
            _lib.macboost_dataset_take.restype = _vp
            _lib.macboost_dataset_take.argtypes = [_vp, _i64_p, ctypes.c_int64, _i64_p,
                                                   ctypes.c_int64, _c_char_pp]
            _lib.macboost_dataset_hstack.restype = _vp
            _lib.macboost_dataset_hstack.argtypes = [_vp, _vp, _c_char_pp]
            _lib.macboost_dataset_memory.restype = None
            _lib.macboost_dataset_memory.argtypes = [_vp, _i64_p]
        if hasattr(_lib, "macboost_dataset_edges"):
            _lib.macboost_dataset_create_rows.restype = _vp
            _lib.macboost_dataset_create_rows.argtypes = [
                ctypes.c_char_p, _vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
                _vp, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, _c_char_pp]
            _lib.macboost_dataset_from_edges.restype = _vp
            _lib.macboost_dataset_from_edges.argtypes = [ctypes.c_char_p, _f32_p, ctypes.c_int64,
                                                         ctypes.c_int64, _c_char_pp]
            _lib.macboost_dataset_edges.restype = None
            _lib.macboost_dataset_edges.argtypes = [_vp, _f32_p]
            _lib.macboost_dataset_lanes.restype = ctypes.c_int32
            _lib.macboost_dataset_lanes.argtypes = [_vp, ctypes.POINTER(ctypes.c_uint8)]
        _lib.macboost_train_binned.restype = _vp
        _lib.macboost_train_binned.argtypes = [ctypes.c_char_p, _vp, _f32_p, _f32_p, _vp,
                                               _f32_p, ctypes.c_int64, _f32_p,
                                               _GRAD_FN, _METRIC_FN, _c_char_pp]
    if hasattr(_lib, "macboost_predict_n"):
        _lib.macboost_predict_n.restype = ctypes.c_int32
        _lib.macboost_predict_n.argtypes = [
            ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            _f32_p, _c_char_pp,
        ]
    if hasattr(_lib, "macboost_predict_leaf"):
        _lib.macboost_predict_leaf.restype = ctypes.c_int64
        _lib.macboost_predict_leaf.argtypes = [
            ctypes.c_void_p, _f32_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32), _c_char_pp,
        ]
    if hasattr(_lib, "macboost_eval_history"):
        _lib.macboost_eval_history.restype = ctypes.c_int64
        _lib.macboost_eval_history.argtypes = [ctypes.c_void_p, _f32_p, ctypes.c_int64]
        _lib.macboost_eval_metric.restype = ctypes.c_void_p   # char* we must free ourselves
        _lib.macboost_eval_metric.argtypes = [ctypes.c_void_p]
    _lib.macboost_save.restype = ctypes.c_int32
    _lib.macboost_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _c_char_pp]
    _lib.macboost_load.restype = ctypes.c_void_p
    _lib.macboost_load.argtypes = [ctypes.c_char_p, _c_char_pp]
    _lib.macboost_serialize.restype = ctypes.c_void_p   # char* we must free ourselves
    _lib.macboost_serialize.argtypes = [ctypes.c_void_p, _c_char_pp]
    _lib.macboost_deserialize.restype = ctypes.c_void_p
    _lib.macboost_deserialize.argtypes = [ctypes.c_char_p, _c_char_pp]
    _lib.macboost_fold.restype = ctypes.c_int32
    _lib.macboost_fold.argtypes = [ctypes.c_void_p, ctypes.c_float, _f32_p,
                                   ctypes.c_int64, _c_char_pp]
    _lib.macboost_calibration.restype = ctypes.c_int64
    _lib.macboost_calibration.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                          _f32_p, ctypes.c_int64]
    _lib.macboost_set_projection.restype = ctypes.c_int32
    _lib.macboost_set_projection.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _c_char_pp]
    _lib.macboost_projection.restype = ctypes.c_void_p
    _lib.macboost_projection.argtypes = [ctypes.c_void_p]
    for name in ("macboost_num_trees", "macboost_num_features", "macboost_best_iteration",
                 "macboost_num_classes", "macboost_input_width"):
        fn = getattr(_lib, name)
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p]
    _lib.macboost_warnings.restype = ctypes.c_void_p   # char* we must free ourselves
    _lib.macboost_warnings.argtypes = [ctypes.c_void_p]
    _lib.macboost_free.restype = None
    _lib.macboost_free.argtypes = [ctypes.c_void_p]
    _lib.macboost_free_string.restype = None
    _lib.macboost_free_string.argtypes = [ctypes.c_char_p]


class MacBoostError(RuntimeError):
    pass


def _take_error(err: ctypes.c_char_p) -> str:
    msg = err.value.decode() if err.value else "unknown error"
    # err.value copies the bytes; free the C string.
    _lib.macboost_free_string(err)
    return msg


def _feature_major(X) -> tuple[np.ndarray, int, int]:
    """(n, f) array-like -> contiguous feature-major float32 + (rows, cols)."""
    a = np.asarray(X, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {a.shape}")
    rows, cols = a.shape
    return np.ascontiguousarray(a.T), rows, cols


def _f32(a: np.ndarray) -> "ctypes._Pointer":
    return a.ctypes.data_as(_f32_p)


class _Handle:
    """Owns a booster handle and frees it on GC."""

    def __init__(self, ptr: int):
        self.ptr = ptr

    def __del__(self):
        if getattr(self, "ptr", None):
            _lib.macboost_free(self.ptr)
            self.ptr = None

    # pickle / deepcopy carry the model bytes, never the raw pointer.
    def __reduce__(self):
        return (_Handle._restore, (to_bytes(self),))

    @staticmethod
    def _restore(blob):
        return from_bytes(blob)


def _grad_callback(objective, y_true, errors):
    """Wrap obj(y_true, y_pred) -> (grad, hess) as a C callback. y_pred are
    raw scores (margins). Exceptions are kept in `errors` and re-raised by
    train() once the native call returns."""
    def cb(p, n, g, h):
        try:
            preds = np.ctypeslib.as_array(p, shape=(n,)).copy()
            grad, hess = objective(y_true, preds)
            for name, arr, out in (("grad", grad, g), ("hess", hess, h)):
                a = np.asarray(arr, dtype=np.float32).ravel()
                if a.shape[0] != n:
                    raise ValueError(f"custom objective returned {a.shape[0]} {name} "
                                     f"values for {n} rows")
                np.ctypeslib.as_array(out, shape=(n,))[:] = a
            return 0
        except BaseException as e:          # noqa: BLE001 — re-raised in train()
            errors.append(e)
            return 1
    return _GRAD_FN(cb)


def _metric_callback(metric, y_true, errors):
    """Wrap metric(y_true, y_pred) -> float (lower is better). Multiclass
    y_pred arrives as an (n, K) array of raw scores."""
    rows = y_true.shape[0]

    def cb(p, n, out):
        try:
            preds = np.ctypeslib.as_array(p, shape=(n,)).copy()
            if n != rows:
                preds = preds.reshape(n // rows, rows).T
            out[0] = float(metric(y_true, preds))
            return 0
        except BaseException as e:          # noqa: BLE001 — re-raised in train()
            errors.append(e)
            return 1
    return _METRIC_FN(cb)


class _DSHandle:
    """Owns a native binned dataset (bin once, train many) and frees it on GC."""

    def __init__(self, ptr: int):
        self.ptr = ptr
        shape = (ctypes.c_int64 * 3)()
        _lib.macboost_dataset_shape(ptr, shape)
        self.rows, self.cols, self.num_bins = int(shape[0]), int(shape[1]), int(shape[2])
        self.nbytes, self.shared_nbytes, self.max_bin = 0, 0, self.num_bins
        if hasattr(_lib, "macboost_dataset_memory"):           # absent from older native builds
            _lib.macboost_dataset_memory(ptr, shape)
            self.nbytes, self.shared_nbytes, self.max_bin = (int(v) for v in shape)

    def __del__(self):
        if getattr(self, "ptr", None):
            _lib.macboost_dataset_free(self.ptr)
            self.ptr = None

    def shares_binning(self, other: "_DSHandle") -> bool:
        return bool(_lib.macboost_dataset_shares_binning(self.ptr, other.ptr))


_DTYPES = {np.dtype(np.float32): 0, np.dtype(np.uint8): 1, np.dtype(np.int8): 2}


def _need(symbol: str, what: str):
    if not hasattr(_lib, symbol):
        raise MacBoostError(f"this native build has no support for {what}")


def dataset_create(config: dict, X, reference: "_DSHandle | None" = None,
                   edge_rows=None) -> _DSHandle:
    """Bin X once. float input -> float32; uint8 / int8 stay 8-bit codes (never
    widened). Row-major input is read in place (zero-copy when page-aligned).
    edge_rows (index array): the edges come from these rows only."""
    _need("macboost_dataset_create", "Datasets")
    a = np.asarray(X)
    if a.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {a.shape}")
    if a.dtype not in (np.uint8, np.int8):
        a = a.astype(np.float32, copy=False)
    a = np.ascontiguousarray(a)
    rows, cols = a.shape
    err = ctypes.c_char_p()
    args = (json.dumps(config).encode(), a.ctypes.data_as(ctypes.c_void_p), rows, cols, 1,
            _DTYPES[a.dtype], reference.ptr if reference is not None else None)
    if edge_rows is None:
        ptr = _lib.macboost_dataset_create(*args, ctypes.byref(err))
    else:
        _need("macboost_dataset_create_rows", "edge_rows")
        idx = np.ascontiguousarray(np.asarray(edge_rows, dtype=np.int64).ravel())
        ptr = _lib.macboost_dataset_create_rows(
            *args, idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(idx), ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _DSHandle(ptr)


def dataset_from_edges(config: dict, edges) -> _DSHandle:
    """A dataset with no rows that carries a binning (n_features rows of ascending
    upper edges): the `reference` for binning data with these edges."""
    _need("macboost_dataset_from_edges", "edges=")
    e = np.ascontiguousarray(np.asarray(edges, dtype=np.float32))
    if e.ndim != 2:
        raise ValueError(f"edges must be 2-dimensional (n_features, num_bins - 2), got shape {e.shape}")
    err = ctypes.c_char_p()
    ptr = _lib.macboost_dataset_from_edges(
        json.dumps(config).encode(), e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        e.shape[0], e.shape[1], ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _DSHandle(ptr)


def dataset_edges(ds: _DSHandle) -> np.ndarray:
    """The upper bin edges, (n_features, num_bins - 2) float32."""
    _need("macboost_dataset_edges", "Dataset.edges")
    out = np.empty((ds.cols, ds.num_bins - 2), dtype=np.float32)
    _lib.macboost_dataset_edges(ds.ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def dataset_lanes(ds: _DSHandle):
    """(0 = 8-bit histogram lanes, 1 = 4-bit, 2 = mixed; per column: read at 4 bits)."""
    _need("macboost_dataset_lanes", "Dataset.info")
    four = np.zeros(ds.cols, dtype=np.uint8)
    lanes = _lib.macboost_dataset_lanes(ds.ptr, four.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    return int(lanes), four.astype(bool)


def dataset_take(ds: _DSHandle, rows=None, cols=None) -> _DSHandle:
    """Rows and columns of a dataset (index arrays; None keeps all), without re-binning."""
    def arg(v):
        if v is None:
            return None, None, 0
        idx = np.ascontiguousarray(np.asarray(v, dtype=np.int64).ravel())
        return idx, idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(idx)
    (_r, r_ptr, nr), (_c, c_ptr, nc) = arg(rows), arg(cols)       # _r, _c keep the arrays alive
    err = ctypes.c_char_p()
    ptr = _lib.macboost_dataset_take(ds.ptr, r_ptr, nr, c_ptr, nc, ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _DSHandle(ptr)


def dataset_hstack(a: _DSHandle, b: _DSHandle) -> _DSHandle:
    """The columns of a, then of b; a's memory is shared where its bin count is kept."""
    err = ctypes.c_char_p()
    ptr = _lib.macboost_dataset_hstack(a.ptr, b.ptr, ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _DSHandle(ptr)


def train(config: dict, X, y, eval_set=None, sample_weight=None,
          objective=None, metric=None) -> _Handle:
    """objective: callable(y_true, y_pred) -> (grad, hess), y_pred raw scores.
    metric: callable(y_true, y_pred) -> float on the eval set, lower is better.
    X may be a binned dataset (_DSHandle); so may the eval_set's X, if it was
    built with reference = X."""
    binned = isinstance(X, _DSHandle)
    if binned:
        Xf, rows, cols, layout = None, X.rows, X.cols, 1
    elif "init_model" in config:
        # Warm starts need the feature-major layout for seed predictions.
        Xf, rows, cols = _feature_major(X)
        layout = 0
    else:
        # Row-major fast path: numpy's native layout goes straight through the
        # ABI with no transpose copy (the core strides over it during binning).
        a = np.asarray(X, dtype=np.float32)
        if a.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {a.shape}")
        Xf = np.ascontiguousarray(a)          # no-op if already C-contiguous f32
        rows, cols = a.shape
        layout = 1
    y2 = np.asarray(y, dtype=np.float32)
    n_target = 1
    if y2.ndim == 2 and y2.shape[1] > 1 and config.get("objective") != "multiclass":
        # Multi-target: the core takes labels target-major.
        n_target = y2.shape[1]
        if y2.shape[0] != rows:
            raise ValueError(f"y has {y2.shape[0]} rows, X has {rows}")
        config = dict(config, num_target=n_target)
        ya = np.ascontiguousarray(y2.T).ravel()
    else:
        ya = np.ascontiguousarray(y2.ravel())
        if ya.shape[0] != rows:
            raise ValueError(f"y has {ya.shape[0]} rows, X has {rows}")
    w_ptr = None
    if sample_weight is not None:
        wa = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float32).ravel())
        if wa.shape[0] != rows:
            raise ValueError(f"sample_weight has {wa.shape[0]} rows, X has {rows}")
        w_ptr = _f32(wa)

    xv_ptr, yv_ptr, vrows, yva, vds = None, None, 0, None, None
    if eval_set is not None:
        Xv, yv = eval_set
        if isinstance(Xv, _DSHandle):
            if not binned or not X.shares_binning(Xv):
                raise ValueError("a binned eval set must be built with reference= the training "
                                 "Dataset")
            vds, vrows = Xv, Xv.rows
        else:
            Xvf, vrows, vcols = _feature_major(Xv)
            if vcols != cols:
                raise ValueError("eval_set feature count differs from X")
            xv_ptr = _f32(Xvf)
        yv2 = np.asarray(yv, dtype=np.float32)
        if n_target > 1:
            if yv2.shape != (vrows, n_target):
                raise ValueError(f"eval_set y must be ({vrows}, {n_target}), got {yv2.shape}")
            yva = np.ascontiguousarray(yv2.T).ravel()
        else:
            yva = np.ascontiguousarray(yv2.ravel())
            if yva.shape[0] != vrows:
                raise ValueError("eval_set X/y row mismatch")
        yv_ptr = _f32(yva)

    err = ctypes.c_char_p()
    errors: list = []
    if metric is not None and yva is None:
        raise ValueError("a custom eval metric needs an eval_set")
    # Keep the ctypes callback objects alive for the whole native call.
    gcb = _grad_callback(objective, ya.copy(), errors) if objective else _GRAD_FN()
    mcb = (_metric_callback(metric, yv2.copy() if n_target > 1 else yva.copy(), errors)
           if metric else _METRIC_FN())          # multi-target: y_true is (n, K)
    if metric is not None:
        config = dict(config, custom_metric_name=getattr(metric, "__name__", "custom"))
    cfg = json.dumps(config).encode()
    if binned:
        ptr = _lib.macboost_train_binned(cfg, X.ptr, _f32(ya), w_ptr,
                                         vds.ptr if vds is not None else None,
                                         xv_ptr, vrows, yv_ptr, gcb, mcb, ctypes.byref(err))
    elif objective is None and metric is None:
        ptr = _lib.macboost_train(cfg, _f32(Xf), rows, cols, layout, _f32(ya), w_ptr,
                                  xv_ptr, vrows, yv_ptr, ctypes.byref(err))
    else:
        if not hasattr(_lib, "macboost_train_ex"):
            raise MacBoostError("this native build has no custom objective/metric support")
        ptr = _lib.macboost_train_ex(cfg, _f32(Xf), rows, cols, layout, _f32(ya), w_ptr,
                                     xv_ptr, vrows, yv_ptr, gcb, mcb, ctypes.byref(err))
    if errors:                          # the user's own exception wins
        if ptr:
            _lib.macboost_free(ptr)
        else:
            _take_error(err)                # frees the native message
        raise errors[0]
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def select_features(config: dict, X, y, sample_weight=None,
                    rounds: int = 20, trees: int = 0, alpha: float = 0.05,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boruta shadow selection in the native core. Returns (hits, decision,
    gain_ratio) where decision is 2=confirmed, 1=tentative, 0=rejected."""
    Xf, rows, cols = _feature_major(X)
    ya = np.ascontiguousarray(np.asarray(y, dtype=np.float32).ravel())
    if ya.shape[0] != rows:
        raise ValueError(f"y has {ya.shape[0]} rows, X has {rows}")
    w_ptr = None
    if sample_weight is not None:
        wa = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float32).ravel())
        if wa.shape[0] != rows:
            raise ValueError(f"sample_weight has {wa.shape[0]} rows, X has {rows}")
        w_ptr = _f32(wa)
    hits = np.empty(cols, dtype=np.int32)
    decision = np.empty(cols, dtype=np.int32)
    ratio = np.empty(cols, dtype=np.float32)
    err = ctypes.c_char_p()
    rc = _lib.macboost_select_features(
        json.dumps(config).encode(), _f32(Xf), rows, cols, _f32(ya), w_ptr,
        rounds, trees, alpha, seed,
        hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        decision.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        _f32(ratio), ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return hits, decision, ratio


def predict_leaf(handle: _Handle, X, num_trees: int | None = None) -> np.ndarray:
    """(rows, trees) int32 leaf heap indices."""
    if not hasattr(_lib, "macboost_predict_leaf"):
        raise MacBoostError("this native build has no leaf prediction")
    Xf, rows, cols = _feature_major(X)
    total = _lib.macboost_num_trees(handle.ptr)
    T = total if num_trees is None else min(int(num_trees), total)
    out = np.empty(rows * T, dtype=np.int32)
    err = ctypes.c_char_p()
    got = _lib.macboost_predict_leaf(handle.ptr, _f32(Xf), rows, cols,
                                     -1 if num_trees is None else int(num_trees),
                                     out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                     ctypes.byref(err))
    if got < 0:
        raise MacBoostError(_take_error(err))
    return out.reshape(rows, T)


def predict(handle: _Handle, X, num_trees: int | None = None) -> np.ndarray:
    """num_trees: use only the first that many trees (None = all)."""
    Xf, rows, cols = _feature_major(X)
    k = _lib.macboost_num_classes(handle.ptr)
    out = np.empty(rows * k, dtype=np.float32)
    err = ctypes.c_char_p()
    if num_trees is None and not hasattr(_lib, "macboost_predict_n"):
        rc = _lib.macboost_predict(handle.ptr, _f32(Xf), rows, cols, _f32(out),
                                   ctypes.byref(err))
    else:
        rc = _lib.macboost_predict_n(handle.ptr, _f32(Xf), rows, cols,
                                     -1 if num_trees is None else int(num_trees),
                                     _f32(out), ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return out.reshape(rows, k) if k > 1 else out


def predict_contrib(handle: _Handle, X) -> np.ndarray:
    Xf, rows, cols = _feature_major(X)
    k = _lib.macboost_num_classes(handle.ptr)
    f = _lib.macboost_num_features(handle.ptr)     # tree width (projected space)
    out = np.empty(rows * k * (f + 1), dtype=np.float32)
    err = ctypes.c_char_p()
    rc = _lib.macboost_predict_contrib(handle.ptr, _f32(Xf), rows, cols,
                                       _f32(out), ctypes.byref(err))
    if rc != 0:
        raise MacBoostError(_take_error(err))
    return out.reshape(rows, k * (f + 1))


def feature_importance(handle: _Handle, importance_type: str) -> np.ndarray:
    n = _lib.macboost_num_features(handle.ptr)
    out = np.empty(n, dtype=np.float32)
    t = 1 if importance_type == "split" else 0
    if _lib.macboost_feature_importance(handle.ptr, t, _f32(out)) != 0:
        raise MacBoostError("feature_importance failed")
    return out


def save(handle: _Handle, path: str) -> None:
    err = ctypes.c_char_p()
    if _lib.macboost_save(handle.ptr, str(path).encode(), ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def load(path: str) -> _Handle:
    err = ctypes.c_char_p()
    ptr = _lib.macboost_load(str(path).encode(), ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def to_bytes(handle: _Handle) -> bytes:
    """The model as UTF-8 JSON, byte-identical to what save() writes."""
    err = ctypes.c_char_p()
    ptr = _lib.macboost_serialize(handle.ptr, ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    data = ctypes.string_at(ptr)
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return data


def from_bytes(data: bytes) -> _Handle:
    err = ctypes.c_char_p()
    ptr = _lib.macboost_deserialize(bytes(data), ctypes.byref(err))
    if not ptr:
        raise MacBoostError(_take_error(err))
    return _Handle(ptr)


def warnings_of(handle: _Handle) -> list[str]:
    ptr = _lib.macboost_warnings(handle.ptr)
    if not ptr:
        return []
    text = ctypes.string_at(ptr).decode()
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return text.splitlines()


def eval_history(handle: _Handle) -> tuple[str, np.ndarray]:
    """(metric name, validation metric after each boosting round)."""
    if not hasattr(_lib, "macboost_eval_history"):
        return "", np.empty(0, dtype=np.float32)
    n = _lib.macboost_eval_history(handle.ptr, None, 0)
    out = np.empty(max(n, 0), dtype=np.float32)
    if n > 0:
        _lib.macboost_eval_history(handle.ptr, _f32(out), n)
    ptr = _lib.macboost_eval_metric(handle.ptr)
    name = ctypes.string_at(ptr).decode() if ptr else ""
    if ptr:
        _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return name, out


def num_trees(handle: _Handle) -> int:
    return _lib.macboost_num_trees(handle.ptr)


def num_features(handle: _Handle) -> int:
    return _lib.macboost_num_features(handle.ptr)


def best_iteration(handle: _Handle) -> int:
    return _lib.macboost_best_iteration(handle.ptr)


def fold(handle: _Handle, scale: float, offset: np.ndarray) -> None:
    off = np.ascontiguousarray(offset, dtype=np.float32).ravel()
    err = ctypes.c_char_p()
    if _lib.macboost_fold(handle.ptr, float(scale), _f32(off), off.size,
                          ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def calibration(handle: _Handle) -> dict | None:
    k = max(1, _lib.macboost_num_classes(handle.ptr))
    scale = ctypes.c_float()
    off = np.zeros(k, dtype=np.float32)
    folds = _lib.macboost_calibration(handle.ptr, ctypes.byref(scale), _f32(off), k)
    if folds <= 0:
        return None
    return {"scale": float(scale.value), "offset": off.astype(np.float64).tolist(),
            "folds": int(folds)}


def set_projection(handle: _Handle, proj_dict) -> None:
    err = ctypes.c_char_p()
    payload = json.dumps(proj_dict).encode() if proj_dict is not None else b""
    if _lib.macboost_set_projection(handle.ptr, payload, ctypes.byref(err)) != 0:
        raise MacBoostError(_take_error(err))


def projection(handle: _Handle):
    ptr = _lib.macboost_projection(handle.ptr)
    if not ptr:
        return None
    text = ctypes.cast(ptr, ctypes.c_char_p).value.decode()
    _lib.macboost_free_string(ctypes.cast(ptr, ctypes.c_char_p))
    return json.loads(text)


def input_width(handle: _Handle) -> int:
    return _lib.macboost_input_width(handle.ptr)
