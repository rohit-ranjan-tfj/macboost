# MacBoost (fork): faster, deterministic, closer to XGBoost

A fork of [MacBoost](https://github.com/alex-rowley/macboost) 1.6.3 (based on upstream
commit [`173cc80`](https://github.com/alex-rowley/macboost/commit/173cc80f66ae733e313055d17b6adcf2b9dcada9)), the
gradient-boosting library that runs the XGBoost/LightGBM histogram algorithm as
Metal compute kernels on the GPU of Apple-silicon Macs. It keeps upstream's API,
model format and features, and adds:

- **Deterministic training.** Histogram sums use exact integer arithmetic, so the
  same fit twice gives bit-identical trees (upstream's float atomics did not).
- **Much wider XGBoost coverage**: ranking, DART, multi-target, interaction
  constraints, per-level and per-node column sampling, L1 leaf regularisation,
  custom objectives, and more (see below).
- **Tree-for-tree parity with XGBoost** where both libraries see the same bins
  (integer-valued features): identical splits and leaf values for regression,
  logistic, multiclass, `reg_alpha`, `max_delta_step` and interaction constraints.
- **Speed**: column sampling skips histogram work entirely (~4x faster at
  `colsample_bytree=0.1`), and features with at most 15 distinct values use a 4-bit
  histogram path automatically, also when a few other columns need more bins.

Everything in the [upstream README](https://github.com/alex-rowley/macboost#readme)
(objectives, categoricals, monotone constraints, GOSS, SHAP, calibration, export to
XGBoost JSON / ONNX, CLI, Swift API) still applies.

## XGBoost features added

| Feature | XGBoost equivalent |
|---|---|
| `MacBoostRanker`: `rank:ndcg`, `rank:pairwise`, `rank:map` (LambdaMART, top-k pairs), `ndcg@k` / `map@k` metrics | `XGBRanker` |
| `booster="dart"` with `rate_drop`, `skip_drop`, `one_drop`, `sample_type`, `normalize_type` | DART booster |
| Multi-target regression: `fit(X, Y)` with `Y` of shape (n, K) | `multi_strategy="one_output_per_tree"` |
| `interaction_constraints` (list of lists or XGBoost's string form) | same |
| `colsample_bylevel`, `colsample_bynode` | same |
| `reg_alpha` (L1 on leaf weights), `max_delta_step` | same |
| Custom `objective=callable(y_true, y_pred)` and eval-metric callables | `obj=`, `custom_metric=` |
| `random_state`, `evals_result_`, `predict(..., iteration_range=(0, n))` | same |
| `apply(X)`: leaf index per (row, tree) | `pred_leaf=True` |
| Exact bins for features with at most `max_bin` distinct values | same binning rule |
| Precise hessians for logistic, weighted and custom losses (20-bit instead of 7-bit) | exact hessian sums |

Parity is checked tree by tree against XGBoost 3.4. On real-valued data, results
match up to near-tie splits: gradients are quantised to 16 bits for speed, so two
splits whose gains differ by less than that rounding can resolve differently.
Accuracy is unaffected.

## Optional extras

- `macboost.Dataset(X, ...)`: bin once on the GPU and reuse across fits; uint8/int8
  input is binned without widening to float. Further Datasets are built from the bins
  instead of binning again, and each fits exactly like one binned from the same values:
  - `ds.subset(rows, cols)`: folds and feature sets.
  - `ds.add_columns(X_new)` and `Dataset.hstack([a, b])`: more columns. The first
    Dataset's memory is shared rather than copied, so a baseline and its variants fit in
    memory together.
  - `ds.info`: bins per column, and whether the Dataset is stored, and so read by
    fits, on the 4-bit path (`info["lanes"]` is `"4-bit"`, `"mixed"` or `"8-bit"`), so a
    pipeline can assert that a column change did not slow every fit.
  - `ds.edges` and `Dataset(X, edges=...)`: export the bin edges and bin other data
    with them later. `Dataset(X, edge_rows=rows)` computes the edges from chosen rows
    only (a training period) and bins every row with them.
  - `bin_mode="segment_quantile"` with `segment=`, or
    `macboost.segment_quantile_codes(X, segment, levels)`: each value becomes its
    quantile level within its own segment (per-group quintiles and the like).
  - Large inputs are binned a slice (1 GiB) at a time, so the GPU holds the bins and
    one slice of the input rather than the bins and all of it.
  - Columns with at most 15 distinct values are stored at 4 bits, and a fit reads the
    Dataset where it is, without a copy of its own. 7.2M rows x 1,048 uint8 columns (22
    with 255 levels, the rest with 5) take 3.9 GB (`ds.nbytes`), and 17.4M such rows
    train on a 16 GB machine.
- `fit(dataset, init_model=model)`: continue training on a Dataset, not only on raw `X`.
- `metric="corr"` / `"spearman"`, optionally averaged over segments (`eval_segment=`), and
  `macboost.segment_scores(...)`.
- `macboost.fit_many(estimators, X, y)`: fits several models concurrently on one
  shared binned dataset; `y` may be a list with one target per estimator.
- Validation scoring overlaps the next trees' GPU work (same results, less waiting).
- GPU work that fails (out of memory on a very large matrix, say) raises `MacBoostError`
  from `Dataset(...)` or `fit`, instead of a model built from the failed work (its trees
  had no splits). A fit whose trees never split on labels that vary warns.

## Speed

ms per tree on an M5 MacBook Air, depth 6, learning rate 0.1, 256 bins,
builds interleaved fit by fit. XGBoost 3.4 `tree_method="hist"` on all CPU cores.

| Data | XGBoost (CPU) | MacBoost 1.6.3 | this fork |
|---|---|---|---|
| 200k x 50 | 9.4 | 1.83 | 1.45 |
| 1M x 50 | 41.2 | 6.63 | 5.73 |
| 200k x 500 | 129 | 9.11 | 10.24 |
| 300k x 1000, `colsample_bytree=0.1`, depth 5 | 281 | 27.7 | 7.38 |

On dense continuous data the fork is within about 10% of upstream either way
(thermal noise on a fanless laptop is of the same size; determinism costs a few
percent). The large gains are with column sampling and low-cardinality features.

Mixed bin counts: with 1M rows x 1,048 uint8 columns, 22 of them with 255 levels and the
rest with 5, `colsample_bytree=0.1`, depth 5, a tree takes 16.4 ms (20.2 ms before the
narrow columns kept their 4-bit lanes; 15.6 ms when all 1,048 columns are narrow). The
trees are bit-identical to the 8-bit path.

## Install (from source)

Needs an Apple-silicon Mac, macOS 15+, and the Xcode command-line tools. Note that
`pip install macboost` installs upstream, not this fork.

```sh
git clone https://github.com/rohit-ranjan-tfj/macboost && cd macboost
swift build -c release && swift test
./scripts/build_wheel.sh && pip install python/dist/*.whl
```

## Quick start

```python
from macboost import MacBoostRegressor, MacBoostRanker

model = MacBoostRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                          colsample_bynode=0.5, reg_alpha=0.1, random_state=0)
model.fit(X, y, eval_set=(X_val, y_val), early_stopping_rounds=50)
model.evals_result_["validation_0"]           # per-round metric history
model.save_xgboost("model.xgb.json")          # loads in vanilla xgboost

ranker = MacBoostRanker(objective="rank:ndcg").fit(X, rel, qid=query_ids)
```

## License

MIT, as upstream. Original work by Alex Rowley and MacBoost contributors; see
[LICENSE](LICENSE).
