import Foundation
import MacBoost

// C ABI for language bindings (Python via ctypes). Handles are retained
// MacBooster instances; matrices are feature-major float32. All entry
// points report failures through an out-parameter error string that the
// caller frees with macboost_free_string.

private struct CConfig: Codable {
    var num_trees: Int?
    var seed: UInt64?
    var reg_alpha: Float?
    var max_delta_step: Float?
    var max_depth: Int?
    var learning_rate: Float?
    var lambda: Float?
    var min_child_weight: Float?
    var min_split_gain: Float?
    var num_bins: Int?
    var objective: String?
    var categorical_features: [Int]?
    var cat_smooth: Float?
    var cat_l2: Float?
    var min_data_per_group: Int?
    var max_cat_threshold: Int?
    var early_stopping_rounds: Int?
    var eval_every: Int?
    var verbose: Bool?
    var goss: Bool?
    var goss_top_rate: Float?
    var goss_other_rate: Float?
    var alpha: Float?
    var tweedie_variance_power: Float?
    var scale_pos_weight: Float?
    var subsample: Float?
    var feature_fraction: Float?
    var colsample_bylevel: Float?
    var colsample_bynode: Float?
    var monotone_constraints: [Int]?
    var interaction_constraints: [[Int]]?
    var group: [Int]?
    var group_weights: [Float]?
    var valid_group: [Int]?
    var valid_group_weights: [Float]?
    var lambdarank_num_pair_per_sample: Int?
    var lambdarank_pair_method: String?
    var ndcg_exp_gain: Bool?
    var lambdarank_score_normalization: Bool?
    var lambdarank_normalization: Bool?
    var eval_at: Int?
    var metric: String?
    var num_class: Int?
    var num_target: Int?
    var booster: String?
    var bin_mode: String?
    var missing_code: Int?
    var valid_segments: [Int32]?
    var rate_drop: Float?
    var skip_drop: Float?
    var one_drop: Bool?
    var sample_type: String?
    var normalize_type: String?
    var init_model: String?
    var allowed_features: [Int]?
    var num_leaves: Int?
    var projection: InputProjection?
    var custom_metric_name: String?
}

private func makeParams(_ cfg: CConfig) throws -> BoosterParams {
    var p = BoosterParams()
    if let v = cfg.num_trees { p.numTrees = v }
    if let v = cfg.max_depth { p.maxDepth = v }
    if let v = cfg.learning_rate { p.learningRate = v }
    if let v = cfg.lambda { p.lambda = v }
    if let v = cfg.min_child_weight { p.minChildHess = v }
    if let v = cfg.min_split_gain { p.minSplitGain = v }
    if let v = cfg.num_bins { p.numBins = v }
    if let v = cfg.categorical_features { p.categoricalFeatures = Set(v) }
    if let v = cfg.cat_smooth { p.catSmooth = v }
    if let v = cfg.cat_l2 { p.catL2 = v }
    if let v = cfg.min_data_per_group { p.minDataPerGroup = v }
    if let v = cfg.max_cat_threshold { p.maxCatThreshold = v }
    if let v = cfg.goss { p.goss = v }
    if let v = cfg.goss_top_rate { p.gossTopRate = v }
    if let v = cfg.goss_other_rate { p.gossOtherRate = v }
    if let v = cfg.alpha { p.alpha = v }
    if let v = cfg.tweedie_variance_power { p.tweedieVariancePower = v }
    if let v = cfg.scale_pos_weight { p.scalePosWeight = v }
    if let v = cfg.subsample { p.subsample = v }
    if let v = cfg.feature_fraction { p.featureFraction = v }
    if let v = cfg.colsample_bylevel { p.colsampleByLevel = v }
    if let v = cfg.colsample_bynode { p.colsampleByNode = v }
    if let v = cfg.monotone_constraints { p.monotoneConstraints = v }
    if let v = cfg.interaction_constraints { p.interactionConstraints = v }
    if let v = cfg.lambdarank_num_pair_per_sample { p.rankTopK = v }
    if let v = cfg.lambdarank_pair_method, v != "topk" {
        throw MacBoostError.invalidInput("lambdarank_pair_method '\(v)': only 'topk' is supported")
    }
    if let v = cfg.ndcg_exp_gain { p.ndcgExpGain = v }
    if let v = cfg.lambdarank_score_normalization { p.rankScoreNormalization = v }
    if let v = cfg.lambdarank_normalization { p.rankNormalization = v }
    if let v = cfg.eval_at { p.metricTopK = v }
    if let v = cfg.num_class { p.numClasses = v }
    if let v = cfg.num_target { p.numTargets = v }
    switch cfg.bin_mode ?? "quantile" {
    case "quantile": break
    case "levels": p.binMode = .levels
    case let m: throw MacBoostError.invalidInput("bin_mode '\(m)': use 'quantile' or 'levels'")
    }
    switch cfg.booster ?? "gbtree" {
    case "gbtree": break
    case "dart": p.dart = true
    case let b: throw MacBoostError.invalidInput("booster '\(b)': use 'gbtree' or 'dart'")
    }
    if let v = cfg.rate_drop { p.rateDrop = v }
    if let v = cfg.skip_drop { p.skipDrop = v }
    if let v = cfg.one_drop { p.oneDrop = v }
    // XGBoost 3.4 deprecates booster="dart": the tree booster drops trees
    // whenever dropout parameters are given. Either spelling turns DART on.
    if p.rateDrop > 0 || p.oneDrop { p.dart = true }
    switch cfg.sample_type ?? "uniform" {
    case "uniform": break
    case "weighted": p.dartWeightedSampling = true
    case let s: throw MacBoostError.invalidInput("sample_type '\(s)': use 'uniform' or 'weighted'")
    }
    switch cfg.normalize_type ?? "tree" {
    case "tree": break
    case "forest": p.dartNormalizeForest = true
    case let s: throw MacBoostError.invalidInput("normalize_type '\(s)': use 'tree' or 'forest'")
    }
    if let v = cfg.allowed_features { p.allowedFeatures = Set(v) }
    if let v = cfg.num_leaves, v > 0 { p.numLeaves = v }
    if let v = cfg.seed { p.seed = v }
    if let v = cfg.reg_alpha { p.regAlpha = v }
    if let v = cfg.max_delta_step { p.maxDeltaStep = v }
    if let v = cfg.metric, let m = EvalMetric(rawValue: v) { p.metric = m }
    switch cfg.objective ?? "regression" {
    case "regression", "l2", "mse": p.objective = .regression
    case "binary": p.objective = .binaryLogistic
    case "mae", "l1", "regression_l1": p.objective = .mae
    case "huber": p.objective = .huber
    case "quantile": p.objective = .quantile
    case "poisson": p.objective = .poisson
    case "tweedie": p.objective = .tweedie
    case "multiclass", "softmax": p.objective = .multiclass
    case "rank:pairwise": p.objective = .rankPairwise
    case "rank:ndcg", "lambdarank": p.objective = .rankNDCG
    case "rank:map": p.objective = .rankMAP
    case let o: throw MacBoostError.internalError("unknown objective '\(o)'")
    }
    return p
}

private func setError(_ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
                      _ message: String) {
    err?.pointee = strdup(message)
}

private func booster(_ handle: UnsafeMutableRawPointer) -> MacBooster {
    Unmanaged<MacBooster>.fromOpaque(handle).takeUnretainedValue()
}

private func decodeConfig(_ paramsJSON: UnsafePointer<CChar>?) throws -> CConfig {
    guard let paramsJSON else { return CConfig() }
    return try JSONDecoder().decode(CConfig.self, from: Data(String(cString: paramsJSON).utf8))
}

/// A booster from the config, with custom callbacks and query groups set.
private func makeBooster(_ cfg: CConfig, _ gradFn: MacBoostGradFn?,
                         _ metricFn: MacBoostMetricFn?) throws -> MacBooster {
    let b = try MacBooster(params: makeParams(cfg))
    if let proj = cfg.projection { try b.setProjection(proj) }
    if let gradFn {
        b.customObjective = { preds, n, g, h in
            guard gradFn(preds, Int64(n), g, h) == 0 else {
                throw MacBoostError.invalidInput("custom objective raised an error")
            }
        }
    }
    if let metricFn {
        b.customMetric = (cfg.custom_metric_name ?? "custom", { preds, n in
            var v = 0.0
            guard metricFn(preds, Int64(n), &v) == 0 else {
                throw MacBoostError.invalidInput("custom metric raised an error")
            }
            return Float(v)
        })
    }
    b.queryGroups = cfg.group
    b.queryGroupWeights = cfg.group_weights
    return b
}

@_cdecl("macboost_train")
public func macboost_train(
    _ paramsJSON: UnsafePointer<CChar>?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64,
    _ rowMajor: Int32,
    _ y: UnsafePointer<Float>?,
    _ w: UnsafePointer<Float>?,
    _ xValid: UnsafePointer<Float>?, _ validRows: Int64, _ yValid: UnsafePointer<Float>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    macboost_train_ex(paramsJSON, x, rows, cols, rowMajor, y, w, xValid, validRows, yValid,
                      nil, nil, err)
}

/// Custom objective: (raw scores, rows, grad out, hess out) -> 0 on success.
public typealias MacBoostGradFn = @convention(c) (
    UnsafePointer<Float>?, Int64, UnsafeMutablePointer<Float>?, UnsafeMutablePointer<Float>?
) -> Int32
/// Custom metric: (raw scores, rows, value out) -> 0 on success. Lower is better;
/// its name comes from the config key "custom_metric_name".
public typealias MacBoostMetricFn = @convention(c) (
    UnsafePointer<Float>?, Int64, UnsafeMutablePointer<Double>?
) -> Int32

/// macboost_train plus optional custom objective / metric callbacks. A
/// callback returning nonzero aborts training with an error; the binding
/// keeps the original exception and re-raises it.
@_cdecl("macboost_train_ex")
public func macboost_train_ex(
    _ paramsJSON: UnsafePointer<CChar>?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64,
    _ rowMajor: Int32,
    _ y: UnsafePointer<Float>?,
    _ w: UnsafePointer<Float>?,
    _ xValid: UnsafePointer<Float>?, _ validRows: Int64, _ yValid: UnsafePointer<Float>?,
    _ gradFn: MacBoostGradFn?, _ metricFn: MacBoostMetricFn?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let x, let y, rows > 0, cols > 0 else {
            throw MacBoostError.internalError("null or empty training data")
        }
        let cfg = try decodeConfig(paramsJSON)
        let b = try makeBooster(cfg, gradFn, metricFn)
        // Multi-target labels arrive target-major: rows x num_target values.
        let nT = ["multiclass", "softmax"].contains(cfg.objective ?? "") ? 1 : (cfg.num_target ?? 1)
        let Y = Array(UnsafeBufferPointer(start: y, count: Int(rows) * nT))
        var evalSet: EvalSet?
        if let xValid, let yValid, validRows > 0 {
            evalSet = EvalSet(
                featureMajor: Array(UnsafeBufferPointer(start: xValid,
                                                        count: Int(validRows * cols))),
                rows: Int(validRows),
                labels: Array(UnsafeBufferPointer(start: yValid, count: Int(validRows) * nT)))
            evalSet?.groups = cfg.valid_group
            evalSet?.groupWeights = cfg.valid_group_weights
            evalSet?.segments = cfg.valid_segments
        }
        let verbose = cfg.verbose ?? false
        let weights = w.map { Array(UnsafeBufferPointer(start: $0, count: Int(rows))) }
        let initModel = try cfg.init_model.map {
            try MacBooster.load(from: URL(fileURLWithPath: $0))
        }
        // Borrowed view: the caller's matrix is read in place (one copy
        // into GPU-shared memory inside fit, nothing else). Warm starts
        // need feature-major, which the binding guarantees.
        let view = MatrixView(base: x, rows: Int(rows), cols: Int(cols),
                              rowMajor: rowMajor != 0)
        try b.fit(view: view, labels: Y,
                  weights: weights, valid: evalSet,
                  earlyStoppingRounds: cfg.early_stopping_rounds ?? 0,
                  evalEvery: cfg.eval_every ?? 0,
                  initModel: initModel,
                  progress: verbose ? { print($0) } : nil)
        return Unmanaged.passRetained(b).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

// MARK: - Binned datasets (fork): bin once, train many

private func binned(_ h: UnsafeMutableRawPointer) -> BinnedMatrix {
    Unmanaged<BinnedMatrix>.fromOpaque(h).takeUnretainedValue()
}

/// Bin a matrix once. dtype 0 = float32, 1 = uint8 codes, 2 = int8 codes.
/// Config keys: num_bins, categorical_features, bin_mode, missing_code
/// (integer codes). `reference` (nullable) imposes another dataset's binning.
@_cdecl("macboost_dataset_create")
public func macboost_dataset_create(
    _ paramsJSON: UnsafePointer<CChar>?, _ x: UnsafeRawPointer?, _ rows: Int64, _ cols: Int64,
    _ rowMajor: Int32, _ dtype: Int32, _ reference: UnsafeMutableRawPointer?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    macboost_dataset_create_rows(paramsJSON, x, rows, cols, rowMajor, dtype, reference, nil, 0, err)
}

/// macboost_dataset_create with the edges computed from `edgeRows` only
/// (nullable: every row); every row is binned with them.
@_cdecl("macboost_dataset_create_rows")
public func macboost_dataset_create_rows(
    _ paramsJSON: UnsafePointer<CChar>?, _ x: UnsafeRawPointer?, _ rows: Int64, _ cols: Int64,
    _ rowMajor: Int32, _ dtype: Int32, _ reference: UnsafeMutableRawPointer?,
    _ edgeRows: UnsafePointer<Int64>?, _ nEdgeRows: Int64,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let x, rows > 0, cols > 0 else { throw MacBoostError.invalidInput("empty matrix") }
        let cfg = try decodeConfig(paramsJSON)
        let b = try MacBooster(params: makeParams(cfg))
        let ref = reference.map { binned($0) }
        let from = edgeRows.map { p in (0..<Int(nEdgeRows)).map { Int(p[$0]) } }
        let m: BinnedMatrix
        if dtype == 0 {
            m = try b.makeBinned(view: MatrixView(base: x.assumingMemoryBound(to: Float.self),
                                                  rows: Int(rows), cols: Int(cols),
                                                  rowMajor: rowMajor != 0),
                                 mode: b.params.binMode, reference: ref, edgeRows: from)
        } else {
            m = try b.makeBinned(codes: x, signed: dtype == 2, rows: Int(rows), cols: Int(cols),
                                 rowMajor: rowMajor != 0, missingCode: cfg.missing_code,
                                 reference: ref, edgeRows: from)
        }
        return Unmanaged.passRetained(m).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// A dataset with no rows that carries a binning: `cols` rows of `numEdges`
/// ascending upper edges (num_bins = numEdges + 2) and the config's
/// categorical_features. Pass it as `reference` to bin data with these edges.
@_cdecl("macboost_dataset_from_edges")
public func macboost_dataset_from_edges(
    _ paramsJSON: UnsafePointer<CChar>?, _ edges: UnsafePointer<Float>?, _ cols: Int64,
    _ numEdges: Int64, _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let edges, cols > 0, numEdges > 0 else { throw MacBoostError.invalidInput("empty edges") }
        let b = try MacBooster(params: makeParams(try decodeConfig(paramsJSON)))
        let m = try b.binning(edges: Array(UnsafeBufferPointer(start: edges, count: Int(cols * numEdges))),
                              cols: Int(cols))
        return Unmanaged.passRetained(m).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// The dataset's upper bin edges: cols rows of num_bins - 2 values.
@_cdecl("macboost_dataset_edges")
public func macboost_dataset_edges(_ h: UnsafeMutableRawPointer?, _ out: UnsafeMutablePointer<Float>?) {
    guard let h, let out else { return }
    let e = binned(h).edges
    e.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: e.count) }
}

/// The lanes the dataset is stored in, which a fit's histograms read: 0 = 8-bit,
/// 1 = 4-bit, 2 = mixed. `fourBit` (cols bytes) gets 1 for each column stored at 4 bits.
@_cdecl("macboost_dataset_lanes")
public func macboost_dataset_lanes(_ h: UnsafeMutableRawPointer?,
                                   _ fourBit: UnsafeMutablePointer<UInt8>?) -> Int32 {
    guard let h else { return 0 }
    let (lanes, four) = binned(h).histLanes
    if let fourBit { for (f, v) in four.enumerated() { fourBit[f] = v ? 1 : 0 } }
    return Int32(lanes.rawValue)
}

@_cdecl("macboost_dataset_free")
public func macboost_dataset_free(_ h: UnsafeMutableRawPointer?) {
    if let h { Unmanaged<BinnedMatrix>.fromOpaque(h).release() }
}

/// [rows, cols, num_bins] of a dataset.
@_cdecl("macboost_dataset_shape")
public func macboost_dataset_shape(_ h: UnsafeMutableRawPointer?, _ out: UnsafeMutablePointer<Int64>?) {
    guard let h, let out else { return }
    let m = binned(h)
    out[0] = Int64(m.rows); out[1] = Int64(m.cols); out[2] = Int64(m.numBins)
}

@_cdecl("macboost_dataset_shares_binning")
public func macboost_dataset_shares_binning(_ a: UnsafeMutableRawPointer?,
                                            _ b: UnsafeMutableRawPointer?) -> Int32 {
    guard let a, let b else { return 0 }
    return binned(a).sharesBinning(with: binned(b)) ? 1 : 0
}

@_cdecl("macboost_dataset_subset")
public func macboost_dataset_subset(
    _ h: UnsafeMutableRawPointer?, _ idx: UnsafePointer<Int64>?, _ n: Int64,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let h, let idx, n > 0 else { throw MacBoostError.invalidInput("empty subset") }
        let m = binned(h)
        let b = try MacBooster(params: BoosterParams())
        let sub = try b.subset(m, rows: (0..<Int(n)).map { Int(idx[$0]) })
        return Unmanaged.passRetained(sub).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// Rows `rowIdx` and columns `colIdx` of a dataset (a null pointer: all of
/// them), without re-binning.
@_cdecl("macboost_dataset_take")
public func macboost_dataset_take(
    _ h: UnsafeMutableRawPointer?, _ rowIdx: UnsafePointer<Int64>?, _ nRows: Int64,
    _ colIdx: UnsafePointer<Int64>?, _ nCols: Int64,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let h else { throw MacBoostError.invalidInput("null dataset") }
        let b = try MacBooster(params: BoosterParams())
        let sub = try b.subset(binned(h),
                               rows: rowIdx.map { p in (0..<Int(nRows)).map { Int(p[$0]) } },
                               cols: colIdx.map { p in (0..<Int(nCols)).map { Int(p[$0]) } })
        return Unmanaged.passRetained(sub).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// Every column of `a`, then every column of `b` (same rows), without
/// re-binning; `a`'s memory is shared where its bin count is kept.
@_cdecl("macboost_dataset_hstack")
public func macboost_dataset_hstack(
    _ a: UnsafeMutableRawPointer?, _ b: UnsafeMutableRawPointer?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let a, let b else { throw MacBoostError.invalidInput("null dataset") }
        let m = try MacBooster(params: BoosterParams()).hstack(binned(a), binned(b))
        return Unmanaged.passRetained(m).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// [bytes of the binned matrix, leading bytes shared with the dataset it was
/// built from, the bin count asked for] of a dataset.
@_cdecl("macboost_dataset_memory")
public func macboost_dataset_memory(_ h: UnsafeMutableRawPointer?, _ out: UnsafeMutablePointer<Int64>?) {
    guard let h, let out else { return }
    let m = binned(h)
    out[0] = Int64(m.byteCount); out[1] = Int64(m.sharedBytes); out[2] = Int64(m.requestedBins)
}

/// Train on a dataset. The validation set (optional) is either a dataset
/// built with reference = the training one (validDs) or raw float32
/// feature-major rows (xValid), with labels yValid.
@_cdecl("macboost_train_binned")
public func macboost_train_binned(
    _ paramsJSON: UnsafePointer<CChar>?, _ ds: UnsafeMutableRawPointer?,
    _ y: UnsafePointer<Float>?, _ w: UnsafePointer<Float>?,
    _ validDs: UnsafeMutableRawPointer?,
    _ xValid: UnsafePointer<Float>?, _ validRows: Int64, _ yValid: UnsafePointer<Float>?,
    _ gradFn: MacBoostGradFn?, _ metricFn: MacBoostMetricFn?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    do {
        guard let ds, let y else { throw MacBoostError.invalidInput("null dataset or labels") }
        let m = binned(ds)
        let cfg = try decodeConfig(paramsJSON)
        let b = try makeBooster(cfg, gradFn, metricFn)
        let nT = ["multiclass", "softmax"].contains(cfg.objective ?? "") ? 1 : (cfg.num_target ?? 1)
        let rows = m.rows
        let Y = Array(UnsafeBufferPointer(start: y, count: rows * nT))
        let weights = w.map { Array(UnsafeBufferPointer(start: $0, count: rows)) }
        var evalSet: EvalSet?
        let vb = validDs.map { binned($0) }
        if let yValid, validRows > 0 {
            let xv = xValid.map { Array(UnsafeBufferPointer(start: $0, count: Int(validRows) * m.cols)) } ?? []
            evalSet = EvalSet(featureMajor: xv, rows: Int(validRows),
                              labels: Array(UnsafeBufferPointer(start: yValid, count: Int(validRows) * nT)))
            evalSet?.groups = cfg.valid_group
            evalSet?.groupWeights = cfg.valid_group_weights
            evalSet?.segments = cfg.valid_segments
        }
        let verbose = cfg.verbose ?? false
        let initModel = try cfg.init_model.map {
            try MacBooster.load(from: URL(fileURLWithPath: $0))
        }
        try b.fit(binned: m, labels: Y, weights: weights, valid: evalSet, validBinned: vb,
                  earlyStoppingRounds: cfg.early_stopping_rounds ?? 0,
                  evalEvery: cfg.eval_every ?? 0, initModel: initModel,
                  progress: verbose ? { print($0) } : nil)
        return Unmanaged.passRetained(b).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

@_cdecl("macboost_select_features")
public func macboost_select_features(
    _ paramsJSON: UnsafePointer<CChar>?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64,
    _ y: UnsafePointer<Float>?,
    _ w: UnsafePointer<Float>?,
    _ rounds: Int32, _ trees: Int32, _ alpha: Float, _ seed: Int64,
    _ outHits: UnsafeMutablePointer<Int32>?,      // cols entries
    _ outDecision: UnsafeMutablePointer<Int32>?,  // 2 confirmed / 1 tentative / 0 rejected
    _ outGainRatio: UnsafeMutablePointer<Float>?, // cols entries
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    do {
        guard let x, let y, rows > 0, cols > 0,
              let outHits, let outDecision, let outGainRatio else {
            throw MacBoostError.internalError("null or empty selection input")
        }
        var cfg = CConfig()
        if let paramsJSON {
            let data = Data(String(cString: paramsJSON).utf8)
            cfg = try JSONDecoder().decode(CConfig.self, from: data)
        }
        let verbose = cfg.verbose ?? false
        let b = try MacBooster(params: makeParams(cfg))
        if let proj = cfg.projection { try b.setProjection(proj) }
        let X = Array(UnsafeBufferPointer(start: x, count: Int(rows * cols)))
        let Y = Array(UnsafeBufferPointer(start: y, count: Int(rows)))
        let weights = w.map { Array(UnsafeBufferPointer(start: $0, count: Int(rows))) }
        let result = try b.selectFeatures(
            featureMajor: X, rows: Int(rows), cols: Int(cols), labels: Y,
            weights: weights, rounds: Int(rounds),
            trees: trees > 0 ? Int(trees) : nil, alpha: Double(alpha),
            seed: UInt64(bitPattern: seed),
            progress: verbose ? { print($0) } : nil)
        for f in 0..<result.hits.count {
            outHits[f] = Int32(result.hits[f])
            outDecision[f] = 1
            outGainRatio[f] = result.gainRatio[f]
        }
        for f in result.confirmed { outDecision[f] = 2 }
        for f in result.rejected { outDecision[f] = 0 }
        return 0
    } catch {
        setError(err, String(describing: error))
        return 1
    }
}

@_cdecl("macboost_predict")
public func macboost_predict(
    _ handle: UnsafeMutableRawPointer?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64,
    _ out: UnsafeMutablePointer<Float>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle, let x, let out else { setError(err, "null argument"); return -1 }
    let b = booster(handle)
    guard Int(cols) == b.inputWidth else {
        setError(err, "model expects \(b.inputWidth) features, got \(cols)")
        return -1
    }
    let X = Array(UnsafeBufferPointer(start: x, count: Int(rows * cols)))
    let preds = b.predict(featureMajor: X, rows: Int(rows), cols: Int(cols))
    preds.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: $0.count) }
    return 0
}

/// Like macboost_predict, using only the first `numTrees` trees (rounds ×
/// classes for multiclass); numTrees < 0 means all.
@_cdecl("macboost_predict_n")
public func macboost_predict_n(
    _ handle: UnsafeMutableRawPointer?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64, _ numTrees: Int64,
    _ out: UnsafeMutablePointer<Float>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle, let x, let out else { setError(err, "null argument"); return -1 }
    let b = booster(handle)
    guard Int(cols) == b.inputWidth else {
        setError(err, "model expects \(b.inputWidth) features, got \(cols)")
        return -1
    }
    let X = Array(UnsafeBufferPointer(start: x, count: Int(rows * cols)))
    let preds = b.predict(featureMajor: X, rows: Int(rows), cols: Int(cols),
                          numTrees: numTrees < 0 ? nil : Int(numTrees))
    preds.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: $0.count) }
    return 0
}

/// Leaf heap index per (row, tree), row-major into out (rows x trees used).
/// numTrees < 0 = all. Returns the number of trees used, or -1 on error.
@_cdecl("macboost_predict_leaf")
public func macboost_predict_leaf(
    _ handle: UnsafeMutableRawPointer?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64, _ numTrees: Int64,
    _ out: UnsafeMutablePointer<Int32>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int64 {
    guard let handle, let x, let out else { setError(err, "null argument"); return -1 }
    let b = booster(handle)
    guard Int(cols) == b.inputWidth else {
        setError(err, "model expects \(b.inputWidth) features, got \(cols)")
        return -1
    }
    let X = Array(UnsafeBufferPointer(start: x, count: Int(rows * cols)))
    let T = numTrees < 0 ? b.trees.count : min(Int(numTrees), b.trees.count)
    let leaves = b.predictLeaves(featureMajor: X, rows: Int(rows), cols: Int(cols), numTrees: T)
    leaves.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: $0.count) }
    return Int64(T)
}

/// Validation metric after every boosting round of the last fit (before
/// early-stopping truncation). Writes up to `cap` values; returns the count.
@_cdecl("macboost_eval_history")
public func macboost_eval_history(_ handle: UnsafeMutableRawPointer?,
                                  _ out: UnsafeMutablePointer<Float>?, _ cap: Int64) -> Int64 {
    guard let handle else { return -1 }
    let h = booster(handle).evalHistory
    if let out { for i in 0..<min(h.count, Int(cap)) { out[i] = h[i] } }
    return Int64(h.count)
}

/// Name of the validation metric (e.g. "rmse"). Caller frees with macboost_free_string.
@_cdecl("macboost_eval_metric")
public func macboost_eval_metric(_ handle: UnsafeMutableRawPointer?) -> UnsafeMutablePointer<CChar>? {
    guard let handle else { return nil }
    return strdup(booster(handle).evalMetricName)
}

@_cdecl("macboost_num_classes")
public func macboost_num_classes(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Int64(booster(handle).trainedNumClasses)
}

/// type: 0 = gain, 1 = split. `out` must hold num_features floats.
@_cdecl("macboost_feature_importance")
public func macboost_feature_importance(
    _ handle: UnsafeMutableRawPointer?, _ type: Int32,
    _ out: UnsafeMutablePointer<Float>?
) -> Int32 {
    guard let handle, let out else { return -1 }
    let imp = booster(handle).featureImportance(type: type == 1 ? .split : .gain)
    imp.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: $0.count) }
    return 0
}

/// SHAP contributions; `out` must hold rows * (cols + 1) * num_classes floats.
@_cdecl("macboost_predict_contrib")
public func macboost_predict_contrib(
    _ handle: UnsafeMutableRawPointer?,
    _ x: UnsafePointer<Float>?, _ rows: Int64, _ cols: Int64,
    _ out: UnsafeMutablePointer<Float>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle, let x, let out else { setError(err, "null argument"); return -1 }
    let b = booster(handle)
    guard Int(cols) == b.inputWidth else {
        setError(err, "model expects \(b.inputWidth) features, got \(cols)")
        return -1
    }
    let X = Array(UnsafeBufferPointer(start: x, count: Int(rows * cols)))
    let c = b.predictContributions(featureMajor: X, rows: Int(rows), cols: Int(cols))
    c.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: $0.count) }
    return 0
}

@_cdecl("macboost_save")
public func macboost_save(
    _ handle: UnsafeMutableRawPointer?, _ path: UnsafePointer<CChar>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle, let path else { setError(err, "null argument"); return -1 }
    do {
        try booster(handle).save(to: URL(fileURLWithPath: String(cString: path)))
        return 0
    } catch {
        setError(err, "\(error)")
        return -1
    }
}

@_cdecl("macboost_load")
public func macboost_load(
    _ path: UnsafePointer<CChar>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    guard let path else { setError(err, "null path"); return nil }
    do {
        let b = try MacBooster.load(from: URL(fileURLWithPath: String(cString: path)))
        return Unmanaged.passRetained(b).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

/// The model as a NUL-terminated JSON string (caller frees with macboost_free_string).
@_cdecl("macboost_serialize")
public func macboost_serialize(
    _ handle: UnsafeMutableRawPointer?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutablePointer<CChar>? {
    guard let handle else { setError(err, "null handle"); return nil }
    do {
        let json = String(decoding: try booster(handle).serialized(), as: UTF8.self)
        return strdup(json)
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

@_cdecl("macboost_deserialize")
public func macboost_deserialize(
    _ json: UnsafePointer<CChar>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    guard let json else { setError(err, "null json"); return nil }
    do {
        let b = try MacBooster.deserialize(Data(String(cString: json).utf8))
        return Unmanaged.passRetained(b).toOpaque()
    } catch {
        setError(err, "\(error)")
        return nil
    }
}

@_cdecl("macboost_fold")
public func macboost_fold(
    _ handle: UnsafeMutableRawPointer?, _ scale: Float,
    _ offset: UnsafePointer<Float>?, _ count: Int64,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle, let offset, count > 0 else { setError(err, "null argument"); return -1 }
    do {
        try booster(handle).fold(scale: scale,
                                 offset: Array(UnsafeBufferPointer(start: offset, count: Int(count))))
        return 0
    } catch {
        setError(err, "\(error)")
        return -1
    }
}

/// Writes the composed calibration (scale, offsets) and returns the number of
/// folds applied; 0 means uncalibrated and nothing is written.
@_cdecl("macboost_calibration")
public func macboost_calibration(
    _ handle: UnsafeMutableRawPointer?, _ scale: UnsafeMutablePointer<Float>?,
    _ offset: UnsafeMutablePointer<Float>?, _ capacity: Int64
) -> Int64 {
    guard let handle, let scale, let offset, let c = booster(handle).calibration else { return 0 }
    guard c.offset.count <= Int(capacity) else { return -1 }
    scale.pointee = c.scale
    for (i, v) in c.offset.enumerated() { offset[i] = v }
    return Int64(c.folds)
}

@_cdecl("macboost_input_width")
public func macboost_input_width(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Int64(booster(handle).inputWidth)
}

/// Attach an InputProjection given as JSON (null/empty clears it).
@_cdecl("macboost_set_projection")
public func macboost_set_projection(
    _ handle: UnsafeMutableRawPointer?, _ json: UnsafePointer<CChar>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle else { setError(err, "null argument"); return -1 }
    do {
        var proj: InputProjection?
        if let json, json.pointee != 0 {
            proj = try JSONDecoder().decode(InputProjection.self,
                                            from: Data(String(cString: json).utf8))
        }
        try booster(handle).setProjection(proj)
        return 0
    } catch {
        setError(err, "\(error)")
        return -1
    }
}

/// The projection as JSON (caller frees with macboost_free_string), or null.
@_cdecl("macboost_projection")
public func macboost_projection(_ handle: UnsafeMutableRawPointer?) -> UnsafeMutablePointer<CChar>? {
    guard let handle, let proj = booster(handle).projection,
          let data = try? JSONEncoder().encode(proj),
          let str = String(data: data, encoding: .utf8) else { return nil }
    return strdup(str)
}

@_cdecl("macboost_num_trees")
public func macboost_num_trees(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Int64(booster(handle).trees.count)
}

@_cdecl("macboost_num_features")
public func macboost_num_features(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Int64(booster(handle).numFeatures)
}

@_cdecl("macboost_best_iteration")
public func macboost_best_iteration(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Int64(booster(handle).bestIteration ?? 0)
}

/// Newline-joined data-quality warnings from the last fit, or NULL if none.
/// Caller frees with macboost_free_string.
@_cdecl("macboost_warnings")
public func macboost_warnings(_ handle: UnsafeMutableRawPointer?) -> UnsafeMutablePointer<CChar>? {
    guard let handle else { return nil }
    let w = booster(handle).fitWarnings
    return w.isEmpty ? nil : strdup(w.joined(separator: "\n"))
}

@_cdecl("macboost_free")
public func macboost_free(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    Unmanaged<MacBooster>.fromOpaque(handle).release()
}

@_cdecl("macboost_free_string")
public func macboost_free_string(_ s: UnsafeMutablePointer<CChar>?) {
    free(s)
}
