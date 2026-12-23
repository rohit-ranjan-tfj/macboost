import Foundation
import Metal
import Accelerate

public enum Objective: UInt32 {
    case regression = 0       // squared error (l2)
    case binaryLogistic = 1
    case mae = 2              // absolute error (l1)
    case huber = 3            // huber loss, delta = alpha
    case quantile = 4         // pinball loss at quantile alpha
    case poisson = 5          // poisson deviance, log link
    case tweedie = 6          // tweedie deviance, log link, power in (1,2)
    case multiclass = 7       // softmax; set numClasses
    // Learning to rank (fork), XGBoost LambdaMART; set MacBooster.queryGroups.
    case rankPairwise = 8
    case rankNDCG = 9
    case rankMAP = 10

    var usesLogLink: Bool { self == .poisson || self == .tweedie }
    var isRanking: Bool { self == .rankPairwise || self == .rankNDCG || self == .rankMAP }
}

public struct BoosterParams {
    public var numTrees = 100
    public var maxDepth = 6            // splits happen at depths 0..maxDepth-1
    public var learningRate: Float = 0.1
    public var lambda: Float = 1.0     // L2 regularisation on leaf values
    public var minChildHess: Float = 1.0
    public var minSplitGain: Float = 0.0
    public var numBins = 256           // includes 1 reserved missing bin; <= 256
    public var objective = Objective.regression
    public var categoricalFeatures: Set<Int> = []   // column indices; values 0..<numBins-1
    public var catSmooth: Float = 10   // denominator smoothing in category ordering
    /// Categorical split regularisers, LightGBM's defaults. Without them a
    /// high-cardinality categorical fits noise at deep nodes (sorting ~k
    /// categories by gradient mean has ~k degrees of freedom) and starves
    /// real numeric features of splits.
    public var catL2: Float = 10            // extra L2 in categorical split gain
    public var minDataPerGroup: Int = 100   // categories with fewer rows route right
    public var maxCatThreshold: Int = 32    // max categories on the left side
    /// GOSS (gradient-based one-side sampling): train each tree on the
    /// top `gossTopRate` fraction of samples by |gradient| plus a uniform
    /// `gossOtherRate` sample of the rest (gradients amplified by
    /// (1-a)/b), like LightGBM's data_sample_strategy=goss.
    public var goss = false
    /// DART (fork, XGBoost booster="dart"): each round drops a random subset
    /// of the earlier trees while computing gradients, then rescales
    /// (normalize_type "tree": dropped x k/(k+lr), new 1/(k+lr); "forest":
    /// both 1/(1+lr); lr = learningRate, k = trees dropped). Weights are baked
    /// into the stored leaves, so the saved model is a plain ensemble.
    /// (The C API also turns it on for rateDrop > 0 or oneDrop, as XGBoost
    /// 3.4's tree booster does.)
    public var dart = false
    /// How raw float input is binned (fork): quantile (default) or levels.
    public var binMode: BinMode = .quantile
    public var rateDrop: Float = 0
    public var skipDrop: Float = 0
    public var oneDrop = false
    /// sample_type "weighted": drop probability proportional to tree weight.
    public var dartWeightedSampling = false
    /// normalize_type "forest" instead of "tree".
    public var dartNormalizeForest = false
    public var gossTopRate: Float = 0.2
    public var gossOtherRate: Float = 0.1
    /// Huber delta / quantile level (LightGBM's shared `alpha`).
    public var alpha: Float = 0.9
    /// Tweedie variance power, in (1, 2).
    public var tweedieVariancePower: Float = 1.5
    /// Multiplier on positive-class gradients for binaryLogistic.
    public var scalePosWeight: Float = 1.0
    /// Uniform per-tree row sampling fraction (bagging). 1 = off.
    public var subsample: Float = 1.0
    /// Per-tree feature sampling fraction (colsample_bytree). 1 = off.
    public var featureFraction: Float = 1.0
    /// XGBoost colsample_bylevel: each depth draws this fraction (exact
    /// count, at least 1) of the tree's sampled features.
    public var colsampleByLevel: Float = 1.0
    /// XGBoost colsample_bynode: each node draws this fraction of its
    /// level's features. Fractions compose multiplicatively.
    public var colsampleByNode: Float = 1.0
    /// Per-feature monotone constraints (+1 increasing, -1 decreasing, 0
    /// none), LightGBM's basic enforcement mode. Count must equal cols.
    public var monotoneConstraints: [Int]?
    /// Ranking (XGBoost names): pairs start in the top `rankTopK` positions
    /// (lambdarank_num_pair_per_sample, "topk" method), gain 2^rel - 1
    /// (ndcg_exp_gain), delta / (|score diff| + 0.01)
    /// (lambdarank_score_normalization), log2(1 + S) / S group scaling
    /// (lambdarank_normalization).
    public var rankTopK = 32
    public var ndcgExpGain = true
    public var rankScoreNormalization = true
    public var rankNormalization = true
    /// Truncation of the ndcg / map metric (XGBoost "ndcg@k"); nil = rankTopK.
    public var metricTopK: Int?
    /// XGBoost interaction_constraints: groups of feature indices allowed
    /// to interact. A split's path may only use features sharing one group;
    /// a feature in no group can only interact with itself. At most 64
    /// groups.
    public var interactionConstraints: [[Int]]?
    /// Validation metric; .auto picks the objective's default.
    public var metric: EvalMetric = .auto
    /// Number of classes for the multiclass objective (labels 0..<K).
    public var numClasses: Int = 1
    /// Multi-target (fork, XGBoost multi_strategy="one_output_per_tree"):
    /// numTargets > 1 grows one tree per target per round, each on the
    /// objective's gradients for its target; labels are target-major
    /// (target k at k * rows ..< (k+1) * rows). Base score per target.
    public var numTargets: Int = 1
    /// LightGBM-style leaf-wise (best-first) growth: grow each tree by
    /// repeatedly splitting the open leaf with the highest gain until this
    /// many leaves exist (or no split clears minSplitGain). nil keeps
    /// level-wise growth. Trees stay heap-embedded, so maxDepth caps the
    /// deepest path and numLeaves must be <= 2^maxDepth.
    public var numLeaves: Int?
    /// When set, splits only consider these feature indices (the model
    /// still accepts full-width X at predict time). Set automatically by
    /// feature selection; composes with featureFraction sampling.
    public var allowedFeatures: Set<Int>?
    /// Seed for row/column sampling and GOSS (XGBoost `random_state`). 0
    /// reproduces the unseeded behaviour exactly; other values draw
    /// different, but still deterministic, samples.
    public var seed: UInt64 = 0
    /// L1 regularisation on leaf weights (XGBoost `reg_alpha`).
    public var regAlpha: Float = 0
    /// Cap on each leaf's |weight| before the learning rate (XGBoost
    /// `max_delta_step`); 0 = no cap.
    public var maxDeltaStep: Float = 0
    public init() {}
}

public enum EvalMetric: String, CaseIterable {
    case auto, rmse, mae, logloss, auc, pinball, poisson, tweedie
    case multiLogloss = "multi_logloss"
    case ndcg, map
    /// Pearson / Spearman correlation of predictions and labels (fork); with
    /// eval segments, the mean over segments.
    case corr, spearman
}

/// Read-only strided view over a caller-owned float matrix:
/// value(i, f) = base[i * rowStride + f * colStride]. The pointer must
/// stay valid for the duration of the call it is passed to.
public struct MatrixView {
    public let base: UnsafePointer<Float>
    public let rows: Int
    public let cols: Int
    public let rowStride: Int
    public let colStride: Int

    public init(base: UnsafePointer<Float>, rows: Int, cols: Int, rowMajor: Bool) {
        self.base = base
        self.rows = rows
        self.cols = cols
        self.rowStride = rowMajor ? cols : 1
        self.colStride = rowMajor ? 1 : rows
    }

    @inline(__always) func value(_ i: Int, _ f: Int) -> Float {
        base[i * rowStride + f * colStride]
    }
    var isFeatureMajor: Bool { colStride == rows }
}

public struct EvalSet {
    public let featureMajor: [Float]
    public let rows: Int
    public let labels: [Float]
    /// Ranking: query group sizes (contiguous rows) and optional per-group weights.
    public var groups: [Int]?
    public var groupWeights: [Float]?
    /// Per-row group ids (segments) for per-group metrics (corr, spearman).
    public var segments: [Int32]?
    /// Already-binned rows (fork: MacBooster.fit(binned:validBinned:)); then
    /// featureMajor is unused.
    var binned: MTLBuffer?
    public init(featureMajor: [Float], rows: Int, labels: [Float]) {
        self.featureMajor = featureMajor
        self.rows = rows
        self.labels = labels
    }
}

public struct FitTimings {
    public var binning = 0.0          // edge computation + GPU bin (train + valid)
    public var gpuLevels = 0.0        // scatter + histograms + split search
    public var cpuDecide = 0.0        // host-side split decisions
    public var finalize = 0.0         // partition + prediction/valid updates
    public var total = 0.0
}

/// Affine calibration folded into the model: margin' = scale·margin + offset[k].
/// Composed across repeated folds, so it always maps raw training margins
/// to the current ones.
public struct Calibration: Codable, Equatable {
    public var scale: Float
    public var offset: [Float]
    public var folds: Int
}

/// A trained tree in implicit-heap layout. feature[n] < 0 marks a leaf.
/// flags bit0: missing values go left; bit1: categorical split (membership
/// of the sample's bin in catMask decides left). catMask holds 8 UInt32
/// words per node (256-bin bitset); empty when the model has no
/// categorical features.
public struct Tree: Codable {
    public var feature: [Int32]
    public var threshold: [Float]     // numeric splits: go left if x <= t
    public var leaf: [Float]          // learning rate already applied
    public var flags: [UInt8]
    public var catMask: [UInt32]
    public var gain: [Float]          // split gain per node (0 at leaves)
    public var cover: [Float]         // training sample count per node

    public init(feature: [Int32], threshold: [Float], leaf: [Float],
                flags: [UInt8], catMask: [UInt32],
                gain: [Float] = [], cover: [Float] = []) {
        self.feature = feature; self.threshold = threshold; self.leaf = leaf
        self.flags = flags; self.catMask = catMask
        self.gain = gain; self.cover = cover
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        feature = try c.decode([Int32].self, forKey: .feature)
        threshold = try c.decode([Float].self, forKey: .threshold)
        leaf = try c.decode([Float].self, forKey: .leaf)
        flags = try c.decode([UInt8].self, forKey: .flags)
        catMask = try c.decode([UInt32].self, forKey: .catMask)
        gain = try c.decodeIfPresent([Float].self, forKey: .gain) ?? []
        cover = try c.decodeIfPresent([Float].self, forKey: .cover) ?? []
    }
}

let flagDefaultLeft: UInt32 = 1
let flagCategorical: UInt32 = 2

// Param structs mirroring the MSL structs (all 4-byte fields, no padding).
struct BinParams {
    var numSamples: UInt32; var numFeatures: UInt32; var numBins: UInt32
    var rowStride: UInt32; var colStride: UInt32
    var useRows: UInt32 = 0
    var row0: UInt32 = 0; var feat0: UInt32 = 0
}
private struct RankParams {
    var numSamples: UInt32; var numGroups: UInt32; var topK: UInt32; var kind: UInt32
    var expGain: UInt32; var scoreNorm: UInt32; var normalization: UInt32
}

private struct GradParams {
    var numSamples: UInt32; var objective: UInt32
    var alpha: Float; var aux: Float; var hasWeights: UInt32
    var offset: UInt32 = 0
}
private struct RouteParams {
    var levelStart: UInt32; var numLevel: UInt32; var numSamples: UInt32
    var numBins: UInt32; var terminal: UInt32; var apply: UInt32; var predOffset: UInt32
}
private struct GradMCParams {
    var numSamples: UInt32; var numClasses: UInt32; var classIndex: UInt32; var hasWeights: UInt32
}
private struct GossParams {
    var numSamples: UInt32; var treeSeed: UInt32; var otherProb: Float; var weight: Float
}
private struct GossFinalizeParams { var samplesPerGroup: UInt32; var numTiles: UInt32 }
private struct QuantParams { var numSamples: UInt32; var precise: UInt32 }
private struct HistParams {
    var numSamples: UInt32; var numFeatures: UInt32; var numBins: UInt32
    var numNodes: UInt32; var samplesPerGroup: UInt32
    var wideStart: UInt32
}
private struct FinParams {
    var numFeatures: UInt32; var numBins: UInt32; var numNodes: UInt32; var samplesPerGroup: UInt32
    var precise: UInt32; var numLive: UInt32
}
private struct CompactParams {
    var numSamples: UInt32; var numFeatures: UInt32; var numBins: UInt32; var wideStart: UInt32
}
private struct SubParams { var sliceLen: UInt32; var featStride: UInt32; var numLive: UInt32 }
private struct InitParams { var rows: UInt32; var samplesPerGroup: UInt32; var numTiles: UInt32 }
private struct DecideParams {
    var levelStart: UInt32; var numLevel: UInt32; var numFeatures: UInt32; var numBins: UInt32
    var numTiles: UInt32; var samplesPerGroup: UInt32; var isLastLevel: UInt32
    var lambda: Float; var learningRate: Float; var minSplitGain: Float; var catSmooth: Float
    var minDataPerGroup: Float; var alpha: Float; var maxDelta: Float
}
private struct FinalParams {
    var lastStart: UInt32; var numLast: UInt32; var lambda: Float; var learningRate: Float
    var alpha: Float; var maxDelta: Float
}
private struct LWParamsHost {
    var numLeaves: UInt32; var maxDepth: UInt32; var samplesPerGroup: UInt32
    var sliceLen: UInt32; var numFeatures: UInt32; var numBins: UInt32
    var numTiles: UInt32; var numSamples: UInt32
    var lambda: Float; var learningRate: Float; var minSplitGain: Float; var catSmooth: Float
    var minDataPerGroup: Float; var numCat: UInt32 = 0
    var alpha: Float; var maxDelta: Float
    var numLive: UInt32 = 0
}

private struct LWSpecHost {
    var segStart: UInt32 = 0; var segCount: UInt32 = 0; var feature: UInt32 = 0
    var bin: UInt32 = 0; var flags: UInt32 = 0; var active: UInt32 = 0
    var childSlot: UInt32 = 0; var parentSlot: UInt32 = 0; var needsZero: UInt32 = 0
    var smallStart: UInt32 = 0; var smallCount: UInt32 = 0; var pad: UInt32 = 0
}

private struct SplitParams {
    var numFeatures: UInt32; var numBins: UInt32; var numNodes: UInt32
    var lambda: Float; var minChildHess: Float; var minSplitGain: Float; var catSmooth: Float
    var levelStart: UInt32
    var catL2: Float; var minDataPerGroup: Float; var maxCatThreshold: UInt32
    var alpha: Float; var maxDelta: Float
    var colLevels: UInt32 = 0; var treeSeed: UInt32 = 0; var byNode: Float = 1
    var nodeFromSpec: UInt32 = 0
    var icActive: UInt32 = 0
    var ordered: UInt32 = 0
}
private struct SplitResult {
    var gain: Float; var bin: UInt32; var gl: Float; var hl: Float; var flags: UInt32
}
private struct NodeSplit { var feature: Int32; var bin: UInt32; var flags: UInt32 }
private struct PredictParams {
    var numSamples: UInt32; var maxDepth: UInt32; var numBins: UInt32; var predOffset: UInt32
}
private struct ForestParams {
    var numSamples: UInt32; var numFeatures: UInt32; var numTrees: UInt32
    var nodesPerTree: UInt32; var dataBins: UInt32; var numClasses: UInt32; var transform: UInt32
}

private let histChannels = 3
private let tgSize = 256
private let tileF = 8
// Hess+count share one 32-bit accumulator: count in 13 bits, 7-bit-quantised
// hess sums in 19 bits. samplesPerGroup must satisfy spg <= 8191 (count) and
// spg * 127 < 2^19 (hess) — 4096 fits both with headroom.
private let samplesPerGroup = 4096

public final class MacBooster {
    public let params: BoosterParams
    public private(set) var trees: [Tree] = []
    public private(set) var baseScore: Float = 0
    public private(set) var numFeatures = 0
    /// 1-based iteration with the best validation metric (set when a valid
    /// set is passed to fit). With earlyStoppingRounds > 0 the model is
    /// truncated to exactly this many trees.
    public private(set) var bestIteration: Int?
    /// Validation metric per completed iteration (RMSE or logloss).
    public private(set) var evalHistory: [Float] = []

    /// Custom objective: called once per tree with the current raw scores
    /// (margins) of the training rows; it must fill `grad` and `hess`
    /// (one value per row; hessians finite and >= 0). Replaces the built-in
    /// gradient kernel; `params.objective` still sets the base score, label
    /// checks and output transform. Sample weights are NOT applied to the
    /// returned values (as in XGBoost). Single-output models only. Each
    /// tree waits for the previous one, so the GPU pipeline does not overlap.
    public typealias GradientCallback = (_ rawScores: UnsafePointer<Float>, _ rows: Int,
                                         _ grad: UnsafeMutablePointer<Float>,
                                         _ hess: UnsafeMutablePointer<Float>) throws -> Void
    public var customObjective: GradientCallback?

    /// Ranking: query group sizes of the training rows (rows of a group
    /// contiguous, in order); nil = all rows are one group. Optional
    /// per-group weights, as XGBoost (row weights are not accepted).
    public var queryGroups: [Int]?
    public var queryGroupWeights: [Float]?
    private var trainGroupPtr: [Int] = []
    private var validGroupPtr: [Int] = []

    /// Custom validation metric on raw scores, lower is better; drives
    /// `evalHistory` and early stopping in place of the built-in metric.
    /// Multiclass scores arrive class-major (rows x K values, class 0 first).
    public typealias MetricCallback = (_ rawScores: UnsafePointer<Float>, _ count: Int) throws -> Float
    public var customMetric: (name: String, fn: MetricCallback)?
    /// Optional column names, persisted in the model file (set by callers
    /// such as the CLI so predict can map columns by name).
    public var featureNames: [String]?
    /// Data-quality warnings from the last fit (e.g. suspected target
    /// leakage). Also emitted through the progress callback.
    public private(set) var fitWarnings: [String] = []

    // Effective training configuration: normally params', but a
    // BinnedDataset overrides them (its binning is baked in).
    var trainedNumBins: Int          // internal: SHAP needs the bin layout
    private var trainedCategorical: Set<Int>
    /// Per-class base scores (single-element for non-multiclass).
    public private(set) var baseScores: [Float] = [0]
    public private(set) var calibration: Calibration?
    /// Affine input map applied before the trees (see InputProjection).
    public private(set) var projection: InputProjection?
    /// Columns predict/fit expect: the projection's input width, else numFeatures.
    public var inputWidth: Int { projection?.inputWidth ?? numFeatures }
    /// Number of classes the model was trained with (1 unless multiclass).
    public internal(set) var trainedNumClasses = 1
    /// Largest query group the GPU ranking path takes (each row binary-searches
    /// every 2048-row sorted chunk of its group, and the top-k rows of a group
    /// loop over all of it); larger groups use the CPU path.
    static let rankGPUMaxGroup = 65_536

    let engine: MetalEngine

    public convenience init(params: BoosterParams) throws {
        try self.init(params: params, engine: nil)
    }

    init(params: BoosterParams, engine: MetalEngine?) throws {
        guard params.numBins >= 4 && params.numBins <= 256 else {
            throw MacBoostError.invalidInput("numBins must be in 4...256, got \(params.numBins)")
        }
        guard params.maxDepth >= 1 && params.maxDepth <= 12 else {
            throw MacBoostError.invalidInput("maxDepth must be in 1...12, got \(params.maxDepth)")
        }
        guard params.numTrees >= 1 else {
            throw MacBoostError.invalidInput("numTrees must be >= 1, got \(params.numTrees)")
        }
        guard params.learningRate.isFinite && params.learningRate > 0 else {
            throw MacBoostError.invalidInput("learningRate must be positive and finite")
        }
        guard params.catSmooth >= 0 && params.catL2 >= 0 else {
            throw MacBoostError.invalidInput("catSmooth and catL2 must be >= 0")
        }
        guard params.minDataPerGroup >= 0 else {
            throw MacBoostError.invalidInput("minDataPerGroup must be >= 0")
        }
        guard params.maxCatThreshold >= 1 else {
            throw MacBoostError.invalidInput("maxCatThreshold must be >= 1")
        }
        if params.goss {
            guard params.gossTopRate > 0 && params.gossOtherRate > 0
                    && params.gossTopRate + params.gossOtherRate <= 1 else {
                throw MacBoostError.invalidInput(
                    "GOSS rates must be positive with topRate + otherRate <= 1")
            }
            guard params.subsample >= 1 else {
                throw MacBoostError.invalidInput("goss and subsample are mutually exclusive")
            }
        }
        if params.objective == .quantile {
            guard params.alpha > 0 && params.alpha < 1 else {
                throw MacBoostError.invalidInput("quantile alpha must be in (0, 1)")
            }
        }
        if params.objective == .tweedie {
            guard params.tweedieVariancePower > 1 && params.tweedieVariancePower < 2 else {
                throw MacBoostError.invalidInput("tweedieVariancePower must be in (1, 2)")
            }
        }
        guard params.regAlpha >= 0 && params.regAlpha.isFinite else {
            throw MacBoostError.invalidInput("reg_alpha must be finite and >= 0")
        }
        guard params.maxDeltaStep >= 0 && params.maxDeltaStep.isFinite else {
            throw MacBoostError.invalidInput("max_delta_step must be finite and >= 0")
        }
        guard params.subsample > 0 && params.subsample <= 1 else {
            throw MacBoostError.invalidInput("subsample must be in (0, 1]")
        }
        guard params.colsampleByLevel > 0 && params.colsampleByLevel <= 1
                && params.colsampleByNode > 0 && params.colsampleByNode <= 1 else {
            throw MacBoostError.invalidInput("colsample_bylevel and colsample_bynode must be in (0, 1]")
        }
        guard params.featureFraction > 0 && params.featureFraction <= 1 else {
            throw MacBoostError.invalidInput("featureFraction must be in (0, 1]")
        }
        guard params.scalePosWeight > 0 else {
            throw MacBoostError.invalidInput("scalePosWeight must be positive")
        }
        if let mc = params.monotoneConstraints,
           !mc.allSatisfy({ (-1...1).contains($0) }) {
            throw MacBoostError.invalidInput("monotone constraints must be -1, 0 or +1")
        }
        if let ic = params.interactionConstraints {
            guard ic.count <= 64, ic.allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0 >= 0 } }) else {
                throw MacBoostError.invalidInput(
                    "interactionConstraints: at most 64 non-empty groups of feature indices")
            }
        }
        if let nl = params.numLeaves {
            guard nl >= 2 && nl <= (1 << params.maxDepth) else {
                throw MacBoostError.invalidInput(
                    "numLeaves must be in 2...2^maxDepth (= \(1 << params.maxDepth)), got \(nl)")
            }
        }
        if params.metric == .auc && params.objective != .binaryLogistic {
            throw MacBoostError.invalidInput("auc metric requires the binary objective")
        }
        if (params.metric == .ndcg || params.metric == .map) != params.objective.isRanking
            && params.metric != .auto {
            throw MacBoostError.invalidInput(
                "ranking objectives take the ndcg or map metric, and those need a ranking objective")
        }
        guard params.rankTopK >= 1, (params.metricTopK ?? 1) >= 1 else {
            throw MacBoostError.invalidInput("rankTopK and metricTopK must be >= 1")
        }
        if params.numTargets != 1 {
            guard (2...128).contains(params.numTargets) else {
                throw MacBoostError.invalidInput("numTargets must be in 1...128")
            }
            guard [.regression, .huber, .poisson, .tweedie, .binaryLogistic]
                    .contains(params.objective) else {
                throw MacBoostError.invalidInput(
                    "multi-target supports regression, huber, poisson, tweedie and binary " +
                    "(multi-label) objectives, not \(params.objective)")
            }
            guard !params.goss else {
                throw MacBoostError.invalidInput("GOSS is not supported with multi-target yet")
            }
        }
        if params.dart {
            guard (0...1).contains(params.rateDrop), (0...1).contains(params.skipDrop) else {
                throw MacBoostError.invalidInput("rate_drop and skip_drop must be in [0, 1]")
            }
        }
        if params.objective == .multiclass {
            guard (3...128).contains(params.numClasses) else {
                throw MacBoostError.invalidInput(
                    "multiclass requires numClasses in 3...128 (use binaryLogistic for 2)")
            }
            guard !params.goss else {
                throw MacBoostError.invalidInput("GOSS is not supported with multiclass yet")
            }
        }
        self.params = params
        self.trainedNumBins = params.numBins
        self.trainedCategorical = params.categoricalFeatures
        self.engine = try engine ?? MetalEngine()
    }

    public var deviceName: String { engine.device.name }

    // MARK: - Training

    /// Train on a feature-major float matrix (X[f * rows + i]). NaN marks a
    /// missing value. Columns listed in params.categoricalFeatures must hold
    /// integer category ids in 0..<numBins-1 (or NaN).
    @discardableResult
    public func fit(featureMajor X: [Float], rows: Int, cols: Int, labels: [Float],
                    weights: [Float]? = nil, valid: EvalSet? = nil,
                    earlyStoppingRounds: Int = 0, evalEvery: Int = 0,
                    initModel: MacBooster? = nil,
                    progress: ((String) -> Void)? = nil) throws -> FitTimings {
        guard X.count == rows * cols else {
            throw MacBoostError.invalidInput(
                "X has \(X.count) values, expected rows*cols = \(rows * cols)")
        }
        return try X.withUnsafeBufferPointer { xp in
            try fit(view: MatrixView(base: xp.baseAddress!, rows: rows, cols: cols,
                                     rowMajor: false),
                    labels: labels, weights: weights, valid: valid,
                    earlyStoppingRounds: earlyStoppingRounds,
                    evalEvery: evalEvery, initModel: initModel, progress: progress)
        }
    }

    /// Train from a borrowed matrix view (no copies; the caller's memory
    /// must stay valid for the duration of the call). Row-major views are
    /// numpy's native layout, so language bindings pass data straight
    /// through. Warm starts (initModel) require a feature-major view.
    @discardableResult
    public func fit(view: MatrixView, labels: [Float],
                    weights: [Float]? = nil, valid: EvalSet? = nil,
                    earlyStoppingRounds: Int = 0, evalEvery: Int = 0,
                    initModel: MacBooster? = nil,
                    progress: ((String) -> Void)? = nil) throws -> FitTimings {
        if let proj = projection {
            guard view.cols == proj.inputWidth else {
                throw MacBoostError.invalidInput(
                    "projection expects \(proj.inputWidth) input columns, X has \(view.cols)")
            }
            let Z = proj.apply(view)
            let validZ = try valid.map { v -> EvalSet in
                guard v.featureMajor.count == v.rows * proj.inputWidth else {
                    throw MacBoostError.invalidInput("valid set width does not match the projection input")
                }
                return EvalSet(featureMajor: proj.apply(featureMajor: v.featureMajor, rows: v.rows),
                               rows: v.rows, labels: v.labels)
            }
            return try Z.withUnsafeBufferPointer { zp in
                try fitImpl(X: MatrixView(base: zp.baseAddress!, rows: view.rows,
                                          cols: proj.outputWidth, rowMajor: false),
                            prebinned: nil, rows: view.rows, cols: proj.outputWidth,
                            labels: labels, weights: weights, valid: validZ,
                            earlyStoppingRounds: earlyStoppingRounds,
                            evalEvery: evalEvery, initModel: initModel, progress: progress)
            }
        }
        return try fitImpl(X: view, prebinned: nil, rows: view.rows, cols: view.cols,
                           labels: labels, weights: weights, valid: valid,
                           earlyStoppingRounds: earlyStoppingRounds,
                           evalEvery: evalEvery, initModel: initModel, progress: progress)
    }

    /// Attach (or replace) the affine input map. On a trained model its output
    /// width must equal the feature count the trees were built on.
    public func setProjection(_ proj: InputProjection?) throws {
        if let proj {
            try proj.validate()
            if !trees.isEmpty || numFeatures > 0 {
                guard proj.outputWidth == numFeatures else {
                    throw MacBoostError.invalidInput(
                        "projection produces \(proj.outputWidth) columns, model has \(numFeatures) features")
                }
            }
        }
        projection = proj
    }

    /// Train from a preprocessed BinnedDataset (see makeDataset / .mbds
    /// files): skips parsing and binning entirely. The dataset's bin count
    /// and categorical layout are used, not the booster params'.
    @discardableResult
    public func fit(dataset: BinnedDataset, weights: [Float]? = nil,
                    valid: EvalSet? = nil, earlyStoppingRounds: Int = 0,
                    evalEvery: Int = 0, progress: ((String) -> Void)? = nil) throws -> FitTimings {
        if featureNames == nil { featureNames = dataset.featureNames }
        return try fitImpl(X: nil, prebinned: dataset, rows: dataset.rows,
                           cols: dataset.cols, labels: dataset.labels,
                           weights: weights, valid: valid,
                           earlyStoppingRounds: earlyStoppingRounds,
                           evalEvery: evalEvery, initModel: nil, progress: progress)
    }

    /// Preprocess (validate, compute quantile edges, GPU-bin) a raw matrix
    /// into a reusable BinnedDataset.
    public func makeDataset(featureMajor X: [Float], rows: Int, cols: Int,
                            labels: [Float], featureNames: [String]? = nil) throws -> BinnedDataset {
        guard rows > 0 && cols > 0, X.count == rows * cols, labels.count == rows else {
            throw MacBoostError.invalidInput(
                "dataset shapes inconsistent (rows=\(rows), cols=\(cols), X=\(X.count), y=\(labels.count))")
        }
        for (i, v) in labels.enumerated() where !v.isFinite {
            throw MacBoostError.invalidInput("label at row \(i) is \(v); labels must be finite")
        }
        try X.withUnsafeBufferPointer { xp in
            try validateCategoricals(
                MatrixView(base: xp.baseAddress!, rows: rows, cols: cols,
                           rowMajor: false), rows: rows, cols: cols)
        }
        let nBins = params.numBins
        var featFlags = [UInt8](repeating: 0, count: cols)
        for f in params.categoricalFeatures { featFlags[f] = 1 }
        let edges = Binner.computeEdges(featureMajor: X, rows: rows, cols: cols,
                                        numBins: nBins,
                                        categorical: params.categoricalFeatures)
        let numTiles = (cols + tileF - 1) / tileF
        let binsBuf = engine.makeBuffer(length: rows * numTiles * tileF)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "bin_data",
                        buffers: [engine.makeBuffer(X), engine.makeBuffer(edges),
                                  binsBuf, engine.makeBuffer(featFlags)],
                        params: BinParams(numSamples: UInt32(rows),
                                          numFeatures: UInt32(cols),
                                          numBins: UInt32(nBins),
                                          rowStride: 1,
                                          colStride: UInt32(rows)),
                        grid: MTLSize(width: rows, height: cols, depth: 1),
                        threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
        try engine.run(cb)
        let bins = [UInt8](UnsafeBufferPointer(
            start: binsBuf.contents().bindMemory(to: UInt8.self, capacity: binsBuf.length),
            count: rows * numTiles * tileF))
        return BinnedDataset(rows: rows, cols: cols, numBins: nBins,
                             categorical: params.categoricalFeatures,
                             featureNames: featureNames, labels: labels,
                             bins: bins, edges: edges)
    }

    /// GPU-resident pre-binned input (feature selection's shadow matrix):
    /// tiled bin bytes that never exist host-side.
    struct GPUBinned {
        let bins: MTLBuffer          // tiled layout, `cols` features wide
        let edges: [Float]
        let categorical: Set<Int>
        let numBins: Int
    }

    func fitImpl(X: MatrixView?, prebinned: BinnedDataset?,
                 gpuBinned: GPUBinned? = nil, rows: Int, cols: Int,
                         labels: [Float], weights: [Float]?, valid: EvalSet?,
                         earlyStoppingRounds: Int, evalEvery: Int,
                         initModel: MacBooster?,
                         progress: ((String) -> Void)?) throws -> FitTimings {
        guard rows > 0 && cols > 0 else {
            throw MacBoostError.invalidInput("training data is empty (rows=\(rows), cols=\(cols))")
        }
        let nTargets = params.objective == .multiclass ? 1 : params.numTargets
        guard labels.count == rows * nTargets else {
            throw MacBoostError.invalidInput(nTargets == 1
                ? "labels has \(labels.count) rows, X has \(rows)"
                : "labels has \(labels.count) values, expected rows x targets = \(rows * nTargets)")
        }
        try validateLabels(labels)
        if params.objective.isRanking {
            if weights != nil {
                throw MacBoostError.invalidInput(
                    "ranking takes per-group weights (queryGroupWeights), not row weights")
            }
            trainGroupPtr = try Ranking.groupPtr(queryGroups, rows: rows, what: "training set")
            _ = try Ranking.weightScale(queryGroupWeights, groups: trainGroupPtr.count - 1)
            if let v = valid {
                validGroupPtr = try Ranking.groupPtr(v.groups, rows: v.rows, what: "validation set")
                _ = try Ranking.weightScale(v.groupWeights, groups: validGroupPtr.count - 1)
                try validateLabels(v.labels)
            }
        } else {
            trainGroupPtr = []; validGroupPtr = []
        }
        if let w = weights {
            guard w.count == rows else {
                throw MacBoostError.invalidInput("weights has \(w.count) rows, X has \(rows)")
            }
            for (i, v) in w.enumerated() where !(v.isFinite && v >= 0) {
                throw MacBoostError.invalidInput("weight at row \(i) is \(v); weights must be finite and >= 0")
            }
        }
        if let v = valid {
            guard v.binned != nil || v.featureMajor.count == v.rows * cols else {
                throw MacBoostError.invalidInput(
                    "valid X has \(v.featureMajor.count) values, expected \(v.rows * cols) " +
                    "(same feature count as training data)")
            }
            guard v.labels.count == v.rows * nTargets else {
                throw MacBoostError.invalidInput("valid labels/rows mismatch")
            }
            if let e = v.segments {
                guard e.count == v.rows, e.allSatisfy({ $0 >= 0 }) else {
                    throw MacBoostError.invalidInput("eval segments need one id >= 0 per validation row")
                }
                guard nTargets == 1 && params.objective != .multiclass else {
                    throw MacBoostError.invalidInput("per-segment metrics need a single-output model")
                }
            }
            try validateLabels(v.labels)
        }
        if let ic = params.interactionConstraints, ic.joined().contains(where: { $0 >= cols }) {
            throw MacBoostError.invalidInput(
                "interactionConstraints names a feature >= \(cols) (X has \(cols) features)")
        }
        if let mc = params.monotoneConstraints, mc.count != cols {
            throw MacBoostError.invalidInput(
                "monotoneConstraints has \(mc.count) entries, X has \(cols) features")
        }
        if let af = params.allowedFeatures {
            guard !af.isEmpty, af.allSatisfy({ $0 >= 0 && $0 < cols }) else {
                throw MacBoostError.invalidInput(
                    "allowedFeatures must be non-empty indices within 0..<\(cols)")
            }
        }
        if let im = initModel {
            guard gpuBinned != nil || X?.isFeatureMajor == true else {
                throw MacBoostError.invalidInput(
                    "initModel requires raw features or a binned matrix (not a .mbds dataset)")
            }
            guard im.numFeatures == cols else {
                throw MacBoostError.invalidInput(
                    "initModel expects \(im.numFeatures) features, X has \(cols)")
            }
            guard im.params.objective == params.objective else {
                throw MacBoostError.invalidInput("initModel objective differs")
            }
            let outputs = params.objective == .multiclass ? params.numClasses : params.numTargets
            guard im.baseScores.count == outputs else {
                throw MacBoostError.invalidInput(
                    "initModel has \(im.baseScores.count) outputs, this fit has \(outputs)")
            }
        }
        fitWarnings = []
        if let X {
            checkLabelLeakage(X, rows: rows, cols: cols, labels: labels, progress: progress)
        }
        numFeatures = cols
        var timings = FitTimings()
        let tTotal = Clock.now()
        engine.profiler?.reset()

        // The dataset (when given) dictates binning and categorical layout.
        let categorical = gpuBinned?.categorical ?? prebinned?.categorical
            ?? params.categoricalFeatures
        // Raw input: quantile edges now, so the bin count can shrink. When
        // every (numeric) feature has <= 14 distinct edges, 16 bins give the
        // same row groups, splits and thresholds as the requested count and
        // enable the 4-bit histogram path. MACBOOST_BIN_AUTO=0 disables it.
        var rawEdges: [Float]?
        var nBinsChosen = gpuBinned?.numBins ?? prebinned?.numBins ?? params.numBins
        if gpuBinned == nil && prebinned == nil, let X {
            try engine.checkBufferLength(rows * ((cols + tileF - 1) / tileF) * tileF, "the binned matrix")
            let (e, nb) = try computeRawEdges(view: X, numBins: nBinsChosen,
                                       categorical: categorical, mode: params.binMode)
            nBinsChosen = nb
            rawEdges = e
        }
        let nBins = nBinsChosen
        trainedNumBins = nBins
        trainedCategorical = categorical
        let dataBins = nBins - 1
        let maxDepth = params.maxDepth
        let maxBuildNodes = 1 << (maxDepth - 1)          // widest level that gets histograms
        let totalNodes = (1 << (maxDepth + 1)) - 1
        let lr = params.learningRate
        let lambda = params.lambda
        let hasCats = !categorical.isEmpty

        if let X { try validateCategoricals(X, rows: rows, cols: cols) }
        if let v = valid, v.binned == nil {
            try v.featureMajor.withUnsafeBufferPointer { vp in
                try validateCategoricals(
                    MatrixView(base: vp.baseAddress!, rows: v.rows, cols: cols,
                               rowMajor: false), rows: v.rows, cols: cols)
            }
        }

        var featFlags = [UInt8](repeating: 0, count: cols)
        for f in categorical { featFlags[f] = 1 }
        let featFlagsBuf = engine.makeBuffer(featFlags)
        let catIndex = (0..<cols).filter { featFlags[$0] == 1 }.map { UInt32($0) }
        let catIndexBuf = engine.makeBuffer(catIndex.isEmpty ? [UInt32(0)] : catIndex)
        let numTiles = (cols + tileF - 1) / tileF
        // Grad AND hess quantisation scales are GPU-reduced per tree
        // (dynamic), so unbounded hessians (poisson/tweedie), sample
        // weights and GOSS amplification all keep full 7-bit precision.
        let gossWeight: Float = params.goss
            ? (1 - params.gossTopRate) / params.gossOtherRate : 1

        // --- Binning (train + optional valid, same edges) -----------------
        // With a prebinned dataset the train matrix is already binned; only
        // an optional raw valid set still goes through bin_data.
        var t0 = Clock.now()
        let edges: [Float]
        let binsBuf: MTLBuffer
        let validBinsBuf = valid.map { $0.binned ?? engine.makeBuffer(length: $0.rows * numTiles * tileF) }
        if let gb = gpuBinned {
            edges = gb.edges
            binsBuf = gb.bins
        } else if let ds = prebinned {
            edges = ds.edges
            binsBuf = engine.makeBuffer(ds.bins)
        } else {
            edges = rawEdges!
            binsBuf = engine.makeBuffer(length: rows * numTiles * tileF)
        }
        if prebinned == nil && gpuBinned == nil {
            // Zero-copy when the caller's matrix is page-aligned (fork).
            try binFloats(X!, edges: edges, numBins: nBins, featFlags: featFlagsBuf, into: binsBuf)
        }
        if let v = valid, let vb = validBinsBuf, v.binned == nil {
            let cb = engine.queue.makeCommandBuffer()!
            engine.dispatch(cb, "bin_data",
                            buffers: [engine.makeBuffer(v.featureMajor), engine.makeBuffer(edges), vb,
                                      featFlagsBuf],
                            params: BinParams(numSamples: UInt32(v.rows),
                                              numFeatures: UInt32(cols),
                                              numBins: UInt32(nBins),
                                              rowStride: 1,
                                              colStride: UInt32(v.rows)),
                            grid: MTLSize(width: v.rows, height: cols, depth: 1),
                            threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
            try engine.run(cb)
        }
        timings.binning = Clock.since(t0)

        // Histogram lanes (fork, see HistLanes): packed 4-bit, mixed, or the
        // 8-bit matrix as it is. Routing, prediction and datasets keep the
        // 8-bit matrix, and the trees are the same in all three.
        let (lanes, fourBit) = MacBooster.histLanes(edges: edges, cols: cols, numBins: nBins,
                                                    categorical: categorical)
        // Narrow features of a mixed fit: only bins 0..13, the top data bin
        // and the missing bin ever hold rows.
        let narrow = lanes == .mixed ? fourBit : [Bool](repeating: false, count: cols)
        // Where each feature sits in the packed copy: the 4-bit features in
        // order, 16 to a tile, then the 8-bit ones, 8 to a tile. With `wide`
        // this is the binned matrix itself.
        let tiles4 = (fourBit.reduce(0) { $0 + ($1 ? 1 : 0) } + 15) / 16
        var packTile = [Int](repeating: 0, count: cols), packLane = [Int](repeating: 0, count: cols)
        var placed4 = 0, placed8 = 0
        for f in 0..<cols {
            if fourBit[f] {
                packTile[f] = placed4 / 16; packLane[f] = placed4 % 16; placed4 += 1
            } else {
                packTile[f] = tiles4 + placed8 / tileF; packLane[f] = placed8 % tileF; placed8 += 1
            }
        }
        let hTiles = tiles4 + (placed8 + tileF - 1) / tileF
        let hStride = lanes == .wide ? tileF : 16      // feature-map entries per tile
        let laneShift: UInt32 = lanes == .wide ? 24 : 16
        var packMap = [UInt32](repeating: UInt32.max, count: hTiles * hStride)
        for f in 0..<cols { packMap[packTile[f] * hStride + packLane[f]] = UInt32(f) }
        let packKernel = lanes == .wide ? "compact_bins" : lanes == .packed ? "compact_bins4"
                                                                           : "compact_bins_mixed"
        func histName(_ precise: Bool) -> String {
            (lanes == .wide ? "build_histograms" : lanes == .packed ? "build_histograms4"
                                                                   : "build_histograms_mixed")
                + (precise ? "_precise" : "")
        }
        // Mixed lanes: a narrow feature uses 16 of its numBins histogram bins, so the
        // kernels that visit every bin of a slice (finalize, the two subtractions)
        // visit the `numLive` listed ones instead. Split search skips them too
        // (feature flag 2) and takes the narrow features first (see find_splits).
        var numLive = 0
        var liveBinsBuf = engine.makeBuffer(length: 4), scanOrderBuf = liveBinsBuf   // unread without mixed lanes
        if lanes == .mixed {
            let ff = featFlagsBuf.contents().bindMemory(to: UInt8.self, capacity: cols)
            var live: [UInt32] = []
            for f in 0..<cols {
                if narrow[f] { ff[f] = 2 }
                let used = narrow[f] ? Array(0..<14) + [nBins - 2, nBins - 1] : Array(0..<nBins)
                live += used.map { UInt32(f * nBins + $0) }
            }
            numLive = live.count
            liveBinsBuf = engine.makeBuffer(live)
            scanOrderBuf = engine.makeBuffer(
                ((0..<cols).filter { narrow[$0] } + (0..<cols).filter { !narrow[$0] }).map { UInt32($0) })
        }
        let liveSlots = numLive != 0 ? numLive : cols * nBins          // threads per histogram slice

        // --- Persistent buffers -------------------------------------------
        let ghBuf = engine.makeBuffer(length: rows * 8)          // float2 (grad, hess)
        let ghqBuf = engine.makeBuffer(length: rows * 8)         // packed qg | qh (uint, or uint2 when precise)
        let maxGHBuf = engine.makeBuffer(length: 16)   // f32-bits atomic max |g|, max h
        let weightsBuf = weights.map { engine.makeBuffer($0) } ?? engine.makeBuffer(length: 16)
        let hasWeights: UInt32 = weights != nil ? 1 : 0
        let K = params.objective == .multiclass ? params.numClasses : params.numTargets
        let multiclass = params.objective == .multiclass
        if K > 1 && UInt64(rows) * UInt64(K) >= 1 << 32 {
            throw MacBoostError.invalidInput("rows x outputs must be < 2^32")
        }
        trainedNumClasses = K
        let predsBuf = engine.makeBuffer(length: rows * K * 4)
        // Multiclass: all K trees of a round take their gradients from the
        // predictions at the round's start, as XGBoost does (fork fix: each
        // class used to see the earlier classes' trees of the same round).
        let roundPredsBuf = multiclass ? engine.makeBuffer(length: rows * K * 4) : predsBuf
        let labelsBuf = engine.makeBuffer(labels)
        // Node-grouped sample order per level: level 0 reads the identity
        // permutation; deeper levels ping-pong between two buffers, filled by
        // route_samples with work proportional to still-active rows.
        let orderIdentBuf = engine.makeBuffer(length: rows * 4)
        let orderABuf = engine.makeBuffer(length: rows * 4)
        let orderBBuf = engine.makeBuffer(length: rows * 4)
        // GOSS compacts the kept sample ids into orderB as level 0's input
        // (it is only read by level 0/1 work, before route(1) reuses it).
        // Like LightGBM, sampling starts after 1/learningRate warm-up trees.
        let gossWarmup = params.goss ? Int((1.0 / params.learningRate).rounded(.up)) : 0
        var gossActive = false
        var treeSampled = false
        func orderBuf(_ d: Int) -> MTLBuffer {
            d == 0 ? (treeSampled ? orderBBuf : orderIdentBuf)
                   : (d % 2 == 1 ? orderABuf : orderBBuf)
        }
        let gossBucketsBuf = engine.makeBuffer(length: 1024 * 4)
        let gossThresholdBuf = engine.makeBuffer(length: 16)
        let gossCursorBuf = engine.makeBuffer(length: 16)
        let maxWGHBuf = engine.makeBuffer(length: 16)    // weighted maxima (GOSS/bagging)
        var monotone = [Int8](repeating: 0, count: cols)
        if let mc = params.monotoneConstraints {
            for f in 0..<cols { monotone[f] = Int8(mc[f]) }
        }
        let monotoneBuf = engine.makeBuffer(monotone)
        // Interaction constraints: per feature, the bitmask of groups holding it.
        var icSets = [UInt64](repeating: 0, count: cols)
        for (j, group) in (params.interactionConstraints ?? []).enumerated() {
            for f in group { icSets[f] |= 1 << UInt64(j) }
        }
        let icSetsBuf = engine.makeBuffer(icSets)
        let icActive: UInt32 = params.interactionConstraints == nil ? 0 : 1
        let boundsBuf = engine.makeBuffer(length: totalNodes * 8)   // float2 leaf bounds
        // Leaf renewal (LightGBM RenewTreeOutput): L1 and quantile leaves are
        // recomputed as residual quantiles after the tree structure is
        // decided. Forces one sync per tree.
        let leafRenewal = params.objective == .mae || params.objective == .quantile
        let renewalQ = params.objective == .mae ? 0.5 : params.alpha
        // Ranking gradients (fork): on the GPU (rank_* kernels) unless a
        // query group exceeds rankGPUMaxGroup rows, or MACBOOST_RANK_CPU=1. The CPU path runs
        // through the custom-gradient callback (Ranking.swift).
        struct RankGPU {
            var groupOf, gptr, sorted, sPred, sLabel, invIDCG, nRel, acc, absSum, scale, factor: MTLBuffer
            var chunks: MTLBuffer?, cScore: MTLBuffer?, cIdx: MTLBuffer?   // large groups
            var numChunks: Int
            var params: RankParams
        }
        var rankGPU: RankGPU?
        if params.objective.isRanking && customObjective == nil {
            let gptr = trainGroupPtr
            let nG = gptr.count - 1
            let maxGroup = (0..<nG).map { gptr[$0 + 1] - gptr[$0] }.max() ?? 0
            if maxGroup <= Self.rankGPUMaxGroup
                && ProcessInfo.processInfo.environment["MACBOOST_RANK_CPU"] != "1" {
                let cfg = rankConfig
                var groupOf = [UInt32](repeating: 0, count: rows)
                var invIDCG = [Float](repeating: 0, count: nG)
                for g in 0..<nG {
                    for i in gptr[g]..<gptr[g + 1] { groupOf[i] = UInt32(g) }
                    if cfg.kind == .ndcg {
                        let ys = labels[gptr[g]..<gptr[g + 1]].sorted(by: >)
                        var idcg = 0.0
                        for i in 0..<min(ys.count, cfg.topK) {
                            idcg += Ranking.discount(i) * Ranking.gain(ys[i], cfg.expGain)
                        }
                        invIDCG[g] = idcg == 0 ? 0 : Float(1 / idcg)
                    }
                }
                let scale = try Ranking.weightScale(queryGroupWeights, groups: nG).map { Float($0) }
                let isMap = cfg.kind == .map
                // Groups past 256 rows sort in 2048-row chunks (rank_chunk_sort)
                // instead of the O(group size)-per-row count.
                var chunks = [SIMD2<UInt32>]()
                if maxGroup > 256 {
                    for g in 0..<nG {
                        var c = gptr[g]
                        while c < gptr[g + 1] {
                            let e = min(c + 2048, gptr[g + 1])
                            chunks.append(SIMD2(UInt32(c), UInt32(e))); c = e
                        }
                    }
                }
                let chunked = !chunks.isEmpty
                rankGPU = RankGPU(
                    groupOf: engine.makeBuffer(groupOf),
                    gptr: engine.makeBuffer(gptr.map { UInt32($0) }),
                    sorted: engine.makeBuffer(length: rows * 4),
                    sPred: engine.makeBuffer(length: rows * 4),
                    sLabel: engine.makeBuffer(length: rows * 4),
                    invIDCG: engine.makeBuffer(invIDCG),
                    nRel: engine.makeBuffer(length: isMap ? rows * 4 : 16),
                    acc: engine.makeBuffer(length: isMap ? rows * 4 : 16),
                    absSum: engine.makeBuffer(length: rows * 4),
                    scale: engine.makeBuffer(scale),
                    factor: engine.makeBuffer(length: nG * 4),
                    chunks: chunked ? engine.makeBuffer(chunks) : nil,
                    cScore: chunked ? engine.makeBuffer(length: rows * 4) : nil,
                    cIdx: chunked ? engine.makeBuffer(length: rows * 4) : nil,
                    numChunks: chunks.count,
                    params: RankParams(numSamples: UInt32(rows), numGroups: UInt32(nG),
                                       topK: UInt32(min(cfg.topK, Int(UInt32.max))),
                                       kind: cfg.kind == .pairwise ? 0 : (cfg.kind == .ndcg ? 1 : 2),
                                       expGain: cfg.expGain ? 1 : 0,
                                       scoreNorm: cfg.scoreNormalization ? 1 : 0,
                                       normalization: cfg.normalization ? 1 : 0))
            }
        }
        var rankGrad: GradientCallback?
        if params.objective.isRanking && customObjective == nil && rankGPU == nil {
            let gptr = trainGroupPtr
            let scale = try Ranking.weightScale(queryGroupWeights, groups: gptr.count - 1)
            let cfg = rankConfig
            let lab = labels
            rankGrad = { preds, _, g, h in
                Ranking.gradients(preds: preds, labels: lab, gptr: gptr, groupScale: scale,
                                  cfg: cfg, grad: g, hess: h)
            }
        }
        let gradFn = customObjective ?? rankGrad
        let customGrad = gradFn != nil
        // 7-bit hessians are exact only when every row has the same hessian;
        // anything else uses the 20-bit histogram variant (fork fix).
        let constantHess = !customGrad && !multiclass && weights == nil && !params.goss
            && [.regression, .mae, .huber, .quantile].contains(params.objective)
        // Custom objectives re-decide per tree from the returned hessians.
        var preciseHess: UInt32 = constantHess ? 0 : 1
        var histKernel = histName(!constantHess)
        // Level-wise split search 32 lanes per (feature, node) (fork).
        // Opt-in (MACBOOST_SIMD_SPLITS=1, or =all for every level): the
        // 32-lane scan sums bins in a tree order, so gains differ from the
        // serial scan at the last float digit and near-tie splits can flip
        // (models stop being bit-identical across bin paths). It pays only
        // on levels with few (feature, node) pairs and >= 128 bins, where the
        // serial kernel leaves the GPU idle: 1.7x on 20k x 20 rows.
        let simdEnv = ProcessInfo.processInfo.environment["MACBOOST_SIMD_SPLITS"]
        func simdSplitsAt(_ numLevel: Int) -> Bool {
            simdEnv == "all" || (simdEnv == "1" && nBins >= 128 && cols * numLevel <= 1024)
        }
        if customGrad {
            guard K == 1 else {
                throw MacBoostError.invalidInput(
                    "custom objectives support single-output models only (not multiclass or multi-target)")
            }
            guard !leafRenewal else {
                throw MacBoostError.invalidInput(
                    "custom objectives cannot be combined with mae/quantile leaf renewal")
            }
        }
        let leafIdxBuf = leafRenewal ? engine.makeBuffer(length: rows * 4) : engine.makeBuffer(length: 16)
        let boundsPtr = boundsBuf.contents().bindMemory(to: SIMD2<Float>.self, capacity: totalNodes)
        // Per-level metadata, all GPU-written (decide_splits / init_tree):
        // segment starts+cursors+build counts per node, live-sample totals,
        // and the two indirect dispatch argument sets.
        let segStartL = (0..<maxDepth).map { engine.makeBuffer(length: (1 << $0) * 4) }
        let segCursorL = (0..<maxDepth).map { engine.makeBuffer(length: (1 << $0) * 4) }
        let buildCountL = (0..<maxDepth).map { engine.makeBuffer(length: (1 << $0) * 4) }
        let activeTotalL = (0..<maxDepth).map { _ in engine.makeBuffer(length: 16) }
        let histArgsL = (0..<maxDepth).map { _ in engine.makeBuffer(length: 16) }
        let routeArgsL = (0..<maxDepth).map { _ in engine.makeBuffer(length: 16) }
        let histLen = maxBuildNodes * cols * nBins * histChannels * 4
        var histCurBuf = engine.makeBuffer(length: histLen)
        var histPrevBuf = engine.makeBuffer(length: histLen)
        let deriveMapBuf = engine.makeBuffer(length: maxBuildNodes * 3 * 4)
        let splitResBuf = engine.makeBuffer(length: maxBuildNodes * cols * MemoryLayout<SplitResult>.stride)
        // Winning categorical subset per (node, feature), 8 words each.
        let splitMaskBuf = engine.makeBuffer(length: max(maxBuildNodes, 2) * cols * 32)
        func splitParams(numNodes: Int, levelStart: Int) -> SplitParams {
            SplitParams(numFeatures: UInt32(cols), numBins: UInt32(nBins),
                        numNodes: UInt32(numNodes), lambda: lambda,
                        minChildHess: params.minChildHess, minSplitGain: params.minSplitGain,
                        catSmooth: params.catSmooth, levelStart: UInt32(levelStart),
                        catL2: params.catL2, minDataPerGroup: Float(params.minDataPerGroup),
                        maxCatThreshold: UInt32(params.maxCatThreshold),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep)
        }
        let nodeSplitsBuf = engine.makeBuffer(length: totalNodes * MemoryLayout<NodeSplit>.stride)
        let leafValuesBuf = engine.makeBuffer(length: totalNodes * 4)
        let statsBuf = engine.makeBuffer(length: totalNodes * 16)     // (G,H,count) float4
        let numDeriveBuf = engine.makeBuffer(length: 16)
        let validPredsBuf = valid.map { engine.makeBuffer(length: $0.rows * K * 4) }

        // Per-tree output buffers are cycled so trees pipeline: the CPU
        // reads tree t's structure back while the GPU already runs later
        // trees. Multiclass batches a whole K-tree round into one command
        // buffer, so it needs K buffer sets per round in flight (2 rounds
        // without a valid set, 1 with). Single-output keeps depth 4 (1
        // with a valid set, which forces a per-tree metric sync).
        // Async validation (fork): the round-end command buffer also copies
        // the validation predictions into a snapshot ring, and the host
        // scores round r from its snapshot while the GPU builds later
        // rounds. Same metric values, same stopping round: trees built past
        // it are dropped. DART and leaf renewal re-touch earlier trees, and
        // leaf-wise growth syncs per split anyway: those stay synchronous; MACBOOST_ASYNC_EVAL=0 forces the sync path.
        let asyncEval = valid != nil && !params.dart && !leafRenewal && params.numLeaves == nil
            && ProcessInfo.processInfo.environment["MACBOOST_ASYNC_EVAL"] != "0"
        let pipelineDepth = K > 1 ? (valid == nil || asyncEval ? 2 * K : K)
                                  : (valid == nil || asyncEval ? 4 : 1)
        let evalRing = pipelineDepth / K + 2
        let evalSnaps: [MTLBuffer] = asyncEval
            ? (0..<evalRing).map { _ in engine.makeBuffer(length: valid!.rows * K * 4) } : []
        let nodeSplitsBufs = (0..<pipelineDepth).map { _ in
            engine.makeBuffer(length: totalNodes * MemoryLayout<NodeSplit>.stride)
        }
        let leafValuesBufs = (0..<pipelineDepth).map { _ in
            engine.makeBuffer(length: totalNodes * 4)
        }
        let catMaskBufs = (0..<pipelineDepth).map { _ in
            engine.makeBuffer(length: totalNodes * 8 * 4)
        }
        let gainsBufs = (0..<pipelineDepth).map { _ in
            engine.makeBuffer(length: totalNodes * 4)
        }
        let coverBufs = (0..<pipelineDepth).map { _ in
            engine.makeBuffer(length: totalNodes * 4)
        }
        // Per-tree feature masks (colsample_bytree and/or allowedFeatures);
        // all-ones when both are off.
        let colsampling = params.featureFraction < 1
        // Seed mix for sampling RNGs: 0 for seed 0, so unseeded fits are unchanged.
        var seedRng = SplitMix64(seed: params.seed)
        let seedMix: UInt64 = params.seed == 0 ? 0 : seedRng.next()
        var maskBase = [UInt8](repeating: 1, count: cols)
        if let af = params.allowedFeatures {
            for f in 0..<cols { maskBase[f] = af.contains(f) ? 1 : 0 }
        }
        let featMaskBufs = (0..<(colsampling ? pipelineDepth : 1)).map { _ in
            engine.makeBuffer(maskBase)
        }
        // colsample_bylevel / colsample_bynode: per tree, levelMask[d][f] and
        // levelList[d] = {n, feature ids} for each depth (exact-size draws
        // from the tree's features); split search derives each node's subset
        // from a hash. Off (colLevels = 0) leaves split search on featMask.
        let colLevelsActive = params.colsampleByLevel < 1 || params.colsampleByNode < 1
        let colLevelCount = colLevelsActive ? max(1, maxDepth) : 0
        let levelMaskBufs = (0..<(colLevelsActive ? pipelineDepth : 1)).map { _ in
            engine.makeBuffer(length: max(colLevelCount, 1) * cols)
        }
        let levelListBufs = (0..<(colLevelsActive ? pipelineDepth : 1)).map { _ in
            engine.makeBuffer(length: max(colLevelCount, 1) * (cols + 1) * 4)
        }
        var colTreeSeed: UInt32 = 0
        func fillLevelMasks(k: Int, t: Int, treeMask: UnsafePointer<UInt8>) {
            var seedGen = SplitMix64(seed: 0xB7E15163 &+ UInt64(t) &* 0x9E3779B97F4A7C15 &+ seedMix)
            colTreeSeed = UInt32(truncatingIfNeeded: seedGen.next())
            var rng = SplitMix64(seed: seedGen.next())
            var pool = (0..<cols).filter { treeMask[$0] != 0 }
            let n = pool.count
            let kL = params.colsampleByLevel < 1
                ? max(1, Int((params.colsampleByLevel * Float(n)).rounded())) : n
            let lm = levelMaskBufs[k].contents().bindMemory(to: UInt8.self,
                                                            capacity: colLevelCount * cols)
            let ll = levelListBufs[k].contents().bindMemory(to: UInt32.self,
                                                            capacity: colLevelCount * (cols + 1))
            for d in 0..<colLevelCount {
                if kL < n {   // partial Fisher-Yates: uniform kL-subset per level
                    for j in 0..<kL { pool.swapAt(j, j + Int(rng.next() % UInt64(n - j))) }
                }
                let row = lm + d * cols
                row.update(repeating: 0, count: cols)
                let list = ll + d * (cols + 1)
                list[0] = UInt32(kL)
                for j in 0..<kL { row[pool[j]] = 1; list[1 + j] = UInt32(pool[j]) }
            }
        }
        func colP(_ sp: SplitParams, spec: Bool) -> SplitParams {
            var q = sp
            q.colLevels = UInt32(colLevelCount); q.treeSeed = colTreeSeed
            q.byNode = params.colsampleByNode; q.nodeFromSpec = spec ? 1 : 0
            q.icActive = icActive
            q.ordered = lanes == .mixed ? 1 : 0
            return q
        }
        // Histogram build plan, per tree: which features get histograms (the
        // tree's mask plus feature 0, whose histogram gives the root totals)
        // and the list of 8-feature tiles holding them, each entry
        // `tile | laneMask << 24`. Features outside the plan cost nothing in
        // build, subtraction or finalize; split search already ignores them.
        let buildMaskBufs = featMaskBufs.map { _ in engine.makeBuffer(length: cols) }
        let tileListBufs = featMaskBufs.map { _ in engine.makeBuffer(length: hTiles * 4) }
        let featMapBufs = featMaskBufs.map { _ in engine.makeBuffer(length: hTiles * hStride * 4) }
        // Compact copy: when the built features fit in clearly fewer tiles
        // than the tiles holding them, the pack kernel copies them into a
        // dense matrix once per tree and histograms read that. Sized for the
        // expected selected count plus ~4 sigma; a tree needing more tiles
        // falls back to reading the whole (packed) matrix.
        let allowedCount = maskBase.reduce(0) { $0 + Int($1) }
        let allowed4 = (0..<cols).reduce(0) { $0 + (maskBase[$1] != 0 && fourBit[$1] ? 1 : 0) }
        let selFraction = colsampling ? Double(params.featureFraction) : 1
        func tilesFor(_ expected: Double, _ perTile: Int) -> Int {
            expected == 0 ? 0
                : Int(((expected + 4 * expected.squareRoot() + 1) / Double(perTile)).rounded(.up))
        }
        let compactCap = min(hTiles,
            tilesFor(selFraction * Double(allowed4), 16)
                + tilesFor(selFraction * Double(allowedCount - allowed4), tileF) + 1)
        let compactBuf: MTLBuffer? = (colsampling || params.allowedFeatures != nil)
            && compactCap * 4 <= hTiles * 3
            ? engine.makeBuffer(length: rows * compactCap * 8) : nil
        // The whole matrix in packed lanes, written at first use (queue order
        // puts it after binning and before the tree that asked). A fit whose
        // trees all read compact copies never needs it.
        var packedBuf: MTLBuffer?
        // Committed while a tree is being encoded, so it cannot be waited for
        // (and fail) there: drainPending checks it with the first tree.
        var packedCB: MTLCommandBuffer?
        func packedBins() -> MTLBuffer {
            if let b = packedBuf { return b }
            let b = engine.makeBuffer(length: rows * hTiles * 8)
            let cb = engine.queue.makeCommandBuffer()!
            engine.dispatch(cb, packKernel, buffers: [binsBuf, b, engine.makeBuffer(packMap)],
                            params: CompactParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                  numBins: UInt32(nBins), wideStart: UInt32(tiles4)),
                            grid: MTLSize(width: rows, height: hTiles, depth: 1),
                            threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
            cb.commit()
            packedCB = cb
            packedBuf = b
            return b
        }
        // `wideStart`: the first tile of the matrix the histograms read that
        // holds 8-bit features (mixed lanes).
        func fillBuildPlan(_ i: Int) -> (tiles: Int, compact: Bool, wideStart: Int) {
            let mask = featMaskBufs[i].contents().bindMemory(to: UInt8.self, capacity: cols)
            let bm = buildMaskBufs[i].contents().bindMemory(to: UInt8.self, capacity: cols)
            let tl = tileListBufs[i].contents().bindMemory(to: UInt32.self, capacity: hTiles)
            let fm = featMapBufs[i].contents().bindMemory(to: UInt32.self, capacity: hTiles * hStride)
            var sel4: [UInt32] = [], sel8: [UInt32] = []
            var lanesOf = [UInt32](repeating: 0, count: hTiles)
            for f in 0..<cols {
                let build = mask[f] != 0 || f == 0
                bm[f] = build ? 1 : 0
                guard build else { continue }
                if fourBit[f] { sel4.append(UInt32(f)) } else { sel8.append(UInt32(f)) }
                lanesOf[packTile[f]] |= 1 << UInt32(packLane[f])
            }
            let n = lanesOf.reduce(0) { $0 + ($1 != 0 ? 1 : 0) }
            let c4 = (sel4.count + 15) / 16, c8 = (sel8.count + tileF - 1) / tileF
            let ct = c4 + c8
            if compactBuf != nil && ct <= compactCap && ct * 4 <= n * 3 {
                for j in 0..<(ct * hStride) { fm[j] = UInt32.max }
                for (j, f) in sel4.enumerated() { fm[(j / 16) * hStride + j % 16] = f }
                for (j, f) in sel8.enumerated() { fm[(c4 + j / tileF) * hStride + j % tileF] = f }
                for c in 0..<c4 {
                    let used = min(16, sel4.count - c * 16)
                    tl[c] = UInt32(c) | (UInt32((1 << used) - 1) << laneShift)
                }
                for c in 0..<c8 {
                    let used = min(tileF, sel8.count - c * tileF)
                    tl[c4 + c] = UInt32(c4 + c) | (UInt32((1 << used) - 1) << laneShift)
                }
                return (ct, true, c4)
            }
            var k = 0
            for tile in 0..<hTiles where lanesOf[tile] != 0 {
                tl[k] = UInt32(tile) | (lanesOf[tile] << laneShift); k += 1
            }
            for j in 0..<(hTiles * hStride) { fm[j] = packMap[j] }
            return (n, false, tiles4)
        }
        let staticPlan = colsampling ? (tiles: 0, compact: false, wideStart: 0) : fillBuildPlan(0)
        // --- Leaf-wise growth buffers (nil numLeaves keeps level-wise) -----
        let leafWise = params.numLeaves != nil
        let numLeaves = params.numLeaves ?? 0
        let sliceLen = cols * nBins * histChannels
        let histPoolBuf = leafWise
            ? engine.makeBuffer(length: (numLeaves + 1) * sliceLen * 4)
            : engine.makeBuffer(length: 16)
        if leafWise && histPoolBuf.length > 2 << 30 {
            throw MacBoostError.invalidInput(
                "leaf-wise histogram pool would need \(histPoolBuf.length >> 20) MB; " +
                "reduce numLeaves, max_bin or feature count")
        }
        // Exact integer accumulators for nodes spanning several threadgroups
        // (5 words per (node, feature, bin)); finalize_histograms converts
        // and re-zeroes them, so they are zeroed only once here.
        if rows >= 1 << 28 {     // accumulator low words wrap beyond 2^16 groups per node
            throw MacBoostError.invalidInput("at most \((1 << 28) - 1) training rows are supported")
        }
        let accNodes = leafWise ? 1 : max(1, maxBuildNodes)
        let accBuf = engine.makeBuffer(length: accNodes * cols * nBins * 5 * 4)
        memset(accBuf.contents(), 0, accBuf.length)
        let maxPartGroups = (rows + samplesPerGroup - 1) / samplesPerGroup
        let groupLeftBuf = engine.makeBuffer(length: max(16, maxPartGroups * 4))
        let partTotalsBuf = engine.makeBuffer(length: 16)
        let leafSegStartBuf = engine.makeBuffer(length: 16)
        let leafSegCountBuf = engine.makeBuffer(length: 16)
        let leafMaskBuf = engine.makeBuffer(length: 32)
        let lwSpecBuf = engine.makeBuffer(length: MemoryLayout<LWSpecHost>.stride)
        let lwStateBuf = engine.makeBuffer(length: 32)
        let lwOpenBuf = engine.makeBuffer(length: max(16, (2 * numLeaves + 2) * 84))
        let lwSlotMapBuf = engine.makeBuffer(length: 16)
        let lwSegIOBuf = engine.makeBuffer(length: 16)
        let lwArgsBuild = engine.makeBuffer(length: 16)
        let lwArgsSub = engine.makeBuffer(length: 16)
        let lwArgsFind = engine.makeBuffer(length: 16)
        let lwArgsFindCat = engine.makeBuffer(length: 16)
        let lwDeltaBuf = engine.makeBuffer(length: max(16, totalNodes * 4))
        let nodeSlotIdentBuf = engine.makeBuffer(
            (0..<UInt32(max(1, maxBuildNodes))).map { $0 })

        let predsPtr = predsBuf.contents().bindMemory(to: Float.self, capacity: rows * K)

        // Rows-per-bin hint: histogram maintenance scales with bins
        // regardless of rows, so at small row counts high bin counts are
        // pure cost with no added split resolution (bins beyond your
        // rows-per-node resolve nothing). Surface it once, loudly.
        if rows / nBins < 64 && nBins > 64 {
            var suggest = 64
            while suggest > 32 && rows / suggest < 64 { suggest /= 2 }
            fitWarnings.append(
                "max_bin=\(nBins) gives ~\(max(1, rows / nBins)) rows per bin at "
                + "\(rows) rows; max_bin=\(suggest) is typically 2-4x faster here "
                + "with equal accuracy (histogram cost scales with bins, resolution "
                + "does not once bins exceed rows per node)")
        }

        // --- Startup info preamble (zero cost when progress is nil) --------
        if let progress {
            let numCats = params.categoricalFeatures.count
            let numEdges = dataBins - 1
            var totalBins = 0
            for f in 0..<cols {
                if params.categoricalFeatures.contains(f) { totalBins += dataBins; continue }
                var distinct = 1
                for k in 1..<numEdges where edges[f * numEdges + k] != edges[f * numEdges + k - 1] {
                    distinct += 1
                }
                totalBins += min(distinct + 1, dataBins)
            }
            var bufferBytes = [binsBuf, ghBuf, ghqBuf, predsBuf, labelsBuf, orderIdentBuf,
                               orderABuf, orderBBuf, histCurBuf, histPrevBuf, splitResBuf, statsBuf]
                .reduce(0) { $0 + $1.length }
            bufferBytes += (nodeSplitsBufs + leafValuesBufs + catMaskBufs).reduce(0) { $0 + $1.length }
            if let vb = validBinsBuf { bufferBytes += vb.length }
            if let vp = validPredsBuf { bufferBytes += vp.length }

            let validInfo = valid.map { ", valid: \($0.rows) rows" } ?? ""
            progress("[MacBoost] [Info] train: \(rows) rows, \(cols) features " +
                     "(\(cols - numCats) numeric, \(numCats) categorical)\(validInfo)")
            progress(String(format: "[MacBoost] [Info] %@, total bins %d, binning %.3fs, " +
                            "GPU buffers %.1f MB unified",
                            engine.device.name, totalBins, timings.binning,
                            Double(bufferBytes) / 1_048_576))
            progress(String(format: "[MacBoost] [Info] objective=%@ trees=%d depth=%d " +
                            "lr=%g lambda=%g minChildHess=%g histBins=%d",
                            params.objective == .regression ? "regression" : "binary",
                            params.numTrees, maxDepth, params.learningRate,
                            lambda, params.minChildHess, nBins))
        }

        // --- Base score ----------------------------------------------------
        // Per objective on one label vector; multi-target runs it per target.
        func singleBase(_ labels: [Float]) throws -> Float {
            var baseScore: Float = 0
            func weightedMean() -> Float {
                guard let w = weights else {
                    var m: Float = 0
                    vDSP_meanv(labels, 1, &m, vDSP_Length(rows))
                    return m
                }
                var num: Float = 0, den: Float = 0
                vDSP_dotpr(labels, 1, w, 1, &num, vDSP_Length(rows))
                vDSP_sve(w, 1, &den, vDSP_Length(rows))
                return den > 0 ? num / den : 0
            }
            func subsampleQuantile(_ q: Float) -> Float {
                let step = max(1, rows / 200_000)
                var sample = [Float]()
                var i = 0
                while i < rows { sample.append(labels[i]); i += step }
                sample.sort()
                let idx = min(sample.count - 1, Int(Float(sample.count) * q))
                return sample[idx]
            }
            switch params.objective {
            case .regression, .huber:
                baseScore = weightedMean()
            case .mae:
                baseScore = subsampleQuantile(0.5)
            case .quantile:
                baseScore = subsampleQuantile(params.alpha)
            case .binaryLogistic:
                // Weighted positive rate including scale_pos_weight; fast vDSP
                // path for the common unweighted case.
                let p: Float
                if weights == nil && params.scalePosWeight == 1 {
                    var mean: Float = 0
                    vDSP_meanv(labels, 1, &mean, vDSP_Length(rows))
                    p = min(max(mean, 1e-6), 1 - 1e-6)
                } else {
                    var pos: Double = 0, tot: Double = 0
                    let spw = Double(params.scalePosWeight)
                    labels.withUnsafeBufferPointer { lp in
                        if let w = weights {
                            w.withUnsafeBufferPointer { wp in
                                for i in 0..<rows {
                                    let wi = Double(wp[i])
                                    if lp[i] > 0.5 { pos += wi * spw; tot += wi * spw }
                                    else { tot += wi }
                                }
                            }
                        } else {
                            for i in 0..<rows {
                                if lp[i] > 0.5 { pos += spw; tot += spw } else { tot += 1 }
                            }
                        }
                    }
                    p = min(max(Float(pos / max(tot, 1e-12)), 1e-6), 1 - 1e-6)
                }
                baseScore = log(p / (1 - p))
            case .poisson, .tweedie:
                let m = weightedMean()
                guard m > 0 else {
                    throw MacBoostError.invalidInput(
                        "\(params.objective) requires a positive label mean")
                }
                baseScore = log(m)
            case .multiclass, .rankPairwise, .rankNDCG, .rankMAP:
                baseScore = 0
            }
            return baseScore
        }
        if multiclass {
            var counts = [Double](repeating: 1, count: K)   // +1 smoothing
            for i in 0..<rows { counts[Int(labels[i])] += Double(weights?[i] ?? 1) }
            let total = counts.reduce(0, +)
            baseScores = counts.map { Float(log($0 / total)) }
            baseScore = 0
        } else if K > 1 {
            baseScores = try (0..<K).map { try singleBase(Array(labels[($0 * rows)..<(($0 + 1) * rows)])) }
            baseScore = baseScores[0]
        } else {
            baseScore = try singleBase(labels)
            baseScores = [baseScore]
        }
        if let im = initModel, X == nil {
            // Warm start on binned rows: the same seed, from the bins. Every
            // threshold of the init model must be one of this matrix's edges,
            // which it is when the model was fitted on the same binning.
            baseScore = im.baseScore
            baseScores = im.baseScores
            for k in 0..<K {
                var base = im.baseScores[min(k, im.baseScores.count - 1)]
                vDSP_vfill(&base, predsPtr + k * rows, 1, vDSP_Length(rows))
                if let v = valid, let vp = validPredsBuf {
                    vDSP_vfill(&base, vp.contents().bindMemory(
                        to: Float.self, capacity: v.rows * K) + k * v.rows, 1, vDSP_Length(v.rows))
                }
            }
            let numEdges = dataBins - 1
            // Every threshold is looked up before the encoder exists: a throw past an
            // open encoder would release it without endEncoding, which aborts the process.
            let treeSplits: [[NodeSplit]] = try im.trees.map { tr in
                let nodes = tr.feature.count
                var splits = [NodeSplit](repeating: NodeSplit(feature: -1, bin: 0, flags: 0), count: nodes)
                for n in 0..<nodes where tr.feature[n] >= 0 {
                    let f = Int(tr.feature[n])
                    var bin = 0
                    if UInt32(tr.flags[n]) & flagCategorical == 0 {
                        guard let k = (0..<numEdges).first(where: {
                            edges[f * numEdges + $0] == tr.threshold[n] }) else {
                            throw MacBoostError.invalidInput(
                                "initModel splits feature \(f) at \(tr.threshold[n]), which is not a bin "
                                + "edge of this dataset: fit it on the same binning, or pass raw features")
                        }
                        bin = k
                    }
                    splits[n] = NodeSplit(feature: tr.feature[n], bin: UInt32(bin), flags: UInt32(tr.flags[n]))
                }
                return splits
            }
            let cb = engine.queue.makeCommandBuffer()!
            let e = engine.beginCompute(cb)
            for (t, tr) in im.trees.enumerated() {
                let nodes = tr.feature.count
                let splits = treeSplits[t]
                var depth = 0
                while (2 << (depth + 1)) - 1 <= nodes { depth += 1 }
                let masks = engine.makeBuffer(tr.catMask.isEmpty ? [UInt32](repeating: 0, count: nodes * 8)
                                                                  : tr.catMask)
                let bufs = [engine.makeBuffer(splits), engine.makeBuffer(tr.leaf), masks]
                e.dispatch("predict_tree_binned", buffers: [binsBuf, predsBuf] + bufs,
                           params: PredictParams(numSamples: UInt32(rows), maxDepth: UInt32(depth),
                                                 numBins: UInt32(nBins), predOffset: UInt32((t % K) * rows)),
                           grid: MTLSize(width: rows, height: 1, depth: 1),
                           threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
                if let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                    e.dispatch("predict_tree_binned", buffers: [vb, vp] + bufs,
                               params: PredictParams(numSamples: UInt32(v.rows), maxDepth: UInt32(depth),
                                                     numBins: UInt32(nBins),
                                                     predOffset: UInt32((t % K) * v.rows)),
                               grid: MTLSize(width: v.rows, height: 1, depth: 1),
                               threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
                }
            }
            e.end()
            try engine.run(cb)
        } else if let im = initModel, let X {
            // Warm start: running predictions begin at the init model's raw
            // scores; its trees become the ensemble prefix. (Feature-major
            // view enforced at validation.)
            baseScore = im.baseScore
            baseScores = im.baseScores
            let seed = im.predictRawScores(
                featureMajor: Array(UnsafeBufferPointer(start: X.base,
                                                        count: rows * cols)),
                rows: rows, cols: cols)
            // Scores come back row by row (i * K + k); predictions are kept output by output.
            for k in 0..<K { for i in 0..<rows { predsPtr[k * rows + i] = seed[i * K + k] } }
            if let v = valid, let vp = validPredsBuf {
                let vseed = im.predictRawScores(featureMajor: v.featureMajor,
                                                rows: v.rows, cols: cols)
                let vPtr = vp.contents().bindMemory(to: Float.self, capacity: v.rows * K)
                for k in 0..<K { for i in 0..<v.rows { vPtr[k * v.rows + i] = vseed[i * K + k] } }
            }
        } else {
            for k in 0..<K {
                var base = baseScores[k]
                vDSP_vfill(&base, predsPtr + k * rows, 1, vDSP_Length(rows))
                if let v = valid, let vp = validPredsBuf {
                    vDSP_vfill(&base, vp.contents().bindMemory(
                        to: Float.self, capacity: v.rows * K) + k * v.rows,
                               1, vDSP_Length(v.rows))
                }
            }
        }

        let rowGrid = MTLSize(width: rows, height: 1, depth: 1)
        let tg1D = MTLSize(width: tgSize, height: 1, depth: 1)
        func encodeRankGradients(_ e: ComputeEncoding, _ rk: RankGPU) {
            let groupGrid = MTLSize(width: Int(rk.params.numGroups), height: 1, depth: 1)
            if let chunks = rk.chunks, let cScore = rk.cScore, let cIdx = rk.cIdx {
                e.dispatch("rank_chunk_sort", buffers: [predsBuf, chunks, cScore, cIdx],
                           params: rk.params,
                           grid: MTLSize(width: rk.numChunks, height: 1, depth: 1),
                           threadgroup: MTLSize(width: 512, height: 1, depth: 1),
                           threadgroupGrid: true)
                e.dispatch("rank_from_chunks",
                           buffers: [predsBuf, labelsBuf, rk.groupOf, rk.gptr, cScore, cIdx,
                                     rk.sorted, rk.sPred, rk.sLabel],
                           params: rk.params, grid: rowGrid, threadgroup: tg1D)
            } else {
                e.dispatch("rank_order",
                           buffers: [predsBuf, labelsBuf, rk.groupOf, rk.gptr,
                                     rk.sorted, rk.sPred, rk.sLabel],
                           params: rk.params, grid: rowGrid, threadgroup: tg1D)
            }
            if rk.params.kind == 2 {
                e.dispatch("rank_map_prefix", buffers: [rk.sLabel, rk.gptr, rk.nRel, rk.acc],
                           params: rk.params, grid: groupGrid, threadgroup: tg1D)
            }
            e.dispatch("rank_lambdas",
                       buffers: [rk.sPred, rk.sLabel, rk.groupOf, rk.gptr, rk.sorted, rk.invIDCG,
                                 rk.nRel, rk.acc, ghBuf, rk.absSum],
                       params: rk.params, grid: rowGrid, threadgroup: tg1D)
            e.dispatch("rank_group_factor", buffers: [rk.absSum, rk.gptr, rk.scale, rk.factor],
                       params: rk.params, grid: groupGrid, threadgroup: tg1D)
            e.dispatch("rank_apply", buffers: [ghBuf, rk.groupOf, rk.factor, maxGHBuf],
                       params: rk.params, grid: rowGrid, threadgroup: tg1D)
        }

        // Identity permutation for level 0 (built once, read-only afterwards).
        do {
            let cb = engine.queue.makeCommandBuffer()!
            engine.dispatch(cb, "iota", buffers: [orderIdentBuf],
                            params: UInt32(rows), grid: rowGrid, threadgroup: tg1D)
            try engine.run(cb)
        }

        trees = initModel?.trees ?? []
        let initTreeCount = trees.count
        let totalTrees = params.numTrees * K
        trees.reserveCapacity(initTreeCount + totalTrees)
        evalHistory.removeAll()
        bestIteration = nil
        var bestMetric = metricHigherIsBetter ? -Float.infinity : Float.infinity
        var bestIter = 0
        var staleRounds = 0

        // In-flight trees: committed command buffers whose structures the
        // host has not read back yet.
        var pending: [(index: Int, cb: MTLCommandBuffer)] = []
        // Async validation: rounds whose snapshot the host has not scored.
        var pendingEvals: [(round: Int, cb: MTLCommandBuffer)] = []
        // DART state, per tree of this fit (j = trees index - initTreeCount):
        // XGBoost's weight_drop, and GPU copies of each tree's splits and
        // category masks for re-evaluating it on the binned rows.
        let dart = params.dart
        var dartRng = SplitMix64(seed: params.seed ^ 0x4441_5254)    // "DART"
        var dartWeights = [Float]()
        var dartSplits = [MTLBuffer](), dartCats = [MTLBuffer]()
        var dartDrop = [Int]()
        func drainPending(keep: Int) throws {
            while pending.count > keep {
                let (idx, pcb) = pending.removeFirst()
                if let cb = packedCB {
                    try engine.wait(cb)
                    packedCB = nil
                }
                try engine.wait(pcb)
                let k = idx % pipelineDepth
                let nsPtr = nodeSplitsBufs[k].contents()
                    .bindMemory(to: NodeSplit.self, capacity: totalNodes)
                let lvPtr = leafValuesBufs[k].contents()
                    .bindMemory(to: Float.self, capacity: totalNodes)
                let cmPtr = catMaskBufs[k].contents()
                    .bindMemory(to: UInt32.self, capacity: totalNodes * 8)
                let gnPtr = gainsBufs[k].contents()
                    .bindMemory(to: Float.self, capacity: totalNodes)
                let cvPtr = coverBufs[k].contents()
                    .bindMemory(to: Float.self, capacity: totalNodes)
                // Reachable nodes only — deeper buffer entries are stale
                // leftovers from earlier trees.
                var tree = Tree(feature: [Int32](repeating: -1, count: totalNodes),
                                threshold: [Float](repeating: 0, count: totalNodes),
                                leaf: [Float](repeating: 0, count: totalNodes),
                                flags: [UInt8](repeating: 0, count: totalNodes),
                                catMask: hasCats ? [UInt32](repeating: 0, count: totalNodes * 8) : [],
                                gain: [Float](repeating: 0, count: totalNodes),
                                cover: [Float](repeating: 0, count: totalNodes))
                var stack = [0]
                while let n = stack.popLast() {
                    let s = nsPtr[n]
                    tree.cover[n] = cvPtr[n]
                    if s.feature >= 0 {
                        tree.feature[n] = s.feature
                        tree.flags[n] = UInt8(s.flags)
                        tree.gain[n] = gnPtr[n]
                        if s.flags & flagCategorical != 0 {
                            for w in 0..<8 { tree.catMask[n * 8 + w] = cmPtr[n * 8 + w] }
                        } else {
                            tree.threshold[n] = edges[Int(s.feature) * (dataBins - 1) + Int(s.bin)]
                        }
                        stack.append(2 * n + 1)
                        stack.append(2 * n + 2)
                    } else {
                        tree.leaf[n] = lvPtr[n]
                    }
                }
                trees.append(tree)
                if dart {
                    dartSplits.append(engine.makeBuffer(
                        bytes: nsPtr, length: totalNodes * MemoryLayout<NodeSplit>.stride))
                    dartCats.append(engine.makeBuffer(bytes: cmPtr, length: totalNodes * 32))
                }
            }
        }
        // DART: drop set for this round (XGBoost Dart::DropTrees).
        func dartSelect() -> [Int] {
            func runif() -> Double { Double(dartRng.next() >> 11) * 0x1p-53 }
            let n = dartWeights.count
            guard n > 0 else { return [] }
            if params.skipDrop > 0 && runif() < Double(params.skipDrop) { return [] }
            var drop = [Int]()
            if params.dartWeightedSampling {
                let sum = dartWeights.reduce(Float(0), +)
                for i in 0..<n where runif() < Double(params.rateDrop * Float(n) * dartWeights[i] / sum) {
                    drop.append(i)
                }
                if params.oneDrop && drop.isEmpty {
                    var u = runif() * Double(sum), i = 0
                    while i < n - 1 && u >= Double(dartWeights[i]) { u -= Double(dartWeights[i]); i += 1 }
                    drop.append(i)
                }
            } else {
                for i in 0..<n where runif() < Double(params.rateDrop) { drop.append(i) }
                if params.oneDrop && drop.isEmpty { drop.append(Int(dartRng.next() % UInt64(n))) }
            }
            return drop
        }
        // preds += sum of mul x tree j over the training rows (and, with
        // validMul, the validation rows), for fit trees j; waits.
        func dartAdd(_ terms: [(j: Int, mul: Float, validMul: Float)]) throws {
            guard !terms.isEmpty else { return }
            let cb = engine.queue.makeCommandBuffer()!
            let e = engine.beginCompute(cb)
            for (j, mul, vmul) in terms {
                let leaf = trees[initTreeCount + j].leaf
                let c = j % K
                if mul != 0 {
                    e.dispatch("predict_tree_binned",
                               buffers: [binsBuf, predsBuf, dartSplits[j],
                                         engine.makeBuffer(leaf.map { $0 * mul }), dartCats[j]],
                               params: PredictParams(numSamples: UInt32(rows), maxDepth: UInt32(maxDepth),
                                                     numBins: UInt32(nBins), predOffset: UInt32(c * rows)),
                               grid: rowGrid, threadgroup: tg1D)
                }
                if vmul != 0, let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                    e.dispatch("predict_tree_binned",
                               buffers: [vb, vp, dartSplits[j],
                                         engine.makeBuffer(leaf.map { $0 * vmul }), dartCats[j]],
                               params: PredictParams(numSamples: UInt32(v.rows), maxDepth: UInt32(maxDepth),
                                                     numBins: UInt32(nBins), predOffset: UInt32(c * v.rows)),
                               grid: MTLSize(width: v.rows, height: 1, depth: 1), threadgroup: tg1D)
                }
            }
            e.end()
            try engine.run(cb)
        }

        // --- Leaf-wise (best-first) growth: device-driven -------------------
        // leaf_pick_apply chooses each split on-device and describes the
        // per-split pipeline's work in a spec buffer; every worker kernel
        // guards on it, so a whole tree is one statically-encoded command
        // buffer with no host round-trips and no indirect dispatches. Tree
        // structures come back through the same pipelined readback as
        // level-wise.
        // samplesPerGroup bounds the rows ONE threadgroup accumulates into
        // its packed (hess << 13 | count) histogram word — it must stay at
        // the global 4096 even on the fused (rows <= 262k) path. An earlier
        // version set it to `rows` there so every segment was one build
        // group; any bin holding > 4096 rows (a low-cardinality feature on
        // a few hundred thousand rows) then overflowed hess into count and
        // leaf values diverged. The fused leaf_step zeroes the child slot
        // itself when a segment spans several build groups.
        let lwSpg = samplesPerGroup
        let lwParamsBase = LWParamsHost(
            numLeaves: UInt32(numLeaves), maxDepth: UInt32(maxDepth),
            samplesPerGroup: UInt32(lwSpg), sliceLen: UInt32(sliceLen),
            numFeatures: UInt32(cols), numBins: UInt32(nBins),
            numTiles: UInt32(hTiles), numSamples: UInt32(rows),
            lambda: lambda, learningRate: lr,
            minSplitGain: params.minSplitGain, catSmooth: params.catSmooth,
            minDataPerGroup: Float(params.minDataPerGroup), numCat: UInt32(catIndex.count),
            alpha: params.regAlpha, maxDelta: params.maxDeltaStep, numLive: UInt32(numLive))
        let maxSegGroups = (rows + lwSpg - 1) / lwSpg
        func growLeafWiseTree(t: Int, classIdx: Int) throws {
            gossActive = params.goss && t >= gossWarmup
            let bagging = params.subsample < 1
            let samplingActive = gossActive || bagging
            treeSampled = samplingActive
            let activeMax = samplingActive ? maxWGHBuf : maxGHBuf
            let k = t % pipelineDepth
            let nodeSplitsBuf = nodeSplitsBufs[k]
            let leafValuesBuf = leafValuesBufs[k]
            let catMaskBuf = catMaskBufs[k]
            let gainsBuf = gainsBufs[k]
            let coverBuf = coverBufs[k]
            let featMaskBuf = featMaskBufs[colsampling ? k : 0]
            let levelMaskBuf = levelMaskBufs[colLevelsActive ? k : 0]
            let levelListBuf = levelListBufs[colLevelsActive ? k : 0]
            if colsampling {
                let maskPtr = featMaskBuf.contents().bindMemory(to: UInt8.self, capacity: cols)
                var rng = SplitMix64(seed: 0xC0150001 &+ UInt64(t) &* 0x9E3779B97F4A7C15 &+ seedMix)
                var any = false
                for f in 0..<cols {
                    let keep: UInt8 = maskBase[f] == 1
                        && rng.uniform() < params.featureFraction ? 1 : 0
                    maskPtr[f] = keep
                    any = any || keep == 1
                }
                if !any {
                    let candidates = (0..<cols).filter { maskBase[$0] == 1 }
                    maskPtr[candidates[Int(rng.next() % UInt64(candidates.count))]] = 1
                }
            }
            if colLevelsActive {
                if colsampling {
                    fillLevelMasks(k: k, t: t, treeMask: featMaskBuf.contents().bindMemory(to: UInt8.self, capacity: cols))
                } else {
                    maskBase.withUnsafeBufferPointer { fillLevelMasks(k: k, t: t, treeMask: $0.baseAddress!) }
                }
            }
            let planIdx = colsampling ? k : 0
            let plan = colsampling ? fillBuildPlan(k) : staticPlan
            let activeTiles = plan.tiles
            let tileListBuf = tileListBufs[planIdx], buildMaskBuf = buildMaskBufs[planIdx]
            let featMapBuf = featMapBufs[planIdx]
            let histBinsBuf = plan.compact ? compactBuf! : (lanes == .wide ? binsBuf : packedBins())
            var lwParams = lwParamsBase
            lwParams.numTiles = UInt32(activeTiles)
            if !samplingActive {
                leafSegCountBuf.contents()
                    .bindMemory(to: UInt32.self, capacity: 1)[0] = UInt32(rows)
            }
            leafSegStartBuf.contents().bindMemory(to: UInt32.self, capacity: 1)[0] = 0

            let cb = engine.queue.makeCommandBuffer()!
            var e = engine.beginCompute(cb)
            if plan.compact {
                e.dispatch(packKernel, buffers: [binsBuf, compactBuf!, featMapBuf],
                           params: CompactParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                 numBins: UInt32(nBins),
                                                 wideStart: UInt32(plan.wideStart)),
                           grid: MTLSize(width: rows, height: activeTiles, depth: 1),
                           threadgroup: tg1D)
            }
            if !customGrad { e.zero(maxGHBuf, length: 8) }
            if multiclass {
                if classIdx == 0 {
                    e.dispatch("copy_floats", buffers: [predsBuf, roundPredsBuf],
                               params: UInt32(rows * K),
                               grid: MTLSize(width: rows * K, height: 1, depth: 1), threadgroup: tg1D)
                }
                e.dispatch("compute_gradients_multiclass",
                           buffers: [roundPredsBuf, labelsBuf, weightsBuf, ghBuf, maxGHBuf],
                           params: GradMCParams(numSamples: UInt32(rows),
                                                numClasses: UInt32(K),
                                                classIndex: UInt32(classIdx),
                                                hasWeights: hasWeights),
                           grid: rowGrid, threadgroup: tg1D)
            } else if let rk = rankGPU {
                encodeRankGradients(e, rk)
            } else if !customGrad {
                let aux: Float
                switch params.objective {
                case .binaryLogistic: aux = params.scalePosWeight
                case .tweedie: aux = params.tweedieVariancePower
                default: aux = 0
                }
                e.dispatch("compute_gradients",
                           buffers: [predsBuf, labelsBuf, weightsBuf, ghBuf, maxGHBuf],
                           params: GradParams(numSamples: UInt32(rows),
                                              objective: params.objective.rawValue,
                                              alpha: params.alpha, aux: aux,
                                              hasWeights: hasWeights,
                                              offset: UInt32(classIdx * rows)),
                           grid: rowGrid, threadgroup: tg1D)
            }
            if samplingActive {
                e.zero(gossCursorBuf, length: 4)
                e.zero(maxWGHBuf, length: 8)
                if gossActive {
                    e.zero(gossBucketsBuf, length: 1024 * 4)
                    e.dispatch("goss_grad_hist",
                               buffers: [ghBuf, maxGHBuf, gossBucketsBuf],
                               params: UInt32(rows), grid: rowGrid, threadgroup: tg1D)
                    e.dispatch("goss_threshold",
                               buffers: [gossBucketsBuf, maxGHBuf, gossThresholdBuf],
                               params: UInt32(Float(rows) * params.gossTopRate),
                               grid: MTLSize(width: 1, height: 1, depth: 1),
                               threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                } else {
                    e.dispatch("goss_threshold",
                               buffers: [gossBucketsBuf, maxGHBuf, gossThresholdBuf],
                               params: UInt32(0),
                               grid: MTLSize(width: 1, height: 1, depth: 1),
                               threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                }
                let otherProb = gossActive
                    ? params.gossOtherRate / (1 - params.gossTopRate)
                    : params.subsample
                e.dispatch("goss_select",
                           buffers: [ghBuf, gossThresholdBuf, orderBBuf,
                                     gossCursorBuf, maxWGHBuf],
                           params: GossParams(numSamples: UInt32(rows),
                                              treeSeed: UInt32(t / K &+ 1) ^ UInt32(truncatingIfNeeded: seedMix),
                                              otherProb: otherProb,
                                              weight: gossActive ? gossWeight : 1),
                           grid: rowGrid, threadgroup: tg1D)
            }
            e.dispatch("quantize_gradients",
                       buffers: [ghBuf, activeMax, ghqBuf],
                       params: QuantParams(numSamples: UInt32(rows), precise: preciseHess),
                       grid: rowGrid, threadgroup: tg1D)
            if !samplingActive {
                e.dispatch("iota", buffers: [orderABuf], params: UInt32(rows),
                           grid: rowGrid, threadgroup: tg1D)
            }
            e.end()
            if samplingActive {
                engine.copyBuffer(cb, from: orderBBuf, srcOffset: 0,
                                  to: orderABuf, dstOffset: 0, length: rows * 4)
                engine.copyBuffer(cb, from: gossCursorBuf, srcOffset: 0,
                                  to: leafSegCountBuf, dstOffset: 0, length: 4)
            }

            e = engine.beginCompute(cb)
            e.dispatch("leaf_reset",
                       buffers: [nodeSplitsBuf, leafValuesBuf, catMaskBuf,
                                 gainsBuf, coverBuf, lwStateBuf, lwSpecBuf],
                       params: UInt32(totalNodes),
                       grid: MTLSize(width: totalNodes, height: 1, depth: 1),
                       threadgroup: tg1D)
            e.dispatch(histKernel,
                       buffers: [histBinsBuf, ghqBuf, orderABuf,
                                 leafSegStartBuf, leafSegCountBuf,
                                 histPoolBuf, activeMax, nodeSlotIdentBuf, accBuf, tileListBuf,
                                 featMapBuf],
                       params: HistParams(numSamples: UInt32(rows),
                                          numFeatures: UInt32(cols),
                                          numBins: UInt32(nBins), numNodes: 1,
                                          samplesPerGroup: UInt32(lwSpg),
                                          wideStart: UInt32(plan.wideStart)),
                       grid: MTLSize(width: maxSegGroups, height: activeTiles, depth: 1),
                       threadgroup: tg1D, threadgroupGrid: true)
            e.dispatch("finalize_histograms",
                       buffers: [leafSegCountBuf, nodeSlotIdentBuf, accBuf,
                                 histPoolBuf, activeMax, buildMaskBuf, liveBinsBuf],
                       params: FinParams(numFeatures: UInt32(cols), numBins: UInt32(nBins),
                                         numNodes: 1, samplesPerGroup: UInt32(lwSpg), precise: preciseHess, numLive: UInt32(numLive)),
                       grid: MTLSize(width: liveSlots, height: 1, depth: 1),
                       threadgroup: tg1D)
            e.dispatch("find_splits",
                       buffers: [histPoolBuf, featFlagsBuf, featMaskBuf,
                                 monotoneBuf, splitResBuf, statsBuf, nodeSlotIdentBuf, levelMaskBuf, levelListBuf, levelListBuf,
                                 nodeSplitsBuf, icSetsBuf, scanOrderBuf],
                       params: colP(SplitParams(numFeatures: UInt32(cols),
                                           numBins: UInt32(nBins), numNodes: 1,
                                           lambda: lambda,
                                           minChildHess: params.minChildHess,
                                           minSplitGain: params.minSplitGain,
                                           catSmooth: params.catSmooth,
                                           levelStart: 0,
                                           catL2: params.catL2,
                                           minDataPerGroup: Float(params.minDataPerGroup),
                                           maxCatThreshold: UInt32(params.maxCatThreshold),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep), spec: false),
                       grid: MTLSize(width: cols, height: 1, depth: 1),
                       threadgroup: tg1D)
            if !catIndex.isEmpty {
                e.dispatch("find_splits_cat",
                           buffers: [histPoolBuf, catIndexBuf, featMaskBuf, splitResBuf,
                                     statsBuf, nodeSlotIdentBuf, splitMaskBuf, levelMaskBuf, levelListBuf, levelListBuf,
                                 nodeSplitsBuf, icSetsBuf],
                           params: colP(splitParams(numNodes: 1, levelStart: 0), spec: false),
                           grid: MTLSize(width: catIndex.count, height: 1, depth: 1),
                           threadgroup: tg1D, threadgroupGrid: true)
            }
            e.dispatch("leaf_init",
                       buffers: [splitResBuf, histPoolBuf, lwOpenBuf, lwStateBuf,
                                 leafValuesBuf, coverBuf, boundsBuf, leafSegCountBuf,
                                 splitMaskBuf],
                       params: lwParams,
                       grid: MTLSize(width: 1, height: 1, depth: 1),
                       threadgroup: MTLSize(width: 1, height: 1, depth: 1))

            e.end()
            let fusedStep = rows <= 262_144      // every segment fits one group
            for _ in 1..<numLeaves {
                if fusedStep {
                    engine.dispatch(cb, "leaf_step",
                               buffers: [lwOpenBuf, lwStateBuf, histPoolBuf,
                                         nodeSplitsBuf, leafValuesBuf, catMaskBuf,
                                         gainsBuf, coverBuf, boundsBuf, monotoneBuf,
                                         leafMaskBuf, lwSpecBuf, lwSlotMapBuf, lwSegIOBuf,
                                         splitResBuf, binsBuf, orderABuf, orderBBuf,
                                         statsBuf, lwArgsBuild, lwArgsSub, lwArgsFind,
                                         splitMaskBuf, lwArgsFindCat],
                               params: lwParams,
                               grid: MTLSize(width: 1, height: 1, depth: 1),
                               threadgroup: tg1D, threadgroupGrid: true)
                    engine.dispatchIndirect(cb, histKernel,
                               buffers: [histBinsBuf, ghqBuf, orderABuf,
                                         lwSegIOBuf, lwSegIOBuf,
                                         histPoolBuf, activeMax, lwSlotMapBuf, accBuf, tileListBuf,
                                         featMapBuf],
                               params: HistParams(numSamples: UInt32(rows),
                                                  numFeatures: UInt32(cols),
                                                  numBins: UInt32(nBins), numNodes: 1,
                                                  samplesPerGroup: UInt32(lwSpg),
                                          wideStart: UInt32(plan.wideStart)),
                               indirect: lwArgsBuild, threadgroup: tg1D,
                               offsets: [0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0])
                    engine.dispatch(cb, "finalize_histograms",
                               buffers: [lwSegIOBuf, lwSlotMapBuf, accBuf,
                                         histPoolBuf, activeMax, buildMaskBuf, liveBinsBuf],
                               params: FinParams(numFeatures: UInt32(cols),
                                                 numBins: UInt32(nBins), numNodes: 1,
                                                 samplesPerGroup: UInt32(lwSpg), precise: preciseHess, numLive: UInt32(numLive)),
                               grid: MTLSize(width: liveSlots, height: 1, depth: 1),
                               threadgroup: tg1D, offsets: [4, 0, 0, 0, 0, 0, 0])
                    engine.dispatchIndirect(cb, "subtract_slot",
                               buffers: [histPoolBuf, lwSpecBuf, buildMaskBuf, liveBinsBuf],
                               params: lwParams,
                               indirect: lwArgsSub, threadgroup: tg1D)
                    engine.dispatchIndirect(cb, "find_splits",
                               buffers: [histPoolBuf, featFlagsBuf, featMaskBuf,
                                         monotoneBuf, splitResBuf, statsBuf, lwSlotMapBuf, levelMaskBuf, levelListBuf, lwSpecBuf,
                                 nodeSplitsBuf, icSetsBuf, scanOrderBuf],
                               params: colP(SplitParams(numFeatures: UInt32(cols),
                                                   numBins: UInt32(nBins), numNodes: 2,
                                                   lambda: lambda,
                                                   minChildHess: params.minChildHess,
                                                   minSplitGain: params.minSplitGain,
                                                   catSmooth: params.catSmooth,
                                                   levelStart: 1,
                                                   catL2: params.catL2,
                                                   minDataPerGroup: Float(params.minDataPerGroup),
                                                   maxCatThreshold: UInt32(params.maxCatThreshold),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep), spec: true),
                               indirect: lwArgsFind, threadgroup: tg1D)
                    if !catIndex.isEmpty {
                        engine.dispatchIndirect(cb, "find_splits_cat",
                                   buffers: [histPoolBuf, catIndexBuf, featMaskBuf, splitResBuf,
                                             statsBuf, lwSlotMapBuf, splitMaskBuf, levelMaskBuf, levelListBuf, lwSpecBuf,
                                 nodeSplitsBuf, icSetsBuf],
                                   params: colP(splitParams(numNodes: 2, levelStart: 1), spec: true),
                                   indirect: lwArgsFindCat, threadgroup: tg1D)
                    }
                    continue
                }
                engine.dispatch(cb, "leaf_pick_apply",
                           buffers: [lwOpenBuf, lwStateBuf, histPoolBuf,
                                     nodeSplitsBuf, leafValuesBuf, catMaskBuf,
                                     gainsBuf, coverBuf, boundsBuf, monotoneBuf,
                                     leafMaskBuf, lwSpecBuf, lwSlotMapBuf, lwSegIOBuf,
                                     splitResBuf, splitMaskBuf],
                           params: lwParams,
                           grid: MTLSize(width: 1, height: 1, depth: 1),
                           threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                engine.dispatch(cb, "partition_count",
                           buffers: [binsBuf, orderABuf, leafMaskBuf, groupLeftBuf,
                                     lwSpecBuf],
                           params: lwParams,
                           grid: MTLSize(width: maxSegGroups, height: 1, depth: 1),
                           threadgroup: tg1D, threadgroupGrid: true)
                engine.dispatch(cb, "partition_scan",
                           buffers: [groupLeftBuf, partTotalsBuf, lwSpecBuf],
                           params: lwParams,
                           grid: MTLSize(width: 1, height: 1, depth: 1),
                           threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                engine.dispatch(cb, "partition_scatter",
                           buffers: [binsBuf, orderABuf, leafMaskBuf, groupLeftBuf,
                                     partTotalsBuf, orderBBuf, lwSpecBuf],
                           params: lwParams,
                           grid: MTLSize(width: maxSegGroups, height: 1, depth: 1),
                           threadgroup: tg1D, threadgroupGrid: true)
                engine.dispatch(cb, "copy_region",
                           buffers: [orderBBuf, orderABuf, lwSpecBuf],
                           params: UInt32(0),
                           grid: rowGrid, threadgroup: tg1D)
                engine.dispatch(cb, histKernel,
                           buffers: [histBinsBuf, ghqBuf, orderABuf,
                                     lwSegIOBuf, lwSegIOBuf,
                                     histPoolBuf, activeMax, lwSlotMapBuf, accBuf, tileListBuf,
                                     featMapBuf],
                           params: HistParams(numSamples: UInt32(rows),
                                              numFeatures: UInt32(cols),
                                              numBins: UInt32(nBins), numNodes: 1,
                                              samplesPerGroup: UInt32(lwSpg),
                                          wideStart: UInt32(plan.wideStart)),
                           grid: MTLSize(width: maxSegGroups, height: activeTiles, depth: 1),
                           threadgroup: tg1D, threadgroupGrid: true,
                           offsets: [0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0])
                engine.dispatch(cb, "finalize_histograms",
                           buffers: [lwSegIOBuf, lwSlotMapBuf, accBuf,
                                     histPoolBuf, activeMax, buildMaskBuf, liveBinsBuf],
                           params: FinParams(numFeatures: UInt32(cols),
                                             numBins: UInt32(nBins), numNodes: 1,
                                             samplesPerGroup: UInt32(lwSpg), precise: preciseHess, numLive: UInt32(numLive)),
                           grid: MTLSize(width: liveSlots, height: 1, depth: 1),
                           threadgroup: tg1D, offsets: [4, 0, 0, 0, 0, 0, 0])
                engine.dispatch(cb, "subtract_slot",
                           buffers: [histPoolBuf, lwSpecBuf, buildMaskBuf, liveBinsBuf],
                           params: lwParams,
                           grid: MTLSize(width: liveSlots * histChannels, height: 1, depth: 1),
                           threadgroup: tg1D)
                engine.dispatch(cb, "find_splits",
                           buffers: [histPoolBuf, featFlagsBuf, featMaskBuf,
                                     monotoneBuf, splitResBuf, statsBuf, lwSlotMapBuf, levelMaskBuf, levelListBuf, lwSpecBuf,
                                 nodeSplitsBuf, icSetsBuf, scanOrderBuf],
                           params: colP(SplitParams(numFeatures: UInt32(cols),
                                               numBins: UInt32(nBins), numNodes: 2,
                                               lambda: lambda,
                                               minChildHess: params.minChildHess,
                                               minSplitGain: params.minSplitGain,
                                               catSmooth: params.catSmooth,
                                               levelStart: 0,
                                               catL2: params.catL2,
                                               minDataPerGroup: Float(params.minDataPerGroup),
                                               maxCatThreshold: UInt32(params.maxCatThreshold),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep), spec: true),
                           grid: MTLSize(width: cols, height: 2, depth: 1),
                           threadgroup: tg1D)
                if !catIndex.isEmpty {
                    engine.dispatch(cb, "find_splits_cat",
                               buffers: [histPoolBuf, catIndexBuf, featMaskBuf, splitResBuf,
                                         statsBuf, lwSlotMapBuf, splitMaskBuf, levelMaskBuf, levelListBuf, lwSpecBuf,
                                 nodeSplitsBuf, icSetsBuf],
                               params: colP(splitParams(numNodes: 2, levelStart: 0), spec: true),
                               grid: MTLSize(width: catIndex.count, height: 2, depth: 1),
                               threadgroup: tg1D, threadgroupGrid: true)
                }
            }

            e = engine.beginCompute(cb)
            e.dispatch("predict_tree_binned",
                       buffers: [binsBuf, predsBuf, nodeSplitsBuf,
                                 leafValuesBuf, catMaskBuf],
                       params: PredictParams(numSamples: UInt32(rows),
                                             maxDepth: UInt32(maxDepth),
                                             numBins: UInt32(nBins),
                                             predOffset: UInt32(classIdx * rows)),
                       grid: rowGrid, threadgroup: tg1D)
            if let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                e.dispatch("predict_tree_binned",
                           buffers: [vb, vp, nodeSplitsBuf, leafValuesBuf, catMaskBuf],
                           params: PredictParams(numSamples: UInt32(v.rows),
                                                 maxDepth: UInt32(maxDepth),
                                                 numBins: UInt32(nBins),
                                                 predOffset: UInt32(classIdx * v.rows)),
                           grid: MTLSize(width: v.rows, height: 1, depth: 1),
                           threadgroup: tg1D)
            }
            if leafRenewal {
                e.dispatch("assign_leaves",
                           buffers: [binsBuf, nodeSplitsBuf, catMaskBuf, leafIdxBuf],
                           params: PredictParams(numSamples: UInt32(rows),
                                                 maxDepth: UInt32(maxDepth),
                                                 numBins: UInt32(nBins),
                                                 predOffset: 0),
                           grid: rowGrid, threadgroup: tg1D)
            }
            e.end()
            cb.commit()

            if leafRenewal {
                try engine.wait(cb)
                let lvPtr = leafValuesBuf.contents()
                    .bindMemory(to: Float.self, capacity: totalNodes)
                let leafIdxPtr = leafIdxBuf.contents().bindMemory(to: Int32.self, capacity: rows)
                let step = max(1, rows / 262_144)
                var buckets = [Int: [Float]]()
                var i = 0
                while i < rows {
                    buckets[Int(leafIdxPtr[i]), default: []].append(labels[i] - predsPtr[i])
                    i += step
                }
                let deltaPtr = lwDeltaBuf.contents()
                    .bindMemory(to: Float.self, capacity: totalNodes)
                for n in 0..<totalNodes { deltaPtr[n] = 0 }
                var renewed = false
                for (leaf, res) in buckets where res.count >= 4 {
                    var r = res
                    r.sort()
                    let q = r[min(r.count - 1, Int(Float(r.count) * renewalQ))]
                    let bb = boundsPtr[leaf]
                    let renewedValue = lr * min(max(q, bb.x), bb.y)
                    if renewedValue != lvPtr[leaf] {
                        deltaPtr[leaf] = renewedValue - lvPtr[leaf]
                        lvPtr[leaf] = renewedValue
                        renewed = true
                    }
                }
                if renewed {
                    let cb2 = engine.queue.makeCommandBuffer()!
                    engine.dispatch(cb2, "predict_tree_binned",
                                    buffers: [binsBuf, predsBuf, nodeSplitsBuf,
                                              lwDeltaBuf, catMaskBuf],
                                    params: PredictParams(numSamples: UInt32(rows),
                                                          maxDepth: UInt32(maxDepth),
                                                          numBins: UInt32(nBins),
                                                          predOffset: 0),
                                    grid: rowGrid, threadgroup: tg1D)
                    if let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                        engine.dispatch(cb2, "predict_tree_binned",
                                        buffers: [vb, vp, nodeSplitsBuf,
                                                  lwDeltaBuf, catMaskBuf],
                                        params: PredictParams(numSamples: UInt32(v.rows),
                                                              maxDepth: UInt32(maxDepth),
                                                              numBins: UInt32(nBins),
                                                              predOffset: 0),
                                        grid: MTLSize(width: v.rows, height: 1, depth: 1),
                                        threadgroup: tg1D)
                    }
                    cb2.commit()
                    pending.append((t, cb2))
                } else {
                    pending.append((t, cb))
                }
            } else {
                pending.append((t, cb))
            }
        }

        var roundCB: MTLCommandBuffer?
        var roundTreeIds: [Int] = []
        // Custom objective: finish every queued tree (so the running scores
        // are current), call the user's function, upload (grad, hess) and
        // their maxima, which quantize_gradients and GOSS read.
        var customG = customGrad ? [Float](repeating: 0, count: rows) : []
        var customH = customGrad ? [Float](repeating: 0, count: rows) : []
        func applyCustomGradients() throws {
            guard let fn = gradFn else { return }
            try customG.withUnsafeMutableBufferPointer { g in
                try customH.withUnsafeMutableBufferPointer { h in
                    try fn(UnsafePointer(predsPtr), rows, g.baseAddress!, h.baseAddress!)
                }
            }
            let gh = ghBuf.contents().bindMemory(to: Float.self, capacity: rows * 2)
            var mg: Float = 0, mh: Float = 0, minH = Float.infinity
            for i in 0..<rows {
                let g = customG[i], h = customH[i]
                guard g.isFinite && h.isFinite && h >= 0 else {
                    throw MacBoostError.invalidInput(
                        "custom objective returned grad=\(g), hess=\(h) at row \(i); " +
                        "gradients must be finite and hessians finite and >= 0")
                }
                gh[2 * i] = g; gh[2 * i + 1] = h
                mg = max(mg, abs(g)); mh = max(mh, h); minH = min(minH, h)
            }
            // GOSS later reweights rows on the GPU, so hessians vary anyway.
            let constant = minH == mh && !params.goss
            preciseHess = constant ? 0 : 1
            histKernel = histName(!constant)
            let mx = maxGHBuf.contents().bindMemory(to: UInt32.self, capacity: 2)
            mx[0] = mg.bitPattern; mx[1] = mh.bitPattern
        }

        for t in 0..<totalTrees {
            let classIdx = t % K
            if dart && classIdx == 0 {
                // Gradients this round see the model without the dropped trees.
                t0 = Clock.now()
                try drainPending(keep: 0)
                dartDrop = dartSelect()
                try dartAdd(dartDrop.map { ($0, -1, 0) })
                timings.cpuDecide += Clock.since(t0)
            }
            if customGrad {
                t0 = Clock.now()
                try drainPending(keep: 0)
                try applyCustomGradients()
                timings.cpuDecide += Clock.since(t0)
            }
            if leafWise {
                t0 = Clock.now()
                try growLeafWiseTree(t: t, classIdx: classIdx)
                timings.gpuLevels += Clock.since(t0)
            }
            if !leafWise {
            let k = t % pipelineDepth
            let nodeSplitsBuf = nodeSplitsBufs[k]
            let leafValuesBuf = leafValuesBufs[k]
            let catMaskBuf = catMaskBufs[k]
            let gainsBuf = gainsBufs[k]
            let coverBuf = coverBufs[k]
            let featMaskBuf = featMaskBufs[colsampling ? k : 0]
            let levelMaskBuf = levelMaskBufs[colLevelsActive ? k : 0]
            let levelListBuf = levelListBufs[colLevelsActive ? k : 0]
            // Encode the ENTIRE tree as one command buffer: gradients,
            // quantisation, then per level scatter -> histograms ->
            // subtraction -> split search -> GPU split decisions, and finally
            // partition + leaf application. No CPU round-trips inside a tree;
            // level sizes the CPU cannot know are handled by decide_splits
            // writing the next level's indirect dispatch arguments.
            t0 = Clock.now()
            // Multiclass: all K trees of a round share one command buffer
            // (commits are costly at small row counts). Consecutive
            // dispatches share compute encoders too, broken only where an
            // indirect dispatch needs its arguments written by an earlier
            // encoder (init/goss -> level 0, decide(d) -> level d+1).
            let cb: MTLCommandBuffer
            if K > 1, let rc = roundCB {
                cb = rc
            } else {
                cb = engine.queue.makeCommandBuffer()!
                roundCB = cb
            }
            var e = engine.beginCompute(cb)
            if !customGrad { e.zero(maxGHBuf, length: 8) }
            e.zero(statsBuf, length: totalNodes * 16)
            if multiclass {
                if classIdx == 0 {
                    e.dispatch("copy_floats", buffers: [predsBuf, roundPredsBuf],
                               params: UInt32(rows * K),
                               grid: MTLSize(width: rows * K, height: 1, depth: 1), threadgroup: tg1D)
                }
                e.dispatch("compute_gradients_multiclass",
                                buffers: [roundPredsBuf, labelsBuf, weightsBuf, ghBuf, maxGHBuf],
                                params: GradMCParams(numSamples: UInt32(rows),
                                                     numClasses: UInt32(K),
                                                     classIndex: UInt32(classIdx),
                                                     hasWeights: hasWeights),
                                grid: rowGrid, threadgroup: tg1D)
            } else if let rk = rankGPU {
                encodeRankGradients(e, rk)
            } else if !customGrad {
                let aux: Float
                switch params.objective {
                case .binaryLogistic: aux = params.scalePosWeight
                case .tweedie: aux = params.tweedieVariancePower
                default: aux = 0
                }
                e.dispatch("compute_gradients",
                                buffers: [predsBuf, labelsBuf, weightsBuf, ghBuf, maxGHBuf],
                                params: GradParams(numSamples: UInt32(rows),
                                                   objective: params.objective.rawValue,
                                                   alpha: params.alpha, aux: aux,
                                                   hasWeights: hasWeights,
                                              offset: UInt32(classIdx * rows)),
                                grid: rowGrid, threadgroup: tg1D)
            }
            if colsampling {
                let maskPtr = featMaskBuf.contents().bindMemory(to: UInt8.self, capacity: cols)
                var rng = SplitMix64(seed: 0xC0150001 &+ UInt64(t) &* 0x9E3779B97F4A7C15 &+ seedMix)
                var any = false
                for f in 0..<cols {
                    let keep: UInt8 = maskBase[f] == 1
                        && rng.uniform() < params.featureFraction ? 1 : 0
                    maskPtr[f] = keep
                    any = any || keep == 1
                }
                if !any {
                    let candidates = (0..<cols).filter { maskBase[$0] == 1 }
                    maskPtr[candidates[Int(rng.next() % UInt64(candidates.count))]] = 1
                }
            }
            if colLevelsActive {
                if colsampling {
                    fillLevelMasks(k: k, t: t, treeMask: featMaskBuf.contents().bindMemory(to: UInt8.self, capacity: cols))
                } else {
                    maskBase.withUnsafeBufferPointer { fillLevelMasks(k: k, t: t, treeMask: $0.baseAddress!) }
                }
            }
            let planIdx = colsampling ? k : 0
            let plan = colsampling ? fillBuildPlan(k) : staticPlan
            let activeTiles = plan.tiles
            let tileListBuf = tileListBufs[planIdx], buildMaskBuf = buildMaskBufs[planIdx]
            let featMapBuf = featMapBufs[planIdx]
            let histBinsBuf = plan.compact ? compactBuf! : (lanes == .wide ? binsBuf : packedBins())
            e.dispatch("init_tree",
                            buffers: [segStartL[0], buildCountL[0], activeTotalL[0],
                                      numDeriveBuf, histArgsL[0], routeArgsL[0], boundsBuf],
                            params: InitParams(rows: UInt32(rows),
                                               samplesPerGroup: UInt32(samplesPerGroup),
                                               numTiles: UInt32(activeTiles)),
                            grid: MTLSize(width: 1, height: 1, depth: 1),
                            threadgroup: MTLSize(width: 1, height: 1, depth: 1))
            if plan.compact {
                e.dispatch(packKernel, buffers: [binsBuf, compactBuf!, featMapBuf],
                           params: CompactParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                 numBins: UInt32(nBins),
                                                 wideStart: UInt32(plan.wideStart)),
                           grid: MTLSize(width: rows, height: activeTiles, depth: 1),
                           threadgroup: tg1D)
            }
            gossActive = params.goss && t >= gossWarmup
            let bagging = params.subsample < 1
            let samplingActive = gossActive || bagging
            treeSampled = samplingActive
            if samplingActive {
                e.zero(gossCursorBuf, length: 4)
                e.zero(maxWGHBuf, length: 8)
                if gossActive {
                    e.zero(gossBucketsBuf, length: 1024 * 4)
                    e.dispatch("goss_grad_hist",
                                    buffers: [ghBuf, maxGHBuf, gossBucketsBuf],
                                    params: UInt32(rows), grid: rowGrid, threadgroup: tg1D)
                    e.dispatch("goss_threshold",
                                    buffers: [gossBucketsBuf, maxGHBuf, gossThresholdBuf],
                                    params: UInt32(Float(rows) * params.gossTopRate),
                                    grid: MTLSize(width: 1, height: 1, depth: 1),
                                    threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                } else {
                    // Bagging: topCount=0 puts the threshold at max|g|, so
                    // (near-)everything goes through the hashed uniform
                    // keep-test at rate `subsample`, all with weight 1.
                    e.dispatch("goss_threshold",
                                    buffers: [gossBucketsBuf, maxGHBuf, gossThresholdBuf],
                                    params: UInt32(0),
                                    grid: MTLSize(width: 1, height: 1, depth: 1),
                                    threadgroup: MTLSize(width: 1, height: 1, depth: 1))
                }
                let otherProb = gossActive
                    ? params.gossOtherRate / (1 - params.gossTopRate)
                    : params.subsample
                e.dispatch("goss_select",
                                buffers: [ghBuf, gossThresholdBuf, orderBBuf,
                                          gossCursorBuf, maxWGHBuf],
                                params: GossParams(numSamples: UInt32(rows),
                                                   treeSeed: UInt32(t / K &+ 1) ^ UInt32(truncatingIfNeeded: seedMix),
                                                   otherProb: otherProb,
                                                   weight: gossActive ? gossWeight : 1),
                                grid: rowGrid, threadgroup: tg1D)
                e.dispatch("goss_finalize",
                                buffers: [gossCursorBuf, buildCountL[0], activeTotalL[0],
                                          histArgsL[0], routeArgsL[0]],
                                params: GossFinalizeParams(
                                    samplesPerGroup: UInt32(samplesPerGroup),
                                    numTiles: UInt32(activeTiles)),
                                grid: MTLSize(width: 1, height: 1, depth: 1),
                                threadgroup: MTLSize(width: 1, height: 1, depth: 1))
            }
            e.dispatch("quantize_gradients",
                            buffers: [ghBuf, samplingActive ? maxWGHBuf : maxGHBuf, ghqBuf],
                            params: QuantParams(numSamples: UInt32(rows), precise: preciseHess),
                            grid: rowGrid, threadgroup: tg1D)

            func encodeRoute(_ d: Int, terminal: Bool) {
                e.dispatchIndirect("route_samples",
                                        buffers: [orderBuf(d),
                                                  terminal ? orderBuf(d) : orderBuf(d + 1),
                                                  segStartL[d],
                                                  terminal ? segCursorL[d] : segCursorL[d + 1],
                                                  activeTotalL[d], nodeSplitsBuf, leafValuesBuf,
                                                  catMaskBuf, binsBuf, predsBuf],
                                        params: RouteParams(levelStart: UInt32((1 << d) - 1),
                                                            numLevel: UInt32(1 << d),
                                                            numSamples: UInt32(rows),
                                                            numBins: UInt32(nBins),
                                                            terminal: terminal ? 1 : 0,
                                                            apply: (treeSampled || leafRenewal) ? 0 : 1,
                                                            predOffset: UInt32(classIdx * rows)),
                                        indirect: routeArgsL[d], threadgroup: tg1D)
            }

            for d in 0..<maxDepth {
                let levelStart = (1 << d) - 1
                let numLevel = 1 << d
                e.end()
                e = engine.beginCompute(cb)
                if d > 0 {
                    encodeRoute(d - 1, terminal: false)
                    swap(&histCurBuf, &histPrevBuf)
                }
                // No pre-zeroing pass: single-group nodes are written densely
                // and multi-group nodes by finalize_histograms.
                e.dispatchIndirect(histKernel,
                                        buffers: [histBinsBuf, ghqBuf, orderBuf(d),
                                                  segStartL[d], buildCountL[d], histCurBuf,
                                                  samplingActive ? maxWGHBuf : maxGHBuf,
                                                  nodeSlotIdentBuf, accBuf, tileListBuf,
                                                  featMapBuf],
                                        params: HistParams(numSamples: UInt32(rows),
                                                           numFeatures: UInt32(cols),
                                                           numBins: UInt32(nBins),
                                                           numNodes: UInt32(numLevel),
                                                           samplesPerGroup: UInt32(samplesPerGroup),
                                          wideStart: UInt32(plan.wideStart)),
                                        indirect: histArgsL[d], threadgroup: tg1D)
                e.dispatch("finalize_histograms",
                           buffers: [buildCountL[d], nodeSlotIdentBuf, accBuf, histCurBuf,
                                     samplingActive ? maxWGHBuf : maxGHBuf, buildMaskBuf, liveBinsBuf],
                           params: FinParams(numFeatures: UInt32(cols), numBins: UInt32(nBins),
                                             numNodes: UInt32(numLevel),
                                             samplesPerGroup: UInt32(samplesPerGroup), precise: preciseHess, numLive: UInt32(numLive)),
                           grid: MTLSize(width: liveSlots, height: numLevel, depth: 1),
                           threadgroup: tg1D)
                if d > 0 {
                    let sliceLen = cols * nBins * histChannels
                    e.dispatch("subtract_histograms",
                                    buffers: [histPrevBuf, histCurBuf, deriveMapBuf, numDeriveBuf,
                                              buildMaskBuf, liveBinsBuf],
                                    params: SubParams(sliceLen: UInt32(sliceLen),
                                                      featStride: UInt32(nBins * histChannels),
                                                      numLive: UInt32(numLive)),
                                    grid: MTLSize(width: liveSlots * histChannels,
                                                  height: numLevel / 2, depth: 1),
                                    threadgroup: tg1D)
                }
                let simdSplits = simdSplitsAt(numLevel)
                e.dispatch(simdSplits ? "find_splits_simd" : "find_splits",
                                buffers: [histCurBuf, featFlagsBuf, featMaskBuf,
                                          monotoneBuf, splitResBuf, statsBuf,
                                          nodeSlotIdentBuf, levelMaskBuf, levelListBuf, levelListBuf,
                                 nodeSplitsBuf, icSetsBuf] + (simdSplits ? [] : [scanOrderBuf]),
                                params: colP(SplitParams(numFeatures: UInt32(cols),
                                                    numBins: UInt32(nBins),
                                                    numNodes: UInt32(numLevel),
                                                    lambda: lambda,
                                                    minChildHess: params.minChildHess,
                                                    minSplitGain: params.minSplitGain,
                                                    catSmooth: params.catSmooth,
                                                    levelStart: UInt32(levelStart),
                                                    catL2: params.catL2,
                                                    minDataPerGroup: Float(params.minDataPerGroup),
                                                    maxCatThreshold: UInt32(params.maxCatThreshold),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep), spec: false),
                                grid: MTLSize(width: simdSplits ? cols * 32 : cols,
                                              height: numLevel, depth: 1),
                                threadgroup: tg1D)
                if !catIndex.isEmpty {
                    e.dispatch("find_splits_cat",
                               buffers: [histCurBuf, catIndexBuf, featMaskBuf, splitResBuf,
                                         statsBuf, nodeSlotIdentBuf, splitMaskBuf, levelMaskBuf, levelListBuf, levelListBuf,
                                 nodeSplitsBuf, icSetsBuf],
                               params: colP(splitParams(numNodes: numLevel, levelStart: levelStart), spec: false),
                               grid: MTLSize(width: catIndex.count, height: numLevel, depth: 1),
                               threadgroup: tg1D, threadgroupGrid: true)
                }
                let nextLevel = min(d + 1, maxDepth - 1)
                e.dispatch("decide_splits",
                                buffers: [splitResBuf, histCurBuf, nodeSplitsBuf, leafValuesBuf,
                                          catMaskBuf, statsBuf,
                                          segStartL[nextLevel], segCursorL[nextLevel],
                                          buildCountL[nextLevel], deriveMapBuf, numDeriveBuf,
                                          activeTotalL[nextLevel], histArgsL[nextLevel],
                                          routeArgsL[nextLevel], gainsBuf,
                                          boundsBuf, monotoneBuf, splitMaskBuf],
                                params: DecideParams(levelStart: UInt32(levelStart),
                                                     numLevel: UInt32(numLevel),
                                                     numFeatures: UInt32(cols),
                                                     numBins: UInt32(nBins),
                                                     numTiles: UInt32(activeTiles),
                                                     samplesPerGroup: UInt32(samplesPerGroup),
                                                     isLastLevel: d == maxDepth - 1 ? 1 : 0,
                                                     lambda: lambda,
                                                     learningRate: lr,
                                                     minSplitGain: params.minSplitGain,
                                                     catSmooth: params.catSmooth,
                                                     minDataPerGroup: Float(params.minDataPerGroup),
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep),
                                grid: MTLSize(width: tgSize, height: 1, depth: 1),
                                threadgroup: tg1D)
            }

            // Deepest level: mark leaves, then the terminal route applies
            // every remaining sample's leaf value to its prediction.
            e.end()
            e = engine.beginCompute(cb)
            e.dispatch("final_leaves",
                            buffers: [nodeSplitsBuf, leafValuesBuf, statsBuf, boundsBuf],
                            params: FinalParams(lastStart: UInt32((1 << maxDepth) - 1),
                                                numLast: UInt32(1 << maxDepth),
                                                lambda: lambda, learningRate: lr,
                                alpha: params.regAlpha, maxDelta: params.maxDeltaStep),
                            grid: MTLSize(width: 1 << maxDepth, height: 1, depth: 1),
                            threadgroup: tg1D)
            e.dispatch("copy_cover",
                            buffers: [statsBuf, coverBuf],
                            params: UInt32(totalNodes),
                            grid: MTLSize(width: totalNodes, height: 1, depth: 1),
                            threadgroup: tg1D)
            encodeRoute(maxDepth - 1, terminal: true)
            if leafRenewal {
                e.dispatch("assign_leaves",
                                buffers: [binsBuf, nodeSplitsBuf, catMaskBuf, leafIdxBuf],
                                params: PredictParams(numSamples: UInt32(rows),
                                                      maxDepth: UInt32(maxDepth),
                                                      numBins: UInt32(nBins),
                                                      predOffset: 0),
                                grid: rowGrid, threadgroup: tg1D)
            }
            if samplingActive && !leafRenewal {
                // Sampling means routed leaf application only covered kept
                // rows; walk the finished tree for EVERY row instead.
                e.dispatch("predict_tree_binned",
                                buffers: [binsBuf, predsBuf, nodeSplitsBuf,
                                          leafValuesBuf, catMaskBuf],
                                params: PredictParams(numSamples: UInt32(rows),
                                                      maxDepth: UInt32(maxDepth),
                                                      numBins: UInt32(nBins),
                                                      predOffset: UInt32(classIdx * rows)),
                                grid: rowGrid, threadgroup: tg1D)
            }
            if !leafRenewal, let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                e.dispatch("predict_tree_binned",
                                buffers: [vb, vp, nodeSplitsBuf, leafValuesBuf, catMaskBuf],
                                params: PredictParams(numSamples: UInt32(v.rows),
                                                      maxDepth: UInt32(maxDepth),
                                                      numBins: UInt32(nBins),
                                                      predOffset: UInt32(classIdx * v.rows)),
                                grid: MTLSize(width: v.rows, height: 1, depth: 1),
                                threadgroup: tg1D)
            }
            let roundEnd = K == 1 || classIdx == K - 1 || t + 1 == totalTrees
            if asyncEval && roundEnd, let v = valid, let vp = validPredsBuf {
                e.dispatch("copy_floats", buffers: [vp, evalSnaps[(t / K + 1) % evalRing]],
                           params: UInt32(v.rows * K),
                           grid: MTLSize(width: v.rows * K, height: 1, depth: 1), threadgroup: tg1D)
                pendingEvals.append((t / K + 1, cb))
            }
            e.end()
            if roundEnd {
                cb.commit()
                roundCB = nil
            }
            if leafRenewal {
                try engine.wait(cb)
                // Per-leaf residual quantiles from a stride subsample.
                let leafIdxPtr = leafIdxBuf.contents().bindMemory(to: Int32.self, capacity: rows)
                let lvPtr = leafValuesBuf.contents().bindMemory(to: Float.self, capacity: totalNodes)
                let step = max(1, rows / 262_144)
                var buckets = [Int: [Float]]()
                var i = 0
                while i < rows {
                    let leaf = Int(leafIdxPtr[i])
                    buckets[leaf, default: []].append(labels[i] - predsPtr[i])
                    i += step
                }
                for (leaf, var res) in buckets where res.count >= 4 {
                    res.sort()
                    let q = res[min(res.count - 1, Int(Float(res.count) * renewalQ))]
                    let bb = boundsPtr[leaf]
                    lvPtr[leaf] = lr * min(max(q, bb.x), bb.y)
                }
                // Apply renewed leaves to train preds (+ valid) in a second
                // command buffer.
                let cb2 = engine.queue.makeCommandBuffer()!
                engine.dispatch(cb2, "predict_tree_binned",
                                buffers: [binsBuf, predsBuf, nodeSplitsBuf,
                                          leafValuesBuf, catMaskBuf],
                                params: PredictParams(numSamples: UInt32(rows),
                                                      maxDepth: UInt32(maxDepth),
                                                      numBins: UInt32(nBins),
                                                      predOffset: 0),
                                grid: rowGrid, threadgroup: tg1D)
                if let v = valid, let vb = validBinsBuf, let vp = validPredsBuf {
                    engine.dispatch(cb2, "predict_tree_binned",
                                    buffers: [vb, vp, nodeSplitsBuf, leafValuesBuf, catMaskBuf],
                                    params: PredictParams(numSamples: UInt32(v.rows),
                                                          maxDepth: UInt32(maxDepth),
                                                          numBins: UInt32(nBins),
                                                          predOffset: 0),
                                    grid: MTLSize(width: v.rows, height: 1, depth: 1),
                                    threadgroup: tg1D)
                }
                cb2.commit()
                pending.append((t, cb2))
            } else if K == 1 {
                pending.append((t, cb))
            } else {
                roundTreeIds.append(t)
                if roundEnd {
                    for tt in roundTreeIds { pending.append((tt, cb)) }
                    roundTreeIds.removeAll()
                }
            }
            timings.gpuLevels += Clock.since(t0)
            }

            let isLast = t + 1 == totalTrees
            let roundDone = (t + 1) % K == 0
            let round = (t + 1) / K
            let logNow = evalEvery > 0 && roundDone && (round % evalEvery == 0 || isLast)
            let needAll = (valid != nil && roundDone && !asyncEval) || logNow || isLast
                || (dart && roundDone)
            t0 = Clock.now()
            try drainPending(keep: needAll ? 0 : pipelineDepth - 1)
            if dart && roundDone {
                // XGBoost Dart::NormalizeTrees for the K trees just added.
                let newIdx = Array((dartWeights.count)..<(trees.count - initTreeCount))
                // lr = eta even with K trees per round (XGBoost 3.4's
                // weight_drop for multi:softprob: new trees 1 / (k + eta)).
                let lrD = params.learningRate
                let k = Float(dartDrop.count)
                var factor: Float = 1, wNew: Float = 1
                if !dartDrop.isEmpty {
                    factor = params.dartNormalizeForest ? Float(1.0 / (1.0 + Double(lrD)))
                                                        : Float(Double(k) / (Double(k) + Double(lrD)))
                    wNew = params.dartNormalizeForest ? factor : Float(1.0 / (Double(k) + Double(lrD)))
                    // Train preds lack the dropped trees; valid preds still
                    // hold them at their old weight. New trees went in at 1.
                    try dartAdd(dartDrop.map { ($0, factor, factor - 1) }
                            + newIdx.map { ($0, wNew - 1, wNew - 1) })
                    for j in dartDrop {
                        dartWeights[j] *= factor
                        let g = initTreeCount + j
                        trees[g].leaf = trees[g].leaf.map { $0 * factor }
                    }
                    for j in newIdx {
                        let g = initTreeCount + j
                        trees[g].leaf = trees[g].leaf.map { $0 * wNew }
                    }
                }
                dartWeights += [Float](repeating: wNew, count: newIdx.count)
                dartDrop.removeAll()
            }
            timings.cpuDecide += Clock.since(t0)

            t0 = Clock.now()
            var line: String?
            if logNow {
                // Train line keeps the built-in metric; a custom metric is
                // evaluated on the validation set only.
                // Multi-target: the metric over all rows x targets (XGBoost).
                let m = multiclass
                    ? multiclassLogloss(predsPtr: predsPtr, labels: labels, rows: rows, K: K)
                    : trainMetric(predsPtr: predsPtr, labels: labels, rows: rows * K)
                line = String(format: "[%4d] train-%@: %.5f", round,
                              multiclass ? EvalMetric.multiLogloss.rawValue : builtinMetricName, m)
            }
            // Score finished rounds: this one (sync), or every snapshot the
            // GPU has completed, oldest first (async; forced once the ring
            // is about to wrap, or when this round must be logged / is last).
            var toScore: [(round: Int, buf: MTLBuffer)] = []
            if let vp = validPredsBuf, roundDone {
                if asyncEval {
                    while let f = pendingEvals.first,
                          needAll || pendingEvals.count >= evalRing - 1
                            || f.cb.status == .completed {
                        try engine.wait(f.cb)
                        toScore.append((f.round, evalSnaps[f.round % evalRing]))
                        pendingEvals.removeFirst()
                    }
                } else {
                    toScore.append((round, vp))
                }
            }
            var stopped = false
            for (r, buf) in toScore {
                guard let v = valid else { break }
                let vpPtr = buf.contents().bindMemory(to: Float.self, capacity: v.rows * K)
                let vm = try customMetric.map { try $0.fn(UnsafePointer(vpPtr), v.rows * K) }
                    ?? (multiclass
                        ? multiclassLogloss(predsPtr: vpPtr, labels: v.labels, rows: v.rows, K: K)
                        : evalMetric(predsPtr: vpPtr, labels: v.labels, rows: v.rows * K,
                                     groupPtr: validGroupPtr, groupWeights: v.groupWeights,
                                     segments: v.segments))
                evalHistory.append(vm)
                if metricHigherIsBetter ? vm > bestMetric : vm < bestMetric {
                    bestMetric = vm; bestIter = r; staleRounds = 0
                } else {
                    staleRounds += 1
                }
                if logNow && r == round { line! += String(format: "   valid-%@: %.5f", metricName, vm) }
                if earlyStoppingRounds > 0 && staleRounds >= earlyStoppingRounds {
                    if let l = line, r == round { progress?(l) }
                    progress?(String(format: "early stopping at iteration %d (best: %d, valid-%@ %.5f)",
                                     r, bestIter, metricName, bestMetric))
                    stopped = true
                    break
                }
            }
            if stopped {
                // Async: later rounds may be in flight; finish them (their
                // trees are dropped with the rest past bestIter).
                try drainPending(keep: 0)
                pendingEvals.removeAll()
                timings.finalize += Clock.since(t0)
                break
            }
            if let l = line { progress?(l) }
            timings.finalize += Clock.since(t0)
        }

        if valid != nil {
            bestIteration = bestIter
            if earlyStoppingRounds > 0 && trees.count > initTreeCount + bestIter * K {
                trees.removeSubrange((initTreeCount + bestIter * K)...)
            }
        }

        // Trees without a single split, on labels that vary, are a model that
        // predicts a constant: worth a word, whatever the reason.
        if initTreeCount == 0, !trees.isEmpty, trees.allSatisfy({ $0.feature[0] < 0 }),
           labels.min() != labels.max() {
            let w = "no tree has a split although the labels vary, so the model predicts a "
                + "constant (is the regularisation too strong for the data, e.g. "
                + "min_child_weight or gamma, or do the features not vary?)"
            fitWarnings.append(w)
            progress?(w)
        }

        forestCache = nil
        timings.total = Clock.since(tTotal)
        engine.profiler?.write(extra: [
            "rows": rows, "cols": cols, "trees": trees.count - initTreeCount,
            "max_depth": maxDepth, "num_leaves": numLeaves, "total_s": timings.total])
        return timings
    }

    private var effectiveMetric: EvalMetric {
        guard params.metric == .auto else { return params.metric }
        switch params.objective {
        case .regression, .huber: return .rmse
        case .mae: return .mae
        case .quantile: return .pinball
        case .binaryLogistic: return .logloss
        case .poisson: return .poisson
        case .tweedie: return .tweedie
        case .multiclass: return .multiLogloss
        case .rankPairwise, .rankNDCG: return .ndcg
        case .rankMAP: return .map
        }
    }

    private var metricHigherIsBetter: Bool {
        customMetric == nil && [.auc, .ndcg, .map, .corr, .spearman].contains(effectiveMetric)
    }

    private var builtinMetricName: String {
        let m = effectiveMetric
        if m == .ndcg || m == .map { return "\(m.rawValue)@\(params.metricTopK ?? params.rankTopK)" }
        return m.rawValue
    }
    private var metricName: String { customMetric?.name ?? builtinMetricName }

    var rankConfig: RankConfig {
        RankConfig(kind: params.objective == .rankMAP ? .map
                       : params.objective == .rankNDCG ? .ndcg : .pairwise,
                   topK: params.rankTopK, expGain: params.ndcgExpGain,
                   scoreNormalization: params.rankScoreNormalization,
                   normalization: params.rankNormalization)
    }
    /// Name of the validation metric recorded in `evalHistory`.
    public var evalMetricName: String {
        customMetric?.name ?? (params.objective == .multiclass ? EvalMetric.multiLogloss.rawValue : metricName)
    }

    /// Labels must be finite; binary logistic requires 0/1; poisson and
    /// tweedie require non-negative labels; multiclass requires class ids.
    /// Fast path: one vectorised scan, with a per-row pass only to localise
    /// an error.
    func validateLabels(_ labels: [Float]) throws {
        let logistic = params.objective == .binaryLogistic
        let nonNegative = params.objective.usesLogLink
        let multiclass = params.objective == .multiclass
        let K = Float(params.numClasses)
        if params.objective.isRanking {
            let binary = params.objective == .rankMAP
            let intGain = params.objective == .rankNDCG && params.ndcgExpGain
            for (i, v) in labels.enumerated() {
                guard v.isFinite && v >= 0 else {
                    throw MacBoostError.invalidInput(
                        "label at row \(i) is \(v); ranking labels must be finite and >= 0")
                }
                if binary && v != 0 && v != 1 {
                    throw MacBoostError.invalidInput(
                        "label at row \(i) is \(v); rank:map requires labels in {0, 1}")
                }
                if intGain && (v != v.rounded() || v > 31) {
                    throw MacBoostError.invalidInput(
                        "label at row \(i) is \(v); rank:ndcg with exponential gain needs " +
                        "integer labels <= 31 (or ndcg_exp_gain=false)")
                }
            }
            return
        }
        var suspicious = false
        labels.withUnsafeBufferPointer { lp in
            var ok = true
            for i in 0..<lp.count {
                let v = lp[i]
                ok = ok && v.isFinite
                if logistic { ok = ok && (v == 0 || v == 1) }
                if nonNegative { ok = ok && v >= 0 }
                if multiclass {
                    ok = ok && v >= 0 && v < K && v.rounded(.toNearestOrEven) == v
                }
            }
            suspicious = !ok
        }
        guard suspicious else { return }
        for (i, v) in labels.enumerated() {
            if !v.isFinite {
                throw MacBoostError.invalidInput("label at row \(i) is \(v); labels must be finite")
            }
            if logistic && v != 0 && v != 1 {
                throw MacBoostError.invalidInput(
                    "label at row \(i) is \(v); binary objective requires labels in {0, 1}")
            }
            if nonNegative && v < 0 {
                throw MacBoostError.invalidInput(
                    "label at row \(i) is \(v); \(params.objective) requires labels >= 0")
            }
            if multiclass {
                let r = v.rounded(.toNearestOrEven)
                if r != v || r < 0 || Int(r) >= params.numClasses {
                    throw MacBoostError.invalidInput(
                        "label at row \(i) is \(v); multiclass requires integer labels " +
                        "in 0..<\(params.numClasses)")
                }
            }
        }
    }

    /// Cheap guard against the most common data bug: a feature column that
    /// IS the label (or a prior prediction of it) left in X. Checks
    /// |correlation| on a small subsample — costs microseconds, catches the
    /// mistake neither LightGBM nor XGBoost warns about.
    private func checkLabelLeakage(_ X: MatrixView, rows: Int, cols: Int, labels: [Float],
                                   progress: ((String) -> Void)?) {
        let step = max(1, rows / 4096)
        var idx = [Int]()
        var i = 0
        while i < rows { idx.append(i); i += step }
        guard idx.count >= 50 else { return }

        var ym = 0.0
        for i in idx { ym += Double(labels[i]) }
        ym /= Double(idx.count)

        for f in 0..<cols {
            var sxy = 0.0, sxx = 0.0, syy = 0.0, xm = 0.0
            var n = 0
            for i in idx where X.value(i, f).isFinite {
                xm += Double(X.value(i, f)); n += 1
            }
            guard n >= 50 else { continue }
            xm /= Double(n)
            for i in idx {
                let x = Double(X.value(i, f))
                guard x.isFinite else { continue }
                let dx = x - xm, dy = Double(labels[i]) - ym
                sxy += dx * dy; sxx += dx * dx; syy += dy * dy
            }
            guard sxx > 0 && syy > 0 else { continue }
            let r = sxy / (sxx.squareRoot() * syy.squareRoot())
            if abs(r) > 0.999 {
                let name = featureNames?.indices.contains(f) == true ? featureNames![f] : "\(f)"
                let w = String(format: "[MacBoost] [Warning] feature %@ correlates with the " +
                               "label at |r|=%.4f on a subsample — possible target leakage " +
                               "(is the label or a prediction included in X?)", name, abs(r))
                fitWarnings.append(w)
                progress?(w)
            }
        }
    }

    func validateCategoricals(_ X: MatrixView, rows: Int, cols: Int) throws {
        let dataBins = params.numBins - 1
        for f in params.categoricalFeatures {
            guard f >= 0 && f < cols else {
                throw MacBoostError.internalError("categorical feature index \(f) out of range")
            }
            for i in 0..<rows {
                let v = X.value(i, f)
                if v.isNaN { continue }
                let c = v.rounded(.toNearestOrEven)
                if c < 0 || Int(c) >= dataBins {
                    throw MacBoostError.categoricalOutOfRange(feature: f, value: v,
                                                              maxCategories: dataBins)
                }
            }
        }
    }

    private func multiclassLogloss(predsPtr: UnsafePointer<Float>, labels: [Float],
                                   rows: Int, K: Int) -> Float {
        var s = 0.0
        for i in 0..<rows {
            var m = -Double.infinity
            for k in 0..<K { m = max(m, Double(predsPtr[k * rows + i])) }
            var sum = 0.0
            for k in 0..<K { sum += exp(Double(predsPtr[k * rows + i]) - m) }
            let c = Int(labels[i])
            let logp = Double(predsPtr[c * rows + i]) - m - log(sum)
            s -= logp
        }
        return Float(s / Double(rows))
    }

    private func trainMetric(predsPtr: UnsafeMutablePointer<Float>, labels: [Float], rows: Int) -> Float {
        labels.withUnsafeBufferPointer { lp in
            evalMetricRaw(predsPtr: predsPtr, labelsPtr: lp.baseAddress!, rows: rows,
                          groupPtr: trainGroupPtr, groupWeights: queryGroupWeights)
        }
    }

    private func evalMetric(predsPtr: UnsafeMutablePointer<Float>, labels: [Float], rows: Int,
                            groupPtr: [Int], groupWeights: [Float]?, segments: [Int32]? = nil) -> Float {
        labels.withUnsafeBufferPointer { lp in
            evalMetricRaw(predsPtr: predsPtr, labelsPtr: lp.baseAddress!, rows: rows,
                          groupPtr: groupPtr, groupWeights: groupWeights, segments: segments)
        }
    }

    /// Pearson correlation, or Spearman (average ranks for ties), of rows
    /// `idx`; nil when either side is constant.
    static func correlation(_ p: UnsafePointer<Float>, _ y: UnsafePointer<Float>, _ idx: [Int],
                            spearman: Bool) -> Double? {
        let n = idx.count
        guard n >= 2 else { return nil }
        func ranks(_ v: UnsafePointer<Float>) -> [Double] {
            let ord = idx.indices.sorted { v[idx[$0]] < v[idx[$1]] }
            var r = [Double](repeating: 0, count: n)
            var i = 0
            while i < n {
                var j = i
                while j + 1 < n && v[idx[ord[j + 1]]] == v[idx[ord[i]]] { j += 1 }
                let avg = Double(i + j) / 2
                for k in i...j { r[ord[k]] = avg }
                i = j + 1
            }
            return r
        }
        let a: [Double] = spearman ? ranks(p) : idx.map { Double(p[$0]) }
        let b: [Double] = spearman ? ranks(y) : idx.map { Double(y[$0]) }
        let ma = a.reduce(0, +) / Double(n), mb = b.reduce(0, +) / Double(n)
        var sab = 0.0, saa = 0.0, sbb = 0.0
        for k in 0..<n {
            let da = a[k] - ma, db = b[k] - mb
            sab += da * db; saa += da * da; sbb += db * db
        }
        guard saa > 0 && sbb > 0 else { return nil }
        return sab / (saa * sbb).squareRoot()
    }

    /// Mean per-segment correlation (or the whole set's without segments).
    static func segmentCorrelation(_ p: UnsafePointer<Float>, _ y: UnsafePointer<Float>, rows: Int,
                               segments: [Int32]?, spearman: Bool) -> Float {
        guard let segments, segments.count == rows else {
            return Float(correlation(p, y, Array(0..<rows), spearman: spearman) ?? 0)
        }
        let nSegments = Int(segments.max() ?? 0) + 1
        var members = [[Int]](repeating: [], count: nSegments)
        for i in 0..<rows { members[Int(segments[i])].append(i) }
        var vals = [Double?](repeating: nil, count: nSegments)
        vals.withUnsafeMutableBufferPointer { vp in
            let vb = vp.baseAddress!
            DispatchQueue.concurrentPerform(iterations: nSegments) { e in
                vb[e] = correlation(p, y, members[e], spearman: spearman)
            }
        }
        let ok = vals.compactMap { $0 }
        return ok.isEmpty ? 0 : Float(ok.reduce(0, +) / Double(ok.count))
    }

    private func evalMetricRaw(predsPtr: UnsafePointer<Float>, labelsPtr: UnsafePointer<Float>,
                               rows: Int, groupPtr: [Int] = [], groupWeights: [Float]? = nil,
                               segments: [Int32]? = nil) -> Float {
        switch effectiveMetric {
        case .corr, .spearman:
            return Self.segmentCorrelation(predsPtr, labelsPtr, rows: rows, segments: segments,
                                       spearman: effectiveMetric == .spearman)
        case .ndcg, .map:
            return Ranking.metric(effectiveMetric == .map ? .map : .ndcg, preds: predsPtr,
                                  labels: labelsPtr, gptr: groupPtr.isEmpty ? [0, rows] : groupPtr,
                                  weights: groupWeights,
                                  topK: params.metricTopK ?? params.rankTopK,
                                  expGain: params.ndcgExpGain)
        case .auto, .rmse:
            var mse: Float = 0
            vDSP_distancesq(predsPtr, 1, labelsPtr, 1, &mse, vDSP_Length(rows))
            return (mse / Float(rows)).squareRoot()
        case .mae:
            var s = 0.0
            for i in 0..<rows { s += Double(abs(predsPtr[i] - labelsPtr[i])) }
            return Float(s / Double(rows))
        case .multiLogloss:
            return 0   // handled by multiclassLogloss (needs the K matrix)
        case .pinball:
            let a = Double(params.alpha)
            var s = 0.0
            for i in 0..<rows {
                let d = Double(labelsPtr[i] - predsPtr[i])
                s += d >= 0 ? a * d : (a - 1) * d
            }
            return Float(s / Double(rows))
        case .logloss:
            var s = 0.0
            for i in 0..<rows {
                let p = 1 / (1 + exp(-Double(predsPtr[i])))
                let y = Double(labelsPtr[i])
                s += -(y * log(max(p, 1e-12)) + (1 - y) * log(max(1 - p, 1e-12)))
            }
            return Float(s / Double(rows))
        case .auc:
            // Rank-sum AUC with average ranks over score ties.
            let idx = (0..<rows).sorted { predsPtr[$0] < predsPtr[$1] }
            var posRankSum = 0.0, nPos = 0.0
            var i = 0
            while i < rows {
                var j = i
                while j < rows && predsPtr[idx[j]] == predsPtr[idx[i]] { j += 1 }
                let avgRank = Double(i + j + 1) / 2   // 1-based average rank
                for k in i..<j where labelsPtr[idx[k]] > 0.5 {
                    posRankSum += avgRank; nPos += 1
                }
                i = j
            }
            let nNeg = Double(rows) - nPos
            guard nPos > 0 && nNeg > 0 else { return 0.5 }
            return Float((posRankSum - nPos * (nPos + 1) / 2) / (nPos * nNeg))
        case .poisson:
            var s = 0.0
            for i in 0..<rows {
                let mu = exp(Double(predsPtr[i])), y = Double(labelsPtr[i])
                s += 2 * ((y > 0 ? y * log(y / mu) : 0) - (y - mu))
            }
            return Float(s / Double(rows))
        case .tweedie:
            let rho = Double(params.tweedieVariancePower)
            var s = 0.0
            for i in 0..<rows {
                let mu = exp(Double(predsPtr[i])), y = Double(labelsPtr[i])
                let a = y > 0 ? pow(y, 2 - rho) / ((1 - rho) * (2 - rho)) : 0
                s += 2 * (a - y * pow(mu, 1 - rho) / (1 - rho) + pow(mu, 2 - rho) / (2 - rho))
            }
            return Float(s / Double(rows))
        }
    }

    // MARK: - Introspection

    public enum ImportanceType { case split, gain }

    /// Per-feature importance: number of splits or total gain, summed over
    /// all trees (LightGBM's importance_type="split"/"gain").
    public func featureImportance(type: ImportanceType = .gain) -> [Float] {
        var importance = [Float](repeating: 0, count: numFeatures)
        for tree in trees {
            var stack = [0]
            while let n = stack.popLast() {
                guard tree.feature[n] >= 0 else { continue }
                let f = Int(tree.feature[n])
                importance[f] += type == .split
                    ? 1 : (tree.gain.indices.contains(n) ? tree.gain[n] : 0)
                stack.append(2 * n + 1)
                stack.append(2 * n + 2)
            }
        }
        return importance
    }

    // MARK: - Inference

    struct ForestBuffers {
        let feats: MTLBuffer; let thresholds: MTLBuffer; let flags: MTLBuffer
        let leaves: MTLBuffer; let masks: MTLBuffer; let nodesPerTree: Int
    }
    private var forestCache: ForestBuffers?

    func forestBuffers() -> ForestBuffers {
        if let c = forestCache { return c }
        let nodes = trees.map { $0.feature.count }.max()!
        var feats = [Int32](); feats.reserveCapacity(trees.count * nodes)
        var thresholds = [Float](); thresholds.reserveCapacity(trees.count * nodes)
        var flags = [UInt8](); flags.reserveCapacity(trees.count * nodes)
        var leaves = [Float](); leaves.reserveCapacity(trees.count * nodes)
        var masks = [UInt32]()
        let hasCats = trees.contains { !$0.catMask.isEmpty }
        if hasCats { masks.reserveCapacity(trees.count * nodes * 8) }
        for t in trees {
            let pad = nodes - t.feature.count
            feats.append(contentsOf: t.feature)
            feats.append(contentsOf: [Int32](repeating: -1, count: pad))
            thresholds.append(contentsOf: t.threshold)
            thresholds.append(contentsOf: [Float](repeating: 0, count: pad))
            flags.append(contentsOf: t.flags)
            flags.append(contentsOf: [UInt8](repeating: 0, count: pad))
            leaves.append(contentsOf: t.leaf)
            leaves.append(contentsOf: [Float](repeating: 0, count: pad))
            if hasCats {
                masks.append(contentsOf: t.catMask.isEmpty
                    ? [UInt32](repeating: 0, count: t.feature.count * 8) : t.catMask)
                masks.append(contentsOf: [UInt32](repeating: 0, count: pad * 8))
            }
        }
        if masks.isEmpty { masks = [UInt32](repeating: 0, count: 8) }
        let c = ForestBuffers(feats: engine.makeBuffer(feats),
                              thresholds: engine.makeBuffer(thresholds),
                              flags: engine.makeBuffer(flags),
                              leaves: engine.makeBuffer(leaves),
                              masks: engine.makeBuffer(masks),
                              nodesPerTree: nodes)
        forestCache = c
        return c
    }

    /// Inference on a feature-major matrix. Returns raw scores (log-odds
    /// for binaryLogistic) except for log-link objectives (poisson,
    /// tweedie), which return the mean prediction exp(score) like LightGBM.
    /// NaN routes by the learned default direction; unseen/out-of-range
    /// categories route like missing. Large batches run on the GPU
    /// (bit-identical to the CPU path); small ones on the CPU.
    /// Fold margin' = scale·margin + offset into the leaves and base scores.
    /// `offset` has one value, or one per class for multiclass. Exact for
    /// Platt scaling (A, B), temperature scaling (1/T, 0) and prior shift
    /// (1, logit(target rate) − logit(training rate)).
    public func fold(scale: Float, offset: [Float]) throws {
        guard scale > 0, scale.isFinite else {
            throw MacBoostError.invalidInput("fold scale must be finite and > 0")
        }
        let K = trainedNumClasses
        guard offset.count == 1 || offset.count == K, offset.allSatisfy({ $0.isFinite }) else {
            throw MacBoostError.invalidInput("fold offset needs 1 or \(K) finite values")
        }
        let off = offset.count == K ? offset : [Float](repeating: offset[0], count: K)
        for t in trees.indices {
            for n in trees[t].leaf.indices { trees[t].leaf[n] *= scale }
        }
        for k in 0..<K { baseScores[k] = scale * baseScores[k] + off[k] }
        baseScore = K == 1 ? baseScores[0] : scale * baseScore
        if var c = calibration {
            c.scale *= scale
            c.offset = zip(c.offset, off).map { scale * $0 + $1 }
            c.folds += 1
            calibration = c
        } else {
            calibration = Calibration(scale: scale, offset: off, folds: 1)
        }
        forestCache = nil
    }

    /// `numTrees` limits prediction to the first that many trees (all when
    /// nil); for multiclass, pass rounds × classes.
    public func predict(featureMajor X: [Float], rows: Int, cols: Int,
                        numTrees: Int? = nil) -> [Float] {
        if let proj = projection {
            precondition(cols == proj.inputWidth, "projected model takes raw-width input")
            return predictTrees(featureMajor: proj.apply(featureMajor: X, rows: rows),
                                rows: rows, cols: numFeatures, numTrees: numTrees)
        }
        return predictTrees(featureMajor: X, rows: rows, cols: cols, numTrees: numTrees)
    }

    /// Predict on already-projected (tree-width) input.
    func predictTrees(featureMajor X: [Float], rows: Int, cols: Int,
                      numTrees: Int? = nil) -> [Float] {
        var out = predictRawScores(featureMajor: X, rows: rows, cols: cols, numTrees: numTrees)
        if params.objective.usesLogLink {
            for i in 0..<out.count { out[i] = exp(out[i]) }
        }
        return out
    }

    /// Raw (untransformed) scores; used internally for warm starts.
    func predictRawScores(featureMajor X: [Float], rows: Int, cols: Int,
                          numTrees: Int? = nil) -> [Float] {
        precondition(cols == numFeatures)
        let n = min(numTrees ?? trees.count, trees.count)
        return rows >= 4096 && n > 0
            ? predictGPU(featureMajor: X, rows: rows, cols: cols, numTrees: n)
            : predictCPU(featureMajor: X, rows: rows, cols: cols, numTrees: n)
    }

    private func predictGPU(featureMajor X: [Float], rows: Int, cols: Int,
                            numTrees: Int) -> [Float] {
        let K = trainedNumClasses
        let forest = forestBuffers()
        let xBuf = engine.makeBuffer(X)
        let outBuf = engine.makeBuffer(length: rows * K * 4)
        let baseBuf = engine.makeBuffer(baseScores)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "predict_forest",
                        buffers: [xBuf, forest.feats, forest.thresholds, forest.flags,
                                  forest.leaves, forest.masks, baseBuf, outBuf],
                        params: ForestParams(numSamples: UInt32(rows),
                                             numFeatures: UInt32(cols),
                                             numTrees: UInt32(numTrees),
                                             nodesPerTree: UInt32(forest.nodesPerTree),
                                             dataBins: UInt32(trainedNumBins - 1),
                                             numClasses: UInt32(K),
                                             transform: 0),
                        grid: MTLSize(width: rows, height: 1, depth: 1),
                        threadgroup: MTLSize(width: tgSize, height: 1, depth: 1))
        // predict does not throw: when the GPU fails the pass, the CPU does it.
        guard (try? engine.run(cb)) != nil else {
            return predictCPU(featureMajor: X, rows: rows, cols: cols, numTrees: numTrees)
        }
        return [Float](UnsafeBufferPointer(
            start: outBuf.contents().bindMemory(to: Float.self, capacity: rows * K),
            count: rows * K))
    }

    /// Heap index (children of n at 2n+1 / 2n+2) of the leaf row `i` of a
    /// feature-major matrix reaches in `tr`. The CPU routing rule.
    @inline(__always)
    static func leafIndex(_ tr: Tree, _ xp: UnsafeBufferPointer<Float>, rows: Int, row i: Int,
                          dataBins: Int) -> Int {
        var n = 0
        while tr.feature[n] >= 0 {
            let f = Int(tr.feature[n])
            let v = xp[f * rows + i]
            let left: Bool
            if UInt32(tr.flags[n]) & flagCategorical != 0 {
                var cat = dataBins   // missing bin
                if v.isFinite {
                    let r = v.rounded(.toNearestOrEven)
                    if r >= 0 && Int(r) < dataBins { cat = Int(r) }
                }
                left = (tr.catMask[n * 8 + cat / 32] >> (cat % 32)) & 1 != 0
            } else if v.isNaN {
                left = UInt32(tr.flags[n]) & flagDefaultLeft != 0
            } else {
                left = v <= tr.threshold[n]
            }
            n = 2 * n + 1 + (left ? 0 : 1)
        }
        return n
    }

    /// Leaf reached in each tree (XGBoost pred_leaf / sklearn apply), as the
    /// leaf's heap index in its tree. Row-major (rows x trees); multiclass
    /// trees are in training order (round-major, class within round).
    public func predictLeaves(featureMajor X: [Float], rows: Int, cols: Int,
                              numTrees: Int? = nil) -> [Int32] {
        var input = X
        if let proj = projection {
            precondition(cols == proj.inputWidth, "projected model takes raw-width input")
            input = proj.apply(featureMajor: X, rows: rows)
        } else {
            precondition(cols == numFeatures)
        }
        let localTrees = Array(trees.prefix(min(numTrees ?? trees.count, trees.count)))
        let T = localTrees.count
        var out = [Int32](repeating: 0, count: rows * T)
        let dataBins = trainedNumBins - 1
        let chunk = 16_384
        let nChunks = (rows + chunk - 1) / chunk
        input.withUnsafeBufferPointer { xp in
            out.withUnsafeMutableBufferPointer { op in
                DispatchQueue.concurrentPerform(iterations: nChunks) { c in
                    for i in (c * chunk)..<min(rows, (c + 1) * chunk) {
                        for (t, tr) in localTrees.enumerated() {
                            op[i * T + t] = Int32(Self.leafIndex(tr, xp, rows: rows, row: i,
                                                                 dataBins: dataBins))
                        }
                    }
                }
            }
        }
        return out
    }

    func predictCPU(featureMajor X: [Float], rows: Int, cols: Int,
                    numTrees: Int? = nil) -> [Float] {
        let K = trainedNumClasses
        let localTrees = Array(trees.prefix(numTrees ?? trees.count))
        if K > 1 {
            return predictCPUMulticlass(featureMajor: X, rows: rows, cols: cols,
                                        localTrees: localTrees)
        }
        var out = [Float](repeating: baseScore, count: rows)
        let dataBins = trainedNumBins - 1
        let chunk = 16_384
        let nChunks = (rows + chunk - 1) / chunk
        X.withUnsafeBufferPointer { xp in
            out.withUnsafeMutableBufferPointer { op in
                DispatchQueue.concurrentPerform(iterations: nChunks) { c in
                    for i in (c * chunk)..<min(rows, (c + 1) * chunk) {
                        for tr in localTrees {
                            op[i] += tr.leaf[Self.leafIndex(tr, xp, rows: rows, row: i,
                                                            dataBins: dataBins)]
                        }
                    }
                }
            }
        }
        return out
    }

    private func predictCPUMulticlass(featureMajor X: [Float], rows: Int,
                                      cols: Int, localTrees: [Tree]) -> [Float] {
        let K = trainedNumClasses
        var out = [Float](repeating: 0, count: rows * K)
        let dataBins = trainedNumBins - 1
        X.withUnsafeBufferPointer { xp in
            out.withUnsafeMutableBufferPointer { op in
                DispatchQueue.concurrentPerform(iterations: max(1, rows / 4096 + 1)) { c in
                    let chunk = 4096
                    for i in (c * chunk)..<min(rows, (c + 1) * chunk) {
                        for k in 0..<K { op[i * K + k] = baseScores[k] }
                        for (t, tr) in localTrees.enumerated() {
                            var n = 0
                            while tr.feature[n] >= 0 {
                                let f = Int(tr.feature[n])
                                let v = xp[f * rows + i]
                                let left: Bool
                                if UInt32(tr.flags[n]) & flagCategorical != 0 {
                                    var cat = dataBins
                                    if v.isFinite {
                                        let r = v.rounded(.toNearestOrEven)
                                        if r >= 0 && Int(r) < dataBins { cat = Int(r) }
                                    }
                                    left = (tr.catMask[n * 8 + cat / 32] >> (cat % 32)) & 1 != 0
                                } else if v.isNaN {
                                    left = UInt32(tr.flags[n]) & flagDefaultLeft != 0
                                } else {
                                    left = v <= tr.threshold[n]
                                }
                                n = 2 * n + 1 + (left ? 0 : 1)
                            }
                            op[i * K + t % K] += tr.leaf[n]
                        }
                    }
                }
            }
        }
        return out
    }

    // MARK: - Serialization

    private struct ModelFile: Codable {
        var version: Int
        var objective: UInt32
        var numBins: Int
        var baseScore: Float
        var numFeatures: Int
        var categorical: [Int]
        var featureNames: [String]?
        var trees: [Tree]
        var numClasses: Int?
        var baseScores: [Float]?
        var calibration: Calibration?
        var projection: InputProjection?
    }

    public func save(to url: URL) throws {
        try serialized().write(to: url)
    }

    /// The model as JSON bytes, exactly what `save(to:)` writes.
    public func serialized() throws -> Data {
        let m = ModelFile(version: 1, objective: params.objective.rawValue,
                          numBins: trainedNumBins, baseScore: baseScore,
                          numFeatures: numFeatures,
                          categorical: trainedCategorical.sorted(),
                          featureNames: featureNames,
                          trees: trees,
                          numClasses: trainedNumClasses,
                          baseScores: baseScores,
                          calibration: calibration,
                          projection: projection)
        return try JSONEncoder().encode(m)
    }

    public static func load(from url: URL) throws -> MacBooster {
        try deserialize(Data(contentsOf: url))
    }

    public static func deserialize(_ data: Data) throws -> MacBooster {
        let m = try JSONDecoder().decode(ModelFile.self, from: data)
        guard m.version == 1, let obj = Objective(rawValue: m.objective) else {
            throw MacBoostError.internalError("unsupported model file")
        }
        var p = BoosterParams()
        p.numBins = m.numBins
        p.objective = obj
        p.numClasses = max(m.numClasses ?? 1, obj == .multiclass ? 3 : 1)
        if obj != .multiclass { p.numTargets = m.numClasses ?? 1 }
        p.categoricalFeatures = Set(m.categorical)
        let b = try MacBooster(params: p)
        b.trees = m.trees
        b.baseScore = m.baseScore
        b.numFeatures = m.numFeatures
        b.featureNames = m.featureNames
        b.trainedNumClasses = m.numClasses ?? 1
        b.baseScores = m.baseScores ?? [m.baseScore]
        b.calibration = m.calibration
        b.projection = m.projection
        return b
    }
}

enum Clock {
    static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
    static func since(_ t: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
    }
}
