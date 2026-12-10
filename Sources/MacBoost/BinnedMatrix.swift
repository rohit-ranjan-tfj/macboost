import Foundation
import Metal

/// Bin once, train many (fork). A binned feature matrix resident in GPU
/// memory: the tiled bin bytes training reads, plus the edges that map raw
/// values to bins (so the trees' thresholds stay in the input's units).
///
/// Built from float input (quantile edges, or one bin per distinct value with
/// `levels`), or from 8-bit integer codes without ever widening them to
/// float (ordinal / pre-binned features). `subset(rows:)` gathers
/// rows on the GPU (time or group folds without re-binning); a matrix built with
/// `reference:` reuses another's edges, e.g. a validation set.
public final class BinnedMatrix {
    public let rows: Int
    public let cols: Int
    public let numBins: Int
    public let categorical: Set<Int>
    public let edges: [Float]
    public var featureNames: [String]?
    let bins: MTLBuffer

    init(rows: Int, cols: Int, numBins: Int, categorical: Set<Int>, edges: [Float],
         bins: MTLBuffer, featureNames: [String]?) {
        self.rows = rows; self.cols = cols; self.numBins = numBins
        self.categorical = categorical; self.edges = edges; self.bins = bins
        self.featureNames = featureNames
    }

    /// True when `other` maps raw values to bins exactly as this matrix does.
    public func sharesBinning(with other: BinnedMatrix) -> Bool {
        other.cols == cols && other.numBins == numBins && other.categorical == categorical
            && other.edges == edges
    }

    var gpuBinned: MacBooster.GPUBinned {
        MacBooster.GPUBinned(bins: bins, edges: edges, categorical: categorical, numBins: numBins)
    }
}

/// How float input is cut into bins.
public enum BinMode: String {
    /// Quantile edges from a subsample; features with at most max_bin - 1
    /// distinct values get one bin per value (XGBoost's exact cuts).
    case quantile
    /// One bin per distinct value, every row checked; an error when a numeric
    /// feature has more distinct values than max_bin - 1.
    case levels
}

extension MacBooster {
    /// Edges for raw float input (shared by fit and makeBinned): quantile
    /// edges with the exact-bin check, or levels; then the automatic 16-bin
    /// compaction. Returns the edges and the bin count chosen.
    func computeRawEdges(view X: MatrixView, xBuf: MTLBuffer, numBins: Int,
                  categorical: Set<Int>, mode: BinMode) throws -> ([Float], Int) {
        let rows = X.rows, cols = X.cols
        var nBins = numBins
        var e: [Float]
        if mode == .levels {
            let numEdges = nBins - 2
            e = [Float](repeating: 0, count: cols * numEdges)
            var tops = [Float](repeating: 0, count: cols)
            e.withUnsafeMutableBufferPointer { ep in
                tops.withUnsafeMutableBufferPointer { tp in
                    let eb = ep.baseAddress!, tb = tp.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: cols) { f in
                        if categorical.contains(f) {
                            for k in 0..<numEdges { eb[f * numEdges + k] = Float(k) }
                            tb[f] = 0
                        } else {
                            tb[f] = Binner.featureEdges(view: X, f: f, numBins: nBins,
                                                        step: max(1, rows / 200_000),
                                                        out: eb + f * numEdges, fullPass: true)
                        }
                    }
                }
            }
            for f in 0..<cols where tops[f].isNaN && !categorical.contains(f) {
                var anyValue = false
                for i in 0..<rows where !X.value(i, f).isNaN { anyValue = true; break }
                if anyValue {
                    throw MacBoostError.invalidInput(
                        "bin_mode=\"levels\": feature \(f) has more than \(nBins - 1) distinct " +
                        "values (raise max_bin or use bin_mode=\"quantile\")")
                }
            }
        } else {
            var tops: [Float]
            (e, tops) = Binner.computeEdgesChecked(view: X, numBins: nBins, categorical: categorical)
            // Exact bins chosen from a subsample: one GPU pass checks every row
            // falls on a sampled value; features that miss one get a full pass.
            if tops.contains(where: { !$0.isNaN }) {
                let flags = engine.makeBuffer(length: cols)
                memset(flags.contents(), 0, cols)
                let cb = engine.queue.makeCommandBuffer()!
                engine.dispatch(cb, "check_exact_bins",
                                buffers: [xBuf, engine.makeBuffer(e), engine.makeBuffer(tops), flags],
                                params: BinParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                  numBins: UInt32(nBins),
                                                  rowStride: UInt32(X.rowStride),
                                                  colStride: UInt32(X.colStride)),
                                grid: MTLSize(width: rows, height: cols, depth: 1),
                                threadgroup: MTLSize(width: 256, height: 1, depth: 1))
                cb.commit()
                cb.waitUntilCompleted()
                let fl = flags.contents().bindMemory(to: UInt8.self, capacity: cols)
                let numEdges = nBins - 2
                let step = max(1, rows / 200_000)
                e.withUnsafeMutableBufferPointer { ep in
                    for f in 0..<cols where fl[f] != 0 {
                        Binner.featureEdges(view: X, f: f, numBins: nBins, step: step,
                                            out: ep.baseAddress! + f * numEdges, fullPass: true)
                    }
                }
            }
        }
        if categorical.isEmpty && nBins > 16
            && ProcessInfo.processInfo.environment["MACBOOST_BIN_AUTO"] != "0",
           let c = Binner.compactLowCardinality(e, cols: cols, numBins: nBins, targetBins: 16) {
            e = c
            nBins = 16
        }
        return (e, nBins)
    }

    /// Bin a float matrix once (the booster's numBins and categorical
    /// features; or `reference`'s binning).
    public func makeBinned(view X: MatrixView, mode: BinMode = .quantile,
                           reference: BinnedMatrix? = nil) throws -> BinnedMatrix {
        let rows = X.rows, cols = X.cols
        guard rows > 0 && cols > 0 else { throw MacBoostError.invalidInput("empty matrix") }
        if let r = reference, r.cols != cols {
            throw MacBoostError.invalidInput("reference has \(r.cols) features, X has \(cols)")
        }
        let categorical = reference?.categorical ?? params.categoricalFeatures
        try validateCategoricals(X, rows: rows, cols: cols)
        let xBuf = engine.borrowOrCopy(X.base, length: rows * cols * 4)
        let (edges, nBins) = try reference.map { ($0.edges, $0.numBins) }
            ?? computeRawEdges(view: X, xBuf: xBuf, numBins: params.numBins,
                        categorical: categorical, mode: mode)
        var featFlags = [UInt8](repeating: 0, count: cols)
        for f in categorical { featFlags[f] = 1 }
        let numTiles = (cols + 7) / 8
        let bins = engine.makeBuffer(length: rows * numTiles * 8)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "bin_data",
                        buffers: [xBuf, engine.makeBuffer(edges), bins, engine.makeBuffer(featFlags)],
                        params: BinParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                          numBins: UInt32(nBins), rowStride: UInt32(X.rowStride),
                                          colStride: UInt32(X.colStride)),
                        grid: MTLSize(width: rows, height: cols, depth: 1),
                        threadgroup: MTLSize(width: 256, height: 1, depth: 1))
        cb.commit()
        cb.waitUntilCompleted()
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins, categorical: categorical,
                            edges: edges, bins: bins, featureNames: reference?.featureNames)
    }

    /// Bin 8-bit integer codes (uint8, or int8 when `signed`) without
    /// widening them to float. Every row is counted, so features with at
    /// most numBins - 1 distinct codes get one bin per code; more distinct
    /// codes get quantile edges from the exact counts. `missingCode` (if
    /// given) marks a missing value. Thresholds are in code units, so the
    /// model predicts on the same codes as floats.
    public func makeBinned(codes: UnsafeRawPointer, signed: Bool, rows: Int, cols: Int,
                           rowMajor: Bool, missingCode: Int? = nil,
                           reference: BinnedMatrix? = nil) throws -> BinnedMatrix {
        guard rows > 0 && cols > 0 else { throw MacBoostError.invalidInput("empty matrix") }
        if let r = reference, r.cols != cols {
            throw MacBoostError.invalidInput("reference has \(r.cols) features, X has \(cols)")
        }
        let categorical = reference?.categorical ?? params.categoricalFeatures
        let rowStride = rowMajor ? cols : 1, colStride = rowMajor ? 1 : rows
        let p = codes.assumingMemoryBound(to: UInt8.self)
        @inline(__always) func value(_ byte: Int) -> Float {
            signed ? Float(Int8(bitPattern: UInt8(byte))) : Float(byte)
        }
        let missByte: Int? = missingCode.map { signed ? Int(UInt8(bitPattern: Int8(truncatingIfNeeded: $0)))
                                                      : Int(UInt8(truncatingIfNeeded: $0)) }
        var edges: [Float]
        var nBins: Int
        if let r = reference {
            edges = r.edges; nBins = r.numBins
        } else {
            // Exact per-feature code counts, in parallel over row chunks.
            let chunks = max(1, min(64, rows / 65_536))
            var partial = [[UInt32]](repeating: [], count: chunks)
            partial.withUnsafeMutableBufferPointer { pp in
                let pb = pp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: chunks) { c in
                    var cnt = [UInt32](repeating: 0, count: cols * 256)
                    let r0 = rows * c / chunks, r1 = rows * (c + 1) / chunks
                    cnt.withUnsafeMutableBufferPointer { cp in
                        for i in r0..<r1 {
                            let row = p + i * rowStride
                            for f in 0..<cols { cp[f * 256 + Int(row[f * colStride])] &+= 1 }
                        }
                    }
                    pb[c] = cnt
                }
            }
            var counts = [UInt64](repeating: 0, count: cols * 256)
            for part in partial { for k in 0..<counts.count { counts[k] += UInt64(part[k]) } }
            nBins = params.numBins
            let numEdges = nBins - 2, dataBins = nBins - 1
            edges = [Float](repeating: 0, count: cols * numEdges)
            for f in 0..<cols {
                if categorical.contains(f) {
                    for k in 0..<numEdges { edges[f * numEdges + k] = Float(k) }
                    continue
                }
                // (value, count) of present codes, ascending by value.
                var present = [(Float, UInt64)]()
                for b in 0..<256 where counts[f * 256 + b] > 0 && b != missByte {
                    present.append((value(b), counts[f * 256 + b]))
                }
                present.sort { $0.0 < $1.0 }
                guard !present.isEmpty else { continue }
                if present.count <= dataBins {
                    let cuts = present.dropLast().map { $0.0 }
                    let pad = cuts.last ?? present[0].0
                    for k in 0..<numEdges { edges[f * numEdges + k] = k < cuts.count ? cuts[k] : pad }
                } else {
                    // Weighted quantiles: edge k at the (k+1)/dataBins mass point.
                    let total = present.reduce(UInt64(0)) { $0 + $1.1 }
                    var acc: UInt64 = 0, j = 0
                    for k in 0..<numEdges {
                        let target = (UInt64(k + 1) * total) / UInt64(dataBins)
                        while j < present.count - 1 && acc + present[j].1 <= target {
                            acc += present[j].1; j += 1
                        }
                        edges[f * numEdges + k] = present[j].0
                    }
                }
            }
            if categorical.isEmpty && nBins > 16
                && ProcessInfo.processInfo.environment["MACBOOST_BIN_AUTO"] != "0",
               let c = Binner.compactLowCardinality(edges, cols: cols, numBins: nBins, targetBins: 16) {
                edges = c
                nBins = 16
            }
        }
        // Code -> bin lookup per feature, the same search bin_data does.
        let numEdges = nBins - 2, dataBins = nBins - 1
        var lut = [UInt8](repeating: 0, count: cols * 256)
        for f in 0..<cols {
            for b in 0..<256 {
                let bin: Int
                if b == missByte {
                    bin = dataBins
                } else if categorical.contains(f) {
                    bin = min(max(Int(value(b).rounded()), 0), dataBins - 1)
                } else {
                    let v = value(b)
                    var lo = 0, hi = dataBins - 1
                    while lo < hi {
                        let mid = (lo + hi) >> 1
                        if v > edges[f * numEdges + mid] { lo = mid + 1 } else { hi = mid }
                    }
                    bin = lo
                }
                lut[f * 256 + b] = UInt8(bin)
            }
        }
        let xBuf = engine.borrowOrCopy(codes, length: rows * cols)
        let numTiles = (cols + 7) / 8
        let bins = engine.makeBuffer(length: rows * numTiles * 8)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "bin_codes",
                        buffers: [xBuf, engine.makeBuffer(lut), bins],
                        params: CodeBinParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                              rowStride: UInt32(rowStride), colStride: UInt32(colStride)),
                        grid: MTLSize(width: rows, height: cols, depth: 1),
                        threadgroup: MTLSize(width: 256, height: 1, depth: 1))
        cb.commit()
        cb.waitUntilCompleted()
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins, categorical: categorical,
                            edges: edges, bins: bins, featureNames: reference?.featureNames)
    }

    /// Rows `idx` of `m` (in that order), gathered on the GPU.
    public func subset(_ m: BinnedMatrix, rows idx: [Int]) throws -> BinnedMatrix {
        guard !idx.isEmpty, idx.allSatisfy({ $0 >= 0 && $0 < m.rows }) else {
            throw MacBoostError.invalidInput("subset rows must be non-empty and within 0..<\(m.rows)")
        }
        let numTiles = (m.cols + 7) / 8
        let out = engine.makeBuffer(length: idx.count * numTiles * 8)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "gather_rows",
                        buffers: [m.bins, out, engine.makeBuffer(idx.map { UInt32($0) })],
                        params: GatherParams(srcRows: UInt32(m.rows), dstRows: UInt32(idx.count),
                                             numTiles: UInt32(numTiles)),
                        grid: MTLSize(width: idx.count, height: numTiles, depth: 1),
                        threadgroup: MTLSize(width: 256, height: 1, depth: 1))
        cb.commit()
        cb.waitUntilCompleted()
        return BinnedMatrix(rows: idx.count, cols: m.cols, numBins: m.numBins,
                            categorical: m.categorical, edges: m.edges, bins: out,
                            featureNames: m.featureNames)
    }

    /// Train on a binned matrix. `validBinned`, when given, must share the
    /// training matrix's binning (build it with `reference:`); its labels and
    /// groups come from `valid` (whose featureMajor may be empty).
    @discardableResult
    public func fit(binned m: BinnedMatrix, labels: [Float], weights: [Float]? = nil,
                    valid: EvalSet? = nil, validBinned: BinnedMatrix? = nil,
                    earlyStoppingRounds: Int = 0, evalEvery: Int = 0,
                    progress: ((String) -> Void)? = nil) throws -> FitTimings {
        if featureNames == nil { featureNames = m.featureNames }
        var v = valid
        if let vb = validBinned {
            guard var vv = valid else {
                throw MacBoostError.invalidInput("a binned validation set needs its labels")
            }
            guard m.sharesBinning(with: vb) else {
                throw MacBoostError.invalidInput(
                    "the validation matrix was binned differently (build it with reference=the training matrix)")
            }
            guard vv.rows == vb.rows else {
                throw MacBoostError.invalidInput("validation labels/rows mismatch")
            }
            vv.binned = vb.bins
            v = vv
        }
        return try fitImpl(X: nil, prebinned: nil, gpuBinned: m.gpuBinned, rows: m.rows,
                           cols: m.cols, labels: labels, weights: weights, valid: v,
                           earlyStoppingRounds: earlyStoppingRounds, evalEvery: evalEvery,
                           initModel: nil, progress: progress)
    }
}

struct CodeBinParams { var numSamples: UInt32; var numFeatures: UInt32; var rowStride: UInt32; var colStride: UInt32 }
struct GatherParams { var srcRows: UInt32; var dstRows: UInt32; var numTiles: UInt32 }

extension MetalEngine {
    /// The caller's memory as a buffer without copying when it is
    /// page-aligned (large numpy arrays are); a copy otherwise. Read-only use,
    /// valid while the caller's memory is.
    func borrowOrCopy(_ p: UnsafeRawPointer, length: Int) -> MTLBuffer {
        let page = Int(getpagesize())
        if ProcessInfo.processInfo.environment["MACBOOST_ZERO_COPY"] != "0",
           Int(bitPattern: p) % page == 0, length >= page,
           let b = device.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: p),
                                     length: (length + page - 1) / page * page,
                                     options: .storageModeShared, deallocator: nil) {
            return b
        }
        return makeBuffer(bytes: p, length: length)
    }
}
