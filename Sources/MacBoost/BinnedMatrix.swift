import Foundation
import Metal

/// Bin once, train many (fork). A binned feature matrix resident in GPU
/// memory: the tiled bin bytes training reads, plus the edges that map raw
/// values to bins (so the trees' thresholds stay in the input's units).
///
/// Built from float input (quantile edges, or one bin per distinct value with
/// `levels`), or from 8-bit integer codes without ever widening them to
/// float (ordinal / pre-binned features). `subset(rows:cols:)` gathers rows
/// and columns on the GPU (folds, feature sets) and `hstack` puts matrices
/// side by side, both without re-binning; a matrix built with `reference:`
/// reuses another's edges, e.g. a validation set.
public final class BinnedMatrix {
    public let rows: Int
    public let cols: Int
    public let numBins: Int
    /// The bin count asked for when the features were binned (`numBins` is 16
    /// when every feature fitted in 16).
    public let requestedBins: Int
    public let categorical: Set<Int>
    public let edges: [Float]
    public var featureNames: [String]?
    /// Leading bytes of `bins` that are another matrix's memory pages, mapped
    /// again rather than copied (hstack, column views).
    public let sharedBytes: Int
    let bins: MTLBuffer

    init(rows: Int, cols: Int, numBins: Int, requestedBins: Int, categorical: Set<Int>,
         edges: [Float], bins: MTLBuffer, featureNames: [String]?, sharedBytes: Int = 0) {
        self.rows = rows; self.cols = cols; self.numBins = numBins
        self.requestedBins = requestedBins
        self.categorical = categorical; self.edges = edges; self.bins = bins
        self.featureNames = featureNames; self.sharedBytes = sharedBytes
    }

    /// Size of the binned matrix in bytes (8 features per 8-byte word per row).
    public var byteCount: Int { rows * ((cols + 7) / 8) * 8 }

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
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins,
                            requestedBins: reference?.requestedBins ?? params.numBins,
                            categorical: categorical, edges: edges, bins: bins,
                            featureNames: reference?.featureNames)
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
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins,
                            requestedBins: reference?.requestedBins ?? params.numBins,
                            categorical: categorical, edges: edges, bins: bins,
                            featureNames: reference?.featureNames)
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
                            requestedBins: m.requestedBins,
                            categorical: m.categorical, edges: m.edges, bins: out,
                            featureNames: m.featureNames)
    }

    /// Rows `rows` and columns `cols` of `m`, in those orders (nil: all of
    /// them), without re-binning. Leading columns kept in place share `m`'s
    /// memory when every row is kept; the rest is gathered on the GPU.
    public func subset(_ m: BinnedMatrix, rows: [Int]?, cols: [Int]?) throws -> BinnedMatrix {
        guard let cols else { return try rows.map { try subset(m, rows: $0) } ?? m }
        guard !cols.isEmpty, cols.allSatisfy({ $0 >= 0 && $0 < m.cols }) else {
            throw MacBoostError.invalidInput("subset columns must be non-empty and within 0..<\(m.cols)")
        }
        return try assemble(m, nil, columns: cols.map { UInt32($0) }, rows: rows)
    }

    /// Every column of `a`, then every column of `b` (same rows), without
    /// re-binning. `a`'s memory is shared, not copied, when the result keeps
    /// `a`'s bin count; `b`'s columns are gathered behind it.
    public func hstack(_ a: BinnedMatrix, _ b: BinnedMatrix) throws -> BinnedMatrix {
        guard a.rows == b.rows else {
            throw MacBoostError.invalidInput("hstack: \(a.rows) rows and \(b.rows) rows")
        }
        guard a.requestedBins == b.requestedBins else {
            throw MacBoostError.invalidInput(
                "hstack: the matrices were binned with max_bin \(a.requestedBins) and \(b.requestedBins)")
        }
        return try assemble(a, b, columns: (0..<a.cols).map { UInt32($0) }
                                         + (0..<b.cols).map { UInt32($0) | 0x8000_0000 }, rows: nil)
    }

    /// The matrix whose feature f is column `columns[f]` of `a` (bit 31 set:
    /// of `b`), on rows `idx` (nil: all). It gets the bin count that binning
    /// those columns from scratch would choose: 16 when each has at most 14
    /// distinct edges and none is categorical, the requested count otherwise.
    /// A column whose source used the other count is relabelled (the same row
    /// groups in the same order, top and missing bins last), which is what
    /// `Binner.compactLowCardinality` does and leaves every fit unchanged.
    private func assemble(_ a: BinnedMatrix, _ b: BinnedMatrix?, columns: [UInt32],
                          rows idx: [Int]?) throws -> BinnedMatrix {
        if let idx {
            guard !idx.isEmpty, idx.allSatisfy({ $0 >= 0 && $0 < a.rows }) else {
                throw MacBoostError.invalidInput("subset rows must be non-empty and within 0..<\(a.rows)")
            }
        }
        let rows = idx?.count ?? a.rows, cols = columns.count
        func source(_ f: Int) -> (BinnedMatrix, Int) {
            (columns[f] >> 31 == 0 ? a : b!, Int(columns[f] & 0x7FFF_FFFF))
        }
        var categorical = Set<Int>()
        var distinct = [[Float]](repeating: [], count: cols)    // each numeric feature's edges, ascending
        var fits16 = a.requestedBins > 16
            && ProcessInfo.processInfo.environment["MACBOOST_BIN_AUTO"] != "0"
        for f in 0..<cols {
            let (m, c) = source(f)
            if m.categorical.contains(c) { categorical.insert(f); fits16 = false; continue }
            let ne = m.numBins - 2
            for k in 0..<ne where distinct[f].last != m.edges[c * ne + k] {
                distinct[f].append(m.edges[c * ne + k])
            }
            if distinct[f].count > 14 { fits16 = false }
        }
        let nBins = fits16 ? 16 : a.requestedBins
        let ne = nBins - 2
        var edges = [Float](repeating: 0, count: cols * ne)
        var lut = [UInt8]()
        for f in 0..<cols {
            let (m, c) = source(f)
            let sne = m.numBins - 2
            if m.numBins == nBins {
                for k in 0..<ne { edges[f * ne + k] = m.edges[c * sne + k] }
                continue
            }
            guard !categorical.contains(f), distinct[f].count <= ne else {
                throw MacBoostError.internalError("column \(c) cannot be relabelled to \(nBins) bins")
            }
            for k in 0..<ne { edges[f * ne + k] = distinct[f][min(k, distinct[f].count - 1)] }
            if lut.isEmpty {
                lut = (0..<cols * 256).map { UInt8($0 & 255) }
            }
            // Old bin -> new bin: the bin its upper edge falls in (bin_data's search).
            for bin in 0..<256 {
                var to = nBins - 1                                   // missing
                if bin == m.numBins - 2 {
                    to = nBins - 2                                   // above every edge
                } else if bin < m.numBins - 2 {
                    let v = m.edges[c * sne + bin]
                    var lo = 0, hi = nBins - 2
                    while lo < hi {
                        let mid = (lo + hi) >> 1
                        if v > edges[f * ne + mid] { lo = mid + 1 } else { hi = mid }
                    }
                    to = lo
                }
                lut[f * 256 + bin] = UInt8(to)
            }
        }
        // Leading columns that are `a`'s own, in place and unchanged: whole
        // tiles of them are `a`'s pages mapped again.
        let tiles = (cols + 7) / 8
        var kept = 0
        if idx == nil && a.numBins == nBins {
            while kept < min(cols, a.cols) && columns[kept] == UInt32(kept) { kept += 1 }
        }
        let keptTiles = kept == cols && cols == a.cols ? tiles : kept / 8
        let keptBytes = keptTiles * rows * 8
        let page = Int(getpagesize())
        let (bins, shared) = engine.makeBuffer(sharing: a.bins, sharedBytes: keptBytes / page * page,
                                               length: rows * tiles * 8)
        if keptBytes > shared {
            memcpy(bins.contents() + shared, a.bins.contents() + shared, keptBytes - shared)
        }
        if keptTiles < tiles {
            let cb = engine.queue.makeCommandBuffer()!
            engine.dispatch(cb, "take_columns",
                            buffers: [a.bins, (b ?? a).bins, bins, engine.makeBuffer(columns),
                                      engine.makeBuffer(idx?.map { UInt32($0) } ?? [0]),
                                      engine.makeBuffer(lut.isEmpty ? [0] : lut)],
                            params: TakeParams(srcRows: UInt32(a.rows), dstRows: UInt32(rows),
                                               dstCols: UInt32(cols), firstTile: UInt32(keptTiles),
                                               flags: (idx == nil ? 0 : 1) | (lut.isEmpty ? 0 : 2)),
                            grid: MTLSize(width: rows, height: tiles - keptTiles, depth: 1),
                            threadgroup: MTLSize(width: 256, height: 1, depth: 1))
            cb.commit()
            cb.waitUntilCompleted()
        }
        var names: [String]?
        if a.featureNames != nil && b?.featureNames != nil || b == nil && a.featureNames != nil {
            names = (0..<cols).map { let (m, c) = source($0); return m.featureNames![c] }
        }
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins, requestedBins: a.requestedBins,
                            categorical: categorical, edges: edges, bins: bins,
                            featureNames: names, sharedBytes: shared)
    }

    /// Train on a binned matrix. `validBinned`, when given, must share the
    /// training matrix's binning (build it with `reference:`); its labels and
    /// groups come from `valid` (whose featureMajor may be empty).
    @discardableResult
    public func fit(binned m: BinnedMatrix, labels: [Float], weights: [Float]? = nil,
                    valid: EvalSet? = nil, validBinned: BinnedMatrix? = nil,
                    earlyStoppingRounds: Int = 0, evalEvery: Int = 0,
                    initModel: MacBooster? = nil,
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
                           initModel: initModel, progress: progress)
    }
}

struct TakeParams {
    var srcRows: UInt32; var dstRows: UInt32; var dstCols: UInt32; var firstTile: UInt32; var flags: UInt32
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
