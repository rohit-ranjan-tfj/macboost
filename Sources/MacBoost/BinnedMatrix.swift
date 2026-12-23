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
    /// Where each feature is in `bins`.
    let layout: BinLayout

    init(rows: Int, cols: Int, numBins: Int, requestedBins: Int, categorical: Set<Int>,
         edges: [Float], bins: MTLBuffer, layout: BinLayout, featureNames: [String]?,
         sharedBytes: Int = 0) {
        self.rows = rows; self.cols = cols; self.numBins = numBins
        self.requestedBins = requestedBins
        self.categorical = categorical; self.edges = edges; self.bins = bins
        self.layout = layout
        self.featureNames = featureNames; self.sharedBytes = sharedBytes
    }

    /// Size of the binned matrix in bytes: per row, an 8-byte word for every
    /// 16 features stored at 4 bits and every 8 stored at 8 bits.
    public var byteCount: Int { rows * layout.tiles * 8 }

    /// True when `other` maps raw values to bins exactly as this matrix does.
    public func sharesBinning(with other: BinnedMatrix) -> Bool {
        other.cols == cols && other.numBins == numBins && other.categorical == categorical
            && other.edges == edges
    }

    /// The lanes the bins are stored in, and the features stored at 4 bits.
    public var histLanes: (lanes: HistLanes, fourBit: [Bool]) { (layout.lanes, layout.fourBit) }

    var gpuBinned: MacBooster.GPUBinned {
        MacBooster.GPUBinned(bins: bins, layout: layout, edges: edges, categorical: categorical,
                             numBins: numBins)
    }
}

/// The lanes a binned matrix is stored in, which are the lanes a fit's
/// histograms read. Bin indices that fit in 4 bits are stored 16 features to
/// an 8-byte row word instead of 8 (half the memory and half the gathered
/// bytes, 16 x 16 threadgroup tables instead of 8 x 256); the trees are the
/// same either way.
public enum HistLanes: Int {
    /// Every feature at 8 bits.
    case wide = 0
    /// Every bin index fits in 4 bits (at most 16 bins).
    case packed = 1
    /// More than 16 bins, but most features are narrow (at most 14 distinct
    /// edges, `Binner.narrowLevels`): those are stored at 4 bits and the
    /// others at 8.
    case mixed = 2
}

/// Where each feature of a binned matrix is stored. The matrix is 8-byte
/// tiles per row, tile-major (tile t of row i is the word at t * rows + i).
/// The features stored at 4 bits come first, in order, 16 to a tile; then the
/// others, 8 to a tile. A 4-bit lane holds the bin index, or with more than
/// 16 bins a narrow feature's bin: 0..13 as they are, the top data bin as 14
/// and the missing bin as 15 (the only bins its rows are ever in).
struct BinLayout: Equatable {
    let numBins: Int
    let fourBit: [Bool]
    let tiles4: Int             // tiles of 4-bit features
    let tiles: Int
    let stride: Int             // feature-map entries per tile
    /// tile * stride + lane -> feature; UInt32.max for an empty lane.
    let featMap: [UInt32]
    /// feature -> tile << 13 | lane << 9 | (4-bit ? 256 : 0) | what a 4-bit
    /// code of 14 or 15 gains to become its bin (the shaders' bin_at).
    let pos: [UInt32]

    init(numBins: Int, fourBit: [Bool]) {
        self.numBins = numBins; self.fourBit = fourBit
        let cols = fourBit.count
        tiles4 = (fourBit.reduce(0) { $0 + ($1 ? 1 : 0) } + 15) / 16
        stride = tiles4 > 0 ? 16 : 8
        var pos = [UInt32](repeating: 0, count: cols)
        var placed4 = 0, placed8 = 0
        for f in 0..<cols {
            if fourBit[f] {
                pos[f] = UInt32(placed4 / 16) << 13 | UInt32(placed4 % 16) << 9 | 256
                    | UInt32(max(numBins - 16, 0))
                placed4 += 1
            } else {
                pos[f] = UInt32(tiles4 + placed8 / 8) << 13 | UInt32(placed8 % 8) << 9
                placed8 += 1
            }
        }
        tiles = tiles4 + (placed8 + 7) / 8
        var map = [UInt32](repeating: UInt32.max, count: tiles * stride)
        for f in 0..<cols { map[Int(pos[f] >> 13) * stride + Int(pos[f] >> 9 & 15)] = UInt32(f) }
        self.pos = pos; featMap = map
    }

    /// Every feature at 8 bits, in order.
    static func wide(cols: Int, numBins: Int) -> BinLayout {
        BinLayout(numBins: numBins, fourBit: [Bool](repeating: false, count: cols))
    }

    var lanes: HistLanes { tiles4 == 0 ? .wide : numBins <= 16 ? .packed : .mixed }
    func tile(_ f: Int) -> Int { Int(pos[f] >> 13) }
    func lane(_ f: Int) -> Int { Int(pos[f] >> 9 & 15) }

    /// The tiles holding features `feats`: one run of 4-bit tiles and one of
    /// 8-bit tiles, either of which may be empty.
    func tileRuns(of feats: Range<Int>) -> [Range<Int>] {
        var lo = [Int.max, Int.max], hi = [-1, -1]
        for f in feats {
            let k = fourBit[f] ? 0 : 1
            lo[k] = min(lo[k], tile(f)); hi[k] = max(hi[k], tile(f))
        }
        return (0..<2).filter { hi[$0] >= 0 }.map { lo[$0]..<(hi[$0] + 1) }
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
    /// The layout bins with these edges are stored in.
    static func layout(edges: [Float], cols: Int, numBins: Int, categorical: Set<Int>) -> BinLayout {
        BinLayout(numBins: numBins, fourBit: histLanes(edges: edges, cols: cols, numBins: numBins,
                                                       categorical: categorical).fourBit)
    }

    /// The lanes for these bins (MACBOOST_BIN4=0 forces `wide`), and which
    /// features are stored at 4 bits.
    static func histLanes(edges: [Float], cols: Int, numBins: Int,
                          categorical: Set<Int>) -> (lanes: HistLanes, fourBit: [Bool]) {
        let none = [Bool](repeating: false, count: cols)
        guard ProcessInfo.processInfo.environment["MACBOOST_BIN4"] != "0" else { return (.wide, none) }
        if numBins <= 16 { return (.packed, [Bool](repeating: true, count: cols)) }
        var narrow = none
        for f in 0..<cols where !categorical.contains(f) {
            narrow[f] = Binner.narrowLevels(edges, feature: f, numEdges: numBins - 2) != nil
        }
        // Mixed lanes when they take at most 3/4 of the tiles 8-bit lanes would.
        let n = narrow.reduce(0) { $0 + ($1 ? 1 : 0) }
        let packedTiles = (n + 15) / 16 + (cols - n + 7) / 8
        return n > 0 && packedTiles * 4 <= ((cols + 7) / 8) * 3 ? (.mixed, narrow) : (.wide, none)
    }

    /// A matrix with no rows that carries a binning (the booster's
    /// categorical features, `edges` as `cols` rows of ascending upper
    /// edges): pass it as `reference` to bin data with these edges.
    public func binning(edges: [Float], cols: Int) throws -> BinnedMatrix {
        guard cols > 0, edges.count % cols == 0 else {
            throw MacBoostError.invalidInput("edges must hold the same number of values per feature")
        }
        let numEdges = edges.count / cols
        guard numEdges >= 2 && numEdges <= 254 else {
            throw MacBoostError.invalidInput("edges must have 2...254 values per feature, got \(numEdges)")
        }
        for f in 0..<cols {
            for k in 0..<numEdges {
                let v = edges[f * numEdges + k]
                guard v.isFinite && (k == 0 || v >= edges[f * numEdges + k - 1]) else {
                    throw MacBoostError.invalidInput("edges of feature \(f) must be finite and ascending")
                }
            }
        }
        let layout = MacBooster.layout(edges: edges, cols: cols, numBins: numEdges + 2,
                                       categorical: params.categoricalFeatures)
        return BinnedMatrix(rows: 0, cols: cols, numBins: numEdges + 2,
                            requestedBins: max(params.numBins, numEdges + 2),
                            categorical: params.categoricalFeatures, edges: edges,
                            bins: engine.makeBuffer(length: 16), layout: layout, featureNames: nil)
    }

    /// Edges for raw float input (shared by fit and makeBinned): quantile
    /// edges with the exact-bin check, or levels; then the automatic 16-bin
    /// compaction. Returns the edges and the bin count chosen. `rowList`:
    /// the edges come from these rows only.
    func computeRawEdges(view X: MatrixView, numBins: Int,
                  categorical: Set<Int>, mode: BinMode,
                  rowList: [UInt32]? = nil) throws -> ([Float], Int) {
        let rows = rowList?.count ?? X.rows, cols = X.cols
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
                                                        out: eb + f * numEdges, fullPass: true,
                                                        rowList: rowList)
                        }
                    }
                }
            }
            for f in 0..<cols where tops[f].isNaN && !categorical.contains(f) {
                var anyValue = false
                for i in 0..<rows where !X.value(rowList.map { Int($0[i]) } ?? i, f).isNaN {
                    anyValue = true; break
                }
                if anyValue {
                    throw MacBoostError.invalidInput(
                        "bin_mode=\"levels\": feature \(f) has more than \(nBins - 1) distinct " +
                        "values (raise max_bin or use bin_mode=\"quantile\")")
                }
            }
        } else {
            var tops: [Float]
            (e, tops) = Binner.computeEdgesChecked(view: X, numBins: nBins, categorical: categorical,
                                                   rowList: rowList)
            // Exact bins chosen from a subsample: one GPU pass checks every row
            // falls on a sampled value; features that miss one get a full pass.
            if tops.contains(where: { !$0.isNaN }) {
                let flags = engine.makeBuffer(length: cols)
                memset(flags.contents(), 0, cols)
                let xBuf = engine.borrowOrCopy(X.base, length: X.rows * cols * 4).buffer
                let cb = engine.queue.makeCommandBuffer()!
                engine.dispatch(cb, "check_exact_bins",
                                buffers: [xBuf, engine.makeBuffer(e), engine.makeBuffer(tops), flags,
                                          engine.makeBuffer(rowList ?? [0])],
                                params: BinParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                  numBins: UInt32(nBins),
                                                  rowStride: UInt32(X.rowStride),
                                                  colStride: UInt32(X.colStride),
                                                  useRows: rowList == nil ? 0 : 1),
                                grid: MTLSize(width: rows, height: cols, depth: 1),
                                threadgroup: MTLSize(width: 256, height: 1, depth: 1))
                try engine.run(cb)
                let fl = flags.contents().bindMemory(to: UInt8.self, capacity: cols)
                let numEdges = nBins - 2
                let step = max(1, rows / 200_000)
                e.withUnsafeMutableBufferPointer { ep in
                    for f in 0..<cols where fl[f] != 0 {
                        Binner.featureEdges(view: X, f: f, numBins: nBins, step: step,
                                            out: ep.baseAddress! + f * numEdges, fullPass: true,
                                            rowList: rowList)
                    }
                }
            }
        }
        if nBins > 16 && ProcessInfo.processInfo.environment["MACBOOST_BIN_AUTO"] != "0" {
            if categorical.isEmpty,
               let c = Binner.compactLowCardinality(e, cols: cols, numBins: nBins, targetBins: 16) {
                e = c
                nBins = 16
            } else {
                Binner.compactNarrowFeatures(&e, cols: cols, numBins: nBins, categorical: categorical)
            }
        }
        return (e, nBins)
    }

    /// Rows the edges are computed from, checked against the matrix.
    func edgeRowList(_ edgeRows: [Int]?, rows: Int) throws -> [UInt32]? {
        guard let edgeRows else { return nil }
        guard !edgeRows.isEmpty, edgeRows.allSatisfy({ $0 >= 0 && $0 < rows }) else {
            throw MacBoostError.invalidInput("edge rows must be non-empty and within 0..<\(rows)")
        }
        return edgeRows.map { UInt32($0) }
    }

    /// Bin a float matrix once (the booster's numBins and categorical
    /// features; or `reference`'s binning). `edgeRows`: compute the edges
    /// from these rows only; every row is binned with them.
    public func makeBinned(view X: MatrixView, mode: BinMode = .quantile,
                           reference: BinnedMatrix? = nil,
                           edgeRows: [Int]? = nil) throws -> BinnedMatrix {
        let rows = X.rows, cols = X.cols
        guard rows > 0 && cols > 0 else { throw MacBoostError.invalidInput("empty matrix") }
        if let r = reference, r.cols != cols {
            throw MacBoostError.invalidInput("reference has \(r.cols) features, X has \(cols)")
        }
        let categorical = reference?.categorical ?? params.categoricalFeatures
        try validateCategoricals(X, rows: rows, cols: cols)
        let (edges, nBins) = try reference.map { ($0.edges, $0.numBins) }
            ?? computeRawEdges(view: X, numBins: params.numBins,
                        categorical: categorical, mode: mode,
                        rowList: edgeRowList(edgeRows, rows: rows))
        let layout = reference?.layout
            ?? MacBooster.layout(edges: edges, cols: cols, numBins: nBins, categorical: categorical)
        let bins = try binFloats(X, edges: edges, layout: layout, categorical: categorical)
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins,
                            requestedBins: reference?.requestedBins ?? params.numBins,
                            categorical: categorical, edges: edges, bins: bins, layout: layout,
                            featureNames: reference?.featureNames)
    }

    /// `X` binned with `edges` into a new matrix in `layout`, a slice of the
    /// input at a time.
    func binFloats(_ X: MatrixView, edges: [Float], layout: BinLayout,
                   categorical: Set<Int>) throws -> MTLBuffer {
        try engine.checkBufferLength(X.rows * layout.tiles * 8, "the binned matrix")
        let bins = engine.makeBuffer(length: X.rows * layout.tiles * 8)
        var featFlags = [UInt8](repeating: 0, count: X.cols)
        for f in categorical { featFlags[f] = 1 }
        let fixed = [engine.makeBuffer(edges), bins, engine.makeBuffer(featFlags),
                     engine.makeBuffer(layout.featMap)]
        try engine.forEachSlice(X.base, valueBytes: 4, rows: X.rows, cols: X.cols,
                                rowStride: X.rowStride, colStride: X.colStride) { xBuf, offset, r, c in
            let cb = engine.queue.makeCommandBuffer()!
            for t in layout.tileRuns(of: c) {
                engine.dispatch(cb, "bin_data", buffers: [xBuf] + fixed,
                                params: BinParams(numSamples: UInt32(X.rows), numFeatures: UInt32(X.cols),
                                                  numBins: UInt32(layout.numBins),
                                                  rowStride: UInt32(X.rowStride),
                                                  colStride: UInt32(X.colStride),
                                                  row0: UInt32(r.lowerBound), feat0: UInt32(c.lowerBound),
                                                  sliceFeatures: UInt32(c.count),
                                                  tile0: UInt32(t.lowerBound),
                                                  stride: UInt32(layout.stride),
                                                  wideStart: UInt32(layout.tiles4)),
                                grid: MTLSize(width: r.count, height: t.count, depth: 1),
                                threadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                offsets: [offset, 0, 0, 0, 0])
            }
            try engine.run(cb)
        }
        return bins
    }

    /// Bin 8-bit integer codes (uint8, or int8 when `signed`) without
    /// widening them to float. Every row is counted, so features with at
    /// most numBins - 1 distinct codes get one bin per code; more distinct
    /// codes get quantile edges from the exact counts. `missingCode` (if
    /// given) marks a missing value. Thresholds are in code units, so the
    /// model predicts on the same codes as floats. `edgeRows`: count only
    /// these rows for the edges; every row is binned with them.
    public func makeBinned(codes: UnsafeRawPointer, signed: Bool, rows: Int, cols: Int,
                           rowMajor: Bool, missingCode: Int? = nil,
                           reference: BinnedMatrix? = nil,
                           edgeRows: [Int]? = nil) throws -> BinnedMatrix {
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
            let rowList = try edgeRowList(edgeRows, rows: rows)
            let counted = rowList?.count ?? rows
            let chunks = max(1, min(64, counted / 65_536))
            var partial = [[UInt32]](repeating: [], count: chunks)
            partial.withUnsafeMutableBufferPointer { pp in
                let pb = pp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: chunks) { c in
                    var cnt = [UInt32](repeating: 0, count: cols * 256)
                    let r0 = counted * c / chunks, r1 = counted * (c + 1) / chunks
                    cnt.withUnsafeMutableBufferPointer { cp in
                        for j in r0..<r1 {
                            let row = p + (rowList.map { Int($0[j]) } ?? j) * rowStride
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
            if nBins > 16 && ProcessInfo.processInfo.environment["MACBOOST_BIN_AUTO"] != "0" {
                if categorical.isEmpty,
                   let c = Binner.compactLowCardinality(edges, cols: cols, numBins: nBins, targetBins: 16) {
                    edges = c
                    nBins = 16
                } else {
                    Binner.compactNarrowFeatures(&edges, cols: cols, numBins: nBins,
                                                 categorical: categorical)
                }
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
        let layout = reference?.layout
            ?? MacBooster.layout(edges: edges, cols: cols, numBins: nBins, categorical: categorical)
        try engine.checkBufferLength(rows * layout.tiles * 8, "the binned matrix")
        let bins = engine.makeBuffer(length: rows * layout.tiles * 8)
        let fixed = [engine.makeBuffer(lut), bins, engine.makeBuffer(layout.featMap)]
        try engine.forEachSlice(codes, valueBytes: 1, rows: rows, cols: cols,
                                rowStride: rowStride, colStride: colStride) { xBuf, offset, r, c in
            let cb = engine.queue.makeCommandBuffer()!
            for t in layout.tileRuns(of: c) {
                engine.dispatch(cb, "bin_codes", buffers: [xBuf] + fixed,
                                params: CodeBinParams(numSamples: UInt32(rows), numFeatures: UInt32(cols),
                                                      numBins: UInt32(nBins), rowStride: UInt32(rowStride),
                                                      colStride: UInt32(colStride),
                                                      row0: UInt32(r.lowerBound),
                                                      feat0: UInt32(c.lowerBound),
                                                      sliceFeatures: UInt32(c.count),
                                                      tile0: UInt32(t.lowerBound),
                                                      stride: UInt32(layout.stride),
                                                      wideStart: UInt32(layout.tiles4)),
                                grid: MTLSize(width: r.count, height: t.count, depth: 1),
                                threadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                offsets: [offset, 0, 0, 0])
            }
            try engine.run(cb)
        }
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins,
                            requestedBins: reference?.requestedBins ?? params.numBins,
                            categorical: categorical, edges: edges, bins: bins, layout: layout,
                            featureNames: reference?.featureNames)
    }

    /// Rows `idx` of `m` (in that order), gathered on the GPU.
    public func subset(_ m: BinnedMatrix, rows idx: [Int]) throws -> BinnedMatrix {
        guard !idx.isEmpty, idx.allSatisfy({ $0 >= 0 && $0 < m.rows }) else {
            throw MacBoostError.invalidInput("subset rows must be non-empty and within 0..<\(m.rows)")
        }
        let numTiles = m.layout.tiles
        try engine.checkBufferLength(idx.count * numTiles * 8, "the binned matrix")
        let out = engine.makeBuffer(length: idx.count * numTiles * 8)
        let cb = engine.queue.makeCommandBuffer()!
        engine.dispatch(cb, "gather_rows",
                        buffers: [m.bins, out, engine.makeBuffer(idx.map { UInt32($0) })],
                        params: GatherParams(srcRows: UInt32(m.rows), dstRows: UInt32(idx.count),
                                             numTiles: UInt32(numTiles)),
                        grid: MTLSize(width: idx.count, height: numTiles, depth: 1),
                        threadgroup: MTLSize(width: 256, height: 1, depth: 1))
        try engine.run(cb)
        return BinnedMatrix(rows: idx.count, cols: m.cols, numBins: m.numBins,
                            requestedBins: m.requestedBins,
                            categorical: m.categorical, edges: m.edges, bins: out, layout: m.layout,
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
        let layout = MacBooster.layout(edges: edges, cols: cols, numBins: nBins,
                                       categorical: categorical)
        let tiles = layout.tiles
        // Leading tiles that hold what `a`'s do, lane for lane (its own
        // columns, unchanged): they are `a`'s pages mapped again.
        func isKept(_ t: Int) -> Bool {
            guard t < a.layout.tiles, (t < layout.tiles4) == (t < a.layout.tiles4) else { return false }
            for lane in 0..<(t < layout.tiles4 ? 16 : 8) {
                let f = layout.featMap[t * layout.stride + lane]
                let c = a.layout.featMap[t * a.layout.stride + lane]
                guard f == UInt32.max ? c == UInt32.max : columns[Int(f)] == c else { return false }
            }
            return true
        }
        var keptTiles = 0
        if idx == nil && a.numBins == nBins {
            while keptTiles < tiles && isKept(keptTiles) { keptTiles += 1 }
        }
        let keptBytes = keptTiles * rows * 8
        let page = Int(getpagesize())
        try engine.checkBufferLength(rows * tiles * 8, "the binned matrix")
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
                                      engine.makeBuffer(lut.isEmpty ? [0] : lut),
                                      engine.makeBuffer(a.layout.pos),
                                      engine.makeBuffer((b ?? a).layout.pos),
                                      engine.makeBuffer(layout.featMap)],
                            params: TakeParams(srcRows: UInt32(a.rows), dstRows: UInt32(rows),
                                               firstTile: UInt32(keptTiles),
                                               flags: (idx == nil ? 0 : 1) | (lut.isEmpty ? 0 : 2),
                                               stride: UInt32(layout.stride),
                                               wideStart: UInt32(layout.tiles4),
                                               numBins: UInt32(nBins)),
                            grid: MTLSize(width: rows, height: tiles - keptTiles, depth: 1),
                            threadgroup: MTLSize(width: 256, height: 1, depth: 1))
            try engine.run(cb)
        }
        var names: [String]?
        if a.featureNames != nil && b?.featureNames != nil || b == nil && a.featureNames != nil {
            names = (0..<cols).map { let (m, c) = source($0); return m.featureNames![c] }
        }
        return BinnedMatrix(rows: rows, cols: cols, numBins: nBins, requestedBins: a.requestedBins,
                            categorical: categorical, edges: edges, bins: bins, layout: layout,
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
            vv.binned = (vb.bins, vb.layout)
            v = vv
        }
        return try fitImpl(X: nil, prebinned: nil, gpuBinned: m.gpuBinned, rows: m.rows,
                           cols: m.cols, labels: labels, weights: weights, valid: v,
                           earlyStoppingRounds: earlyStoppingRounds, evalEvery: evalEvery,
                           initModel: initModel, progress: progress)
    }
}

struct TakeParams {
    var srcRows: UInt32; var dstRows: UInt32; var firstTile: UInt32; var flags: UInt32
    var stride: UInt32; var wideStart: UInt32; var numBins: UInt32
}
struct CodeBinParams {
    var numSamples: UInt32; var numFeatures: UInt32; var numBins: UInt32
    var rowStride: UInt32; var colStride: UInt32
    var row0: UInt32; var feat0: UInt32; var sliceFeatures: UInt32; var tile0: UInt32
    var stride: UInt32; var wideStart: UInt32
}
struct GatherParams { var srcRows: UInt32; var dstRows: UInt32; var numTiles: UInt32 }

extension MetalEngine {
    /// `length` bytes of the caller's memory from byte `offset` on: a buffer,
    /// and where the first of those bytes is in it. Nothing is copied when
    /// the memory is page-aligned (large numpy arrays are): the buffer is then
    /// the whole pages around the range. A copy otherwise. Read-only use,
    /// valid while the caller's memory is.
    func borrowOrCopy(_ p: UnsafeRawPointer, offset: Int = 0,
                      length: Int) -> (buffer: MTLBuffer, offset: Int) {
        let page = Int(getpagesize())
        let first = offset / page * page
        if ProcessInfo.processInfo.environment["MACBOOST_ZERO_COPY"] != "0",
           Int(bitPattern: p) % page == 0, length >= page,
           let b = device.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: p + first),
                                     length: (offset + length - first + page - 1) / page * page,
                                     options: .storageModeShared, deallocator: nil) {
            return (b, offset - first)
        }
        return (makeBuffer(bytes: p + offset, length: length), 0)
    }

    /// Input bytes one binning dispatch reads. A command buffer needs every
    /// buffer it touches resident at once, so binning a matrix in one dispatch
    /// needs input + bins inside the GPU's working set, and fails beyond it;
    /// slice by slice it needs the bins and one slice.
    /// MACBOOST_BIN_SLICE_BYTES sets it (the tests use small slices).
    var binSliceBytes: Int {
        ProcessInfo.processInfo.environment["MACBOOST_BIN_SLICE_BYTES"].flatMap { Int($0) } ?? 1 << 30
    }

    /// Run `body` over a rows x cols matrix of `valueBytes`-byte values at
    /// `base` (strides in values), a slice of at most binSliceBytes at a
    /// time: whole rows of a row-major matrix, whole features of a
    /// feature-major one. `body` gets the slice as a buffer, the byte offset
    /// of its first value, and the rows and features it holds.
    func forEachSlice(_ base: UnsafeRawPointer, valueBytes: Int, rows: Int, cols: Int,
                      rowStride: Int, colStride: Int,
                      _ body: (MTLBuffer, Int, Range<Int>, Range<Int>) throws -> Void) throws {
        let byRows = rowStride >= colStride
        let count = byRows ? rows : cols                 // the axis the slices cut
        let stride = byRows ? rowStride : colStride      // values from one row (feature) to the next
        let within = byRows ? (cols - 1) * colStride : (rows - 1) * rowStride   // its last value, from its first
        let step = max(1, binSliceBytes / valueBytes / stride)
        var i0 = 0
        while i0 < count {
            let i1 = min(count, i0 + step)
            try autoreleasepool {                        // the slice's buffer goes before the next is made
                let (buf, offset) = borrowOrCopy(base, offset: i0 * stride * valueBytes,
                                                 length: ((i1 - i0 - 1) * stride + within + 1) * valueBytes)
                try body(buf, offset, byRows ? i0..<i1 : 0..<rows, byRows ? 0..<cols : i0..<i1)
            }
            i0 = i1
        }
    }
}
