import Foundation
import XCTest
@testable import MacBoost

/// Binned matrices built from other binned matrices (hstack, column and row
/// subsets) train exactly like one binned from the same values, share memory
/// where they can, and accept a warm start.
final class BinnedMatrixTests: XCTestCase {
    let rows = 20_000

    /// Feature-major columns: `few` take 5 levels (and some NaN), the rest are continuous.
    func makeData(few: Int, continuous: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(seed: seed)
        var X = [Float](repeating: 0, count: rows * (few + continuous))
        for f in 0..<(few + continuous) {
            for i in 0..<rows {
                let u = rng.uniform()
                X[f * rows + i] = f < few ? (u < 0.02 ? .nan : Float(Int(u * 5))) : Float(u * 6 - 3)
            }
        }
        return X
    }

    func labels(_ X: [Float], cols: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix64(seed: seed)
        return (0..<rows).map { i in
            let a = X[i], b = X[(cols - 1) * rows + i]
            return (a.isNaN ? 0 : a) - (b.isNaN ? 0 : b) + Float(rng.uniform())
        }
    }

    func binned(_ X: [Float], cols: Int, reference: BinnedMatrix? = nil) throws -> BinnedMatrix {
        try X.withUnsafeBufferPointer {
            try MacBooster(params: BoosterParams()).makeBinned(
                view: MatrixView(base: $0.baseAddress!, rows: rows, cols: cols, rowMajor: false),
                reference: reference)
        }
    }

    func fit(_ m: BinnedMatrix, _ y: [Float], trees: Int = 20, initModel: MacBooster? = nil) throws -> MacBooster {
        var p = BoosterParams(); p.numTrees = trees; p.maxDepth = 5
        let b = try MacBooster(params: p)
        try b.fit(binned: m, labels: y, initModel: initModel)
        return b
    }

    func assertSameTrees(_ a: MacBooster, _ b: MacBooster, _ what: String) {
        XCTAssertEqual(a.trees.count, b.trees.count, what)
        for (s, t) in zip(a.trees, b.trees) {
            XCTAssertEqual(s.feature, t.feature, what)
            XCTAssertEqual(s.threshold, t.threshold, what)
            XCTAssertEqual(s.leaf, t.leaf, what)
            XCTAssertEqual(s.gain, t.gain, what)
        }
    }

    func testHstackEqualsBinningTheWholeMatrixAndSharesTheFirst() throws {
        let cols = 21, extra = 5
        let X = makeData(few: cols + extra, continuous: 0, seed: 1)
        let y = labels(X, cols: cols + extra, seed: 2)
        let tool = try MacBooster(params: BoosterParams())
        let a = try binned(Array(X[..<(cols * rows)]), cols: cols)
        let b = try binned(Array(X[(cols * rows)...]), cols: extra)
        let whole = try binned(X, cols: cols + extra)
        let stacked = try tool.hstack(a, b)
        XCTAssertEqual([stacked.cols, stacked.numBins, whole.numBins], [cols + extra, 16, 16])
        XCTAssertEqual(stacked.edges, whole.edges)
        assertSameTrees(try fit(stacked, y), try fit(whole, y), "hstack")

        // The whole tile of `a` (16 columns at 4 bits, 8 bytes a row) is its own pages,
        // to a page boundary: a write through `a` shows in the stacked matrix. (A machine
        // that cannot map the pages copies them instead; a hosted CI runner is allowed to.)
        XCTAssertEqual(stacked.byteCount, rows * 8 * ((cols + extra + 15) / 16))
        if stacked.sharedBytes > 0 || ProcessInfo.processInfo.environment["CI"] == nil {
            let page = Int(getpagesize())
            XCTAssertEqual(stacked.sharedBytes, rows * 8 * (cols / 16) / page * page)
            let mine = a.bins.contents().assumingMemoryBound(to: UInt8.self)
            let theirs = stacked.bins.contents().assumingMemoryBound(to: UInt8.self)
            let was = mine[5]
            mine[5] = was ^ 1
            XCTAssertEqual(theirs[5], was ^ 1, "the shared prefix is the same memory")
            mine[5] = was
        }

        // Rows and columns of the result, against binning them directly.
        let keep = Array(stride(from: 0, to: rows, by: 3))
        let pick = [22, 3, 17, 4, 25]
        let sub = try tool.subset(stacked, rows: keep, cols: pick)
        let direct = try tool.subset(tool.subset(whole, rows: nil, cols: pick), rows: keep)
        let ySub = keep.map { y[$0] }
        assertSameTrees(try fit(sub, ySub), try fit(direct, ySub), "rows and columns")
        XCTAssertThrowsError(try tool.subset(stacked, rows: nil, cols: [cols + extra]))
    }

    func testColumnsWithDifferentBinCountsAreRelabelled() throws {
        let few = 11, continuous = 2
        let X = makeData(few: few, continuous: continuous, seed: 3)
        let y = labels(X, cols: few + continuous, seed: 4)
        let tool = try MacBooster(params: BoosterParams())
        let a = try binned(Array(X[..<(few * rows)]), cols: few)
        let b = try binned(Array(X[(few * rows)...]), cols: continuous)
        let whole = try binned(X, cols: few + continuous)
        XCTAssertEqual([a.numBins, b.numBins, whole.numBins], [16, 256, 256])
        let stacked = try tool.hstack(a, b)
        XCTAssertEqual(stacked.numBins, 256)
        XCTAssertEqual(stacked.sharedBytes, 0, "relabelled columns are a copy")
        assertSameTrees(try fit(stacked, y), try fit(whole, y), "widened")
        // Without the continuous columns the matrix goes back to 16 bins.
        let narrow = try tool.subset(whole, rows: nil, cols: Array(0..<few))
        XCTAssertEqual(narrow.numBins, 16)
        XCTAssertEqual(narrow.edges, a.edges)
        assertSameTrees(try fit(narrow, y), try fit(a, y), "narrowed")
    }

    func testWarmStartOnBinnedRowsEqualsOneFit() throws {
        let cols = 9
        let X = makeData(few: 6, continuous: 3, seed: 5)
        let y = labels(X, cols: cols, seed: 6)
        let m = try binned(X, cols: cols)
        let first = try fit(m, y, trees: 12)
        let more = try fit(m, y, trees: 8, initModel: first)
        let whole = try fit(m, y, trees: 20)
        assertSameTrees(more, whole, "warm start")
        XCTAssertEqual(more.predict(featureMajor: X, rows: rows, cols: cols),
                       whole.predict(featureMajor: X, rows: rows, cols: cols))
        // A model whose thresholds are not this matrix's edges is refused.
        var p = BoosterParams(); p.numBins = 32
        let coarse = try X.withUnsafeBufferPointer {
            try MacBooster(params: p).makeBinned(
                view: MatrixView(base: $0.baseAddress!, rows: rows, cols: cols, rowMajor: false))
        }
        XCTAssertThrowsError(try fit(coarse, y, trees: 2, initModel: first))
    }

    /// Narrow columns next to a few wide ones: histograms read the narrow
    /// ones at 4 bits, and the trees are those of the 8-bit path.
    func testNarrowColumnsBesideWideOnesKeepFourBitLanes() throws {
        let few = 60, cols = 64
        let X = makeData(few: few, continuous: cols - few, seed: 7)
        let y = labels(X, cols: cols, seed: 8)
        let m = try binned(X, cols: cols)
        XCTAssertEqual(m.numBins, 256)
        let (lanes, fourBit) = m.histLanes
        XCTAssertEqual(lanes, .mixed)
        XCTAssertEqual(fourBit, (0..<cols).map { $0 < few })
        func fitBoth(_ fraction: Float, _ leaves: Int?) throws -> MacBooster {
            var p = BoosterParams(); p.numTrees = 15; p.maxDepth = leaves == nil ? 5 : 8
            p.numLeaves = leaves
            p.featureFraction = fraction; p.seed = 3
            let b = try MacBooster(params: p)
            try b.fit(binned: m, labels: y)
            return b
        }
        // The matrix is stored in those lanes: 4 tiles of narrow columns and 1 of wide ones.
        XCTAssertEqual(m.byteCount, rows * 8 * 5)
        // Depth-wise with and without column sampling, and leaf-wise: the same splits,
        // leaves and gains as the 8-bit path, whose split search is one thread per feature.
        // Under MACBOOST_BIN4=0 a fit reads an 8-bit copy of this matrix, and a matrix
        // binned then is stored at 8 bits.
        for (fraction, leaves): (Float, Int?) in [(1.0, nil), (0.3, nil), (0.6, 20)] {
            let mixed = try fitBoth(fraction, leaves)
            setenv("MACBOOST_BIN4", "0", 1)
            defer { unsetenv("MACBOOST_BIN4") }
            XCTAssertEqual(m.histLanes.lanes, .mixed)
            XCTAssertEqual(MacBooster.layout(edges: m.edges, cols: cols, numBins: m.numBins,
                                             categorical: m.categorical).lanes, .wide)
            assertSameTrees(mixed, try fitBoth(fraction, leaves),
                            "8-bit lanes, feature fraction \(fraction), leaves \(String(describing: leaves))")
            if leaves != nil {
                let eight = try binned(X, cols: cols)
                XCTAssertEqual(eight.histLanes.lanes, .wide)
                XCTAssertEqual(eight.byteCount, rows * cols)
                let b = try MacBooster(params: mixed.params)
                try b.fit(binned: eight, labels: y)
                assertSameTrees(mixed, b, "a matrix stored at 8 bits")
            }
        }
        // All narrow: 16 bins, every column at 4 bits.
        let narrow = try binned(Array(X[0..<(few * rows)]), cols: few)
        XCTAssertEqual(narrow.numBins, 16)
        XCTAssertEqual(narrow.histLanes.lanes, .packed)
    }

    /// Every bin of `m`, feature-major, read through its layout as the shaders read it.
    func allBins(_ m: BinnedMatrix) -> [UInt8] {
        let p = m.bins.contents().assumingMemoryBound(to: UInt8.self)
        var out = [UInt8](repeating: 0, count: m.rows * m.cols)
        for f in 0..<m.cols {
            let pos = Int(m.layout.pos[f]), lane = pos >> 9 & 15
            for i in 0..<m.rows {
                let tile = ((pos >> 13) * m.rows + i) * 8
                if pos & 256 == 0 {
                    out[f * m.rows + i] = p[tile + lane]
                } else {
                    let code = Int(p[tile + lane / 2]) >> (lane % 2 * 4) & 15
                    out[f * m.rows + i] = UInt8(code < 14 ? code : code + (pos & 255))
                }
            }
        }
        return out
    }

    /// A matrix is stored in 4-bit lanes where its bins allow it. Whatever made it
    /// (floats, codes, a slice at a time, a reference, hstack, column and row
    /// subsets), every bin is the one 8-bit storage holds.
    func testPackedStorageHoldsTheSameBinsAsEightBit() throws {
        let few = 37, cols = 43            // 3 tiles at 4 bits, the last part full, and 1 at 8
        let X = makeData(few: few, continuous: cols - few, seed: 12)
        let codes: [UInt8] = X.map { $0.isNaN ? 255 : UInt8(($0 + 3) * 30) }
        var rowMajor = [Float](repeating: 0, count: rows * cols)
        for f in 0..<cols { for i in 0..<rows { rowMajor[i * cols + f] = X[f * rows + i] } }
        let tool = try MacBooster(params: BoosterParams())
        let picked = [40, 3, 3, 17, 42, 36, 0] + Array(5..<30)
        let someRows = Array(stride(from: rows - 1, to: 0, by: -7))
        func build() throws -> [BinnedMatrix] {
            let m = try binned(X, cols: cols)
            let c = try codes.withUnsafeBytes {
                try tool.makeBinned(codes: $0.baseAddress!, signed: false, rows: rows, cols: cols,
                                    rowMajor: false, missingCode: 255)
            }
            let narrow = try tool.subset(m, rows: nil, cols: Array(0..<few))      // 16 bins
            return [m, c, narrow,
                    try rowMajor.withUnsafeBufferPointer {
                        try tool.makeBinned(view: MatrixView(base: $0.baseAddress!, rows: rows,
                                                             cols: cols, rowMajor: true))
                    },
                    try binned(X, cols: cols, reference: c),
                    try tool.subset(m, rows: nil, cols: picked),
                    try tool.subset(m, rows: someRows, cols: picked),
                    try tool.subset(m, rows: someRows),
                    try tool.hstack(narrow, tool.subset(m, rows: nil, cols: Array(few..<cols))),
                    try tool.hstack(c, m)]
        }
        let packed = try build()
        XCTAssertEqual(packed.map { $0.histLanes.lanes },
                       [.mixed, .mixed, .packed, .mixed, .mixed, .mixed, .mixed, .mixed, .mixed, .mixed])
        XCTAssertEqual(packed[0].byteCount, rows * 8 * 4)
        // Floats binned into mixed lanes a slice at a time: the same bytes.
        for slice in ["3000", "50000"] {
            setenv("MACBOOST_BIN_SLICE_BYTES", slice, 1)
            defer { unsetenv("MACBOOST_BIN_SLICE_BYTES") }
            let sliced = try build()
            for k in [0, 1, 3] {
                XCTAssertEqual(memcmp(sliced[k].bins.contents(), packed[k].bins.contents(),
                                      packed[k].byteCount), 0, "matrix \(k), slices of \(slice) bytes")
            }
        }
        setenv("MACBOOST_BIN4", "0", 1)
        defer { unsetenv("MACBOOST_BIN4") }
        let eight = try build()
        for (k, (p, e)) in zip(packed, eight).enumerated() {
            XCTAssertEqual(e.histLanes.lanes, .wide)
            XCTAssertEqual(e.byteCount, e.rows * ((e.cols + 7) / 8) * 8)
            XCTAssertTrue(p.byteCount < e.byteCount, "matrix \(k) is smaller packed")
            XCTAssertEqual(p.edges, e.edges)
            XCTAssertTrue(allBins(p) == allBins(e), "matrix \(k)")
        }
        XCTAssertEqual(allBins(packed[0]), allBins(packed[3]), "row-major input")
    }

    /// Edges given back as an array, and edges computed from chosen rows.
    /// A matrix larger than one slice (MACBOOST_BIN_SLICE_BYTES, 1 GiB by default) is
    /// binned a slice at a time, so that the whole input is never resident on the GPU
    /// beside the bins. The bins must not depend on the slice size, on the layout of
    /// the input, or on whether its memory is borrowed (page-aligned) or copied.
    func testBinningInSlicesGivesTheSameBins() throws {
        let rows = 1_500, cols = 37, page = Int(getpagesize())
        let length = (rows * cols * 4 + 2 * page) / page * page
        let memory = mmap(nil, 2 * length, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)!
        defer { munmap(memory, 2 * length) }
        func bytes(_ m: BinnedMatrix) -> [UInt8] {
            Array(UnsafeBufferPointer(start: m.bins.contents().assumingMemoryBound(to: UInt8.self),
                                      count: m.byteCount))
        }
        let tool = try MacBooster(params: BoosterParams())
        var rng = SplitMix64(seed: 11)
        for shift in [0, 1] {                 // 0: page-aligned, borrowed. 1: one value in, copied.
            let floats = (memory + shift * 4).bindMemory(to: Float.self, capacity: rows * cols)
            let codes = (memory + length + shift).bindMemory(to: UInt8.self, capacity: rows * cols)
            for k in 0..<(rows * cols) {
                let u = rng.uniform()
                floats[k] = u < 0.03 ? .nan : Float(u * 8 - 4)
                codes[k] = u < 0.03 ? 255 : UInt8(u * (k % cols < 30 ? 5 : 200))
            }
            for rowMajor in [true, false] {
                func binBoth() throws -> (BinnedMatrix, BinnedMatrix) {
                    (try tool.makeBinned(view: MatrixView(base: floats, rows: rows, cols: cols,
                                                          rowMajor: rowMajor)),
                     try tool.makeBinned(codes: codes, signed: false, rows: rows, cols: cols,
                                         rowMajor: rowMajor, missingCode: 255))
                }
                unsetenv("MACBOOST_BIN_SLICE_BYTES")
                let whole = try binBoth()
                XCTAssertEqual([whole.0.numBins, whole.1.numBins], [256, 256])
                // One row (or feature) a slice; slices smaller than a page; slices that
                // start and end inside a page; one slice for the codes and three for the floats.
                for slice in ["1", "5000", "20000", "100000"] {
                    setenv("MACBOOST_BIN_SLICE_BYTES", slice, 1)
                    defer { unsetenv("MACBOOST_BIN_SLICE_BYTES") }
                    let sliced = try binBoth()
                    let what = "slices of \(slice) bytes, rowMajor \(rowMajor), shift \(shift)"
                    XCTAssertEqual(sliced.0.edges, whole.0.edges, what)
                    XCTAssertEqual(sliced.1.edges, whole.1.edges, what)
                    XCTAssertTrue(bytes(sliced.0) == bytes(whole.0), "floats, " + what)
                    XCTAssertTrue(bytes(sliced.1) == bytes(whole.1), "codes, " + what)
                }
            }
        }
    }

    func testEdgesRoundTripAndEdgeRows() throws {
        let cols = 6
        let X = makeData(few: 2, continuous: 4, seed: 9)
        let tool = try MacBooster(params: BoosterParams())
        let m = try binned(X, cols: cols)
        let again = try binned(X, cols: cols, reference: tool.binning(edges: m.edges, cols: cols))
        XCTAssertTrue(again.sharesBinning(with: m))
        XCTAssertEqual(again.requestedBins, m.requestedBins)
        XCTAssertThrowsError(try tool.binning(edges: m.edges.reversed(), cols: cols))

        // Edges from the first half of the rows equal the edges of that half alone.
        let half = rows / 2
        var head = [Float]()
        for f in 0..<cols { head += X[(f * rows)..<(f * rows + half)] }
        let alone = try head.withUnsafeBufferPointer {
            try tool.makeBinned(view: MatrixView(base: $0.baseAddress!, rows: half, cols: cols,
                                                 rowMajor: false))
        }
        let chosen = try X.withUnsafeBufferPointer {
            try tool.makeBinned(view: MatrixView(base: $0.baseAddress!, rows: rows, cols: cols,
                                                 rowMajor: false), edgeRows: Array(0..<half))
        }
        XCTAssertEqual(chosen.rows, rows)
        XCTAssertEqual(chosen.edges, alone.edges)
        XCTAssertNotEqual(chosen.edges, m.edges)
        XCTAssertThrowsError(try X.withUnsafeBufferPointer {
            try tool.makeBinned(view: MatrixView(base: $0.baseAddress!, rows: rows, cols: cols,
                                                 rowMajor: false), edgeRows: [rows])
        })
    }
}
