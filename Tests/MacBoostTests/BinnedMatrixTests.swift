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

        // Two whole tiles of `a` (16 columns) are its own pages, to a page boundary:
        // a write through `a` shows in the stacked matrix. (A machine that cannot map
        // the pages copies them instead; a hosted CI runner is allowed to.)
        if stacked.sharedBytes > 0 || ProcessInfo.processInfo.environment["CI"] == nil {
            let page = Int(getpagesize())
            XCTAssertEqual(stacked.sharedBytes, rows * 16 / page * page)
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
        // Depth-wise with and without column sampling, and leaf-wise: the same splits,
        // leaves and gains as the 8-bit path, whose split search is one thread per feature.
        for (fraction, leaves): (Float, Int?) in [(1.0, nil), (0.3, nil), (0.6, 20)] {
            let mixed = try fitBoth(fraction, leaves)
            setenv("MACBOOST_BIN4", "0", 1)
            defer { unsetenv("MACBOOST_BIN4") }
            XCTAssertEqual(m.histLanes.lanes, .wide)
            assertSameTrees(mixed, try fitBoth(fraction, leaves),
                            "8-bit lanes, feature fraction \(fraction), leaves \(String(describing: leaves))")
        }
        // All narrow: 16 bins, every column at 4 bits.
        let narrow = try binned(Array(X[0..<(few * rows)]), cols: few)
        XCTAssertEqual(narrow.numBins, 16)
        XCTAssertEqual(narrow.histLanes.lanes, .packed)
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
