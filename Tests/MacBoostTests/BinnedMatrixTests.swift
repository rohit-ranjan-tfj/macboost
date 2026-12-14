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
}
