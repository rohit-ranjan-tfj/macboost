import Foundation

/// Quantile bin-edge computation (CPU, parallel over features). The actual
/// binning of the full matrix happens on the GPU (`bin_data` kernel); this
/// only sorts a subsample per feature to pick the cut points, exactly like
/// LightGBM's bin mapper.
///
/// Bin layout: numBins - 1 data bins + 1 reserved missing bin, so there are
/// numBins - 2 edges per feature. NaNs are excluded from the quantiles.
/// Categorical features need no edges (category id maps straight to a bin).
enum Binner {
    /// Returns cols * (numBins - 2) upper edges, feature-major.
    static func computeEdges(featureMajor X: [Float], rows: Int, cols: Int,
                             numBins: Int, categorical: Set<Int>,
                             sampleCap: Int = 200_000) -> [Float] {
        X.withUnsafeBufferPointer { xp in
            computeEdges(view: MatrixView(base: xp.baseAddress!, rows: rows,
                                          cols: cols, rowMajor: false),
                         numBins: numBins, categorical: categorical,
                         sampleCap: sampleCap)
        }
    }

    /// Strided-view variant: reads the caller's memory in place.
    static func computeEdges(view X: MatrixView, numBins: Int,
                             categorical: Set<Int>,
                             sampleCap: Int = 200_000) -> [Float] {
        computeEdgesChecked(view: X, numBins: numBins, categorical: categorical,
                            sampleCap: sampleCap).edges
    }

    /// Exact bins (fork, XGBoost parity): a feature whose sample holds at
    /// most numBins - 1 distinct values gets one bin per value (edges = every
    /// value but the largest, which falls in the top data bin; padded), as
    /// XGBoost and LightGBM do; quantile cuts would merge levels rarer than
    /// one quantile step. `exactTops[f]` is that largest value when the
    /// sample was a subsample (it may have missed a rare value: verify with
    /// `check_exact_bins` and repair with `featureEdges(fullPass:)`), NaN
    /// otherwise.
    static func computeEdgesChecked(view X: MatrixView, numBins: Int, categorical: Set<Int>,
                                    rowList: [UInt32]? = nil, sampleCap: Int = 200_000)
        -> (edges: [Float], exactTops: [Float]) {
        let cols = X.cols
        let numEdges = numBins - 2
        let step = max(1, (rowList?.count ?? X.rows) / sampleCap)
        var edges = [Float](repeating: 0, count: cols * numEdges)
        var tops = [Float](repeating: .nan, count: cols)
        edges.withUnsafeMutableBufferPointer { ep in
            tops.withUnsafeMutableBufferPointer { tp in
                DispatchQueue.concurrentPerform(iterations: cols) { f in
                    if categorical.contains(f) { return }
                    let top = featureEdges(view: X, f: f, numBins: numBins, step: step,
                                           out: ep.baseAddress! + f * numEdges, rowList: rowList)
                    if step > 1 { tp[f] = top }
                }
            }
        }
        return (edges, tops)
    }

    /// Edges of one feature into `out` (numBins - 2 values). Returns the
    /// largest value when the exact layout was used, else NaN. fullPass:
    /// collect distinct values over every row (repair of a subsample that
    /// missed one), falling back to sample quantiles past numBins - 1.
    /// `rowList`: only these rows are sampled and counted.
    @discardableResult
    static func featureEdges(view X: MatrixView, f: Int, numBins: Int, step: Int,
                             out: UnsafeMutablePointer<Float>, fullPass: Bool = false,
                             rowList: [UInt32]? = nil) -> Float {
        let rows = rowList?.count ?? X.rows
        @inline(__always) func row(_ j: Int) -> Int { rowList.map { Int($0[j]) } ?? j }
        let dataBins = numBins - 1, numEdges = dataBins - 1
        var sample = [Float]()
        sample.reserveCapacity(rows / step + 1)
        var i = 0
        while i < rows {
            let v = X.value(row(i), f)
            if !v.isNaN { sample.append(v) }
            i += step
        }
        guard !sample.isEmpty else {                    // all-NaN column
            for k in 0..<numEdges { out[k] = 0 }
            return .nan
        }
        sample.sort()
        var values: [Float]? = []
        for v in sample where values!.last != v {
            values!.append(v)
            if values!.count > dataBins { values = nil; break }
        }
        if fullPass, let v0 = values {
            var seen = Set(v0.map { $0 == 0 ? 0 : $0 })
            for r in 0..<rows {
                let v = X.value(row(r), f)
                if !v.isNaN && seen.insert(v == 0 ? 0 : v).inserted && seen.count > dataBins {
                    break
                }
            }
            values = seen.count > dataBins ? nil : seen.sorted()
        }
        if let values {
            let cuts = values.dropLast()
            let pad = cuts.last ?? values[0]
            for k in 0..<numEdges { out[k] = k < cuts.count ? cuts[cuts.startIndex + k] : pad }
            return values.last!
        }
        let m = sample.count
        for k in 0..<numEdges {
            out[k] = sample[min(m - 1, ((k + 1) * m) / dataBins)]
        }
        return .nan
    }

    /// Narrow features (fork). A feature's bins fit in 4 bits, whatever the
    /// bin count, when its edges are `d <= 14` ascending values followed by
    /// repeats of the last: the binary search then puts every row in bins
    /// 0..<d, the top data bin or the missing bin. Returns `d`, or nil.
    static func narrowLevels(_ edges: [Float], feature f: Int, numEdges: Int) -> Int? {
        let base = f * numEdges
        var d = 1
        while d < numEdges && edges[base + d] > edges[base + d - 1] { d += 1 }
        if d > 14 { return nil }
        for k in d..<numEdges where edges[base + k] != edges[base + d - 1] { return nil }
        return d
    }

    /// The same compaction for a matrix that keeps its bin count because
    /// some feature needs it: each feature with at most 14 distinct edges is
    /// re-expressed as those edges followed by repeats of the last (a no-op
    /// for exact one-bin-per-value layouts, which already have that form), so
    /// `narrowLevels` holds and its histograms can be built in 4-bit lanes.
    static func compactNarrowFeatures(_ edges: inout [Float], cols: Int, numBins: Int,
                                      categorical: Set<Int>) {
        let ne = numBins - 2
        guard numBins > 16 else { return }
        var distinct = [Float]()
        for f in 0..<cols where !categorical.contains(f) {
            distinct.removeAll(keepingCapacity: true)
            for k in 0..<ne where distinct.last != edges[f * ne + k] {
                distinct.append(edges[f * ne + k])
                if distinct.count > 14 { break }
            }
            guard distinct.count <= 14 else { continue }
            for k in 0..<ne { edges[f * ne + k] = k < distinct.count ? distinct[k] : distinct.last! }
        }
    }

    /// Low-cardinality compaction (fork): when every feature's edges hold at
    /// most `targetBins - 2` distinct values, re-express them with
    /// `targetBins` bins: each feature's distinct edges, padded with its max.
    /// Bins are a monotone relabel of the same row groups (empty bins
    /// dropped, top and missing bins kept last), so split search sees the
    /// same candidates in the same order with the same sums and thresholds.
    /// Returns nil when some feature needs more bins. Edges are ascending.
    static func compactLowCardinality(_ edges: [Float], cols: Int, numBins: Int,
                                      targetBins: Int) -> [Float]? {
        let ne = numBins - 2, ne2 = targetBins - 2
        guard numBins > targetBins, ne2 >= 1 else { return nil }
        var out = [Float](repeating: 0, count: cols * ne2)
        var distinct = [Float]()
        distinct.reserveCapacity(ne2 + 1)
        for f in 0..<cols {
            distinct.removeAll(keepingCapacity: true)
            for k in 0..<ne {
                let v = edges[f * ne + k]
                if distinct.last != v {
                    distinct.append(v)
                    if distinct.count > ne2 { return nil }
                }
            }
            for k in 0..<ne2 { out[f * ne2 + k] = k < distinct.count ? distinct[k] : distinct.last! }
        }
        return out
    }
}
