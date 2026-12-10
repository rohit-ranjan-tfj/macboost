import Foundation

/// Learning to rank (fork): XGBoost 3.x LambdaMART gradients for
/// rank:pairwise, rank:ndcg and rank:map with the default "topk" pair
/// method, plus the ndcg@k / map@k metrics. Checked against XGBoost 3.4.1
/// to float precision.
///
/// Per query group (a contiguous row range), documents are ordered by
/// prediction, descending, ties in row order. Pairs are every (i, j) of
/// rank positions with i < min(n, k) and j > i whose labels differ. For
/// each pair (higher label first):
///   delta  = |change in the metric when the two swap| (1 for pairwise),
///            divided by (|s_high - s_low| + 0.01) when scoreNormalization
///            and the group's predictions are not all equal
///   lambda = (sigmoid(s_high - s_low) - 1) * delta
///   hess   = max(sigma (1 - sigma), 1e-16) * delta * 2
/// The higher document gets +lambda, the lower -lambda, both +hess. With
/// normalization each group's gradients are then scaled by log2(1 + S) / S,
/// S = sum of -2 lambda. Group weights scale by w_g * nGroups / sum(w).
public enum RankKind { case pairwise, ndcg, map }

struct RankConfig {
    var kind: RankKind
    var topK: Int
    var expGain: Bool
    var scoreNormalization: Bool
    var normalization: Bool
}

enum Ranking {
    /// Group sizes -> group pointer [0, s0, s0+s1, ...]; nil means one group.
    static func groupPtr(_ sizes: [Int]?, rows: Int, what: String) throws -> [Int] {
        guard let sizes else { return [0, rows] }
        guard !sizes.isEmpty, sizes.allSatisfy({ $0 > 0 }) else {
            throw MacBoostError.invalidInput("\(what): query group sizes must be positive")
        }
        var ptr = [0]
        ptr.reserveCapacity(sizes.count + 1)
        for s in sizes { ptr.append(ptr.last! + s) }
        guard ptr.last! == rows else {
            throw MacBoostError.invalidInput(
                "\(what): query group sizes sum to \(ptr.last!), but there are \(rows) rows")
        }
        return ptr
    }

    static func weightScale(_ w: [Float]?, groups: Int) throws -> [Double] {
        guard let w else { return [Double](repeating: 1, count: groups) }
        guard w.count == groups else {
            throw MacBoostError.invalidInput(
                "ranking takes one weight per query group: got \(w.count), groups \(groups)")
        }
        guard w.allSatisfy({ $0.isFinite && $0 >= 0 }), w.contains(where: { $0 > 0 }) else {
            throw MacBoostError.invalidInput("query group weights must be finite, >= 0, not all 0")
        }
        let norm = Double(groups) / w.reduce(0.0) { $0 + Double($1) }
        return w.map { Double($0) * norm }
    }

    @inline(__always) static func gain(_ y: Float, _ exp: Bool) -> Double {
        exp ? Double((UInt32(1) << UInt32(y)) - 1) : Double(y)
    }

    @inline(__always) static func discount(_ i: Int) -> Double { 1.0 / log2(Double(i) + 2.0) }

    /// Positions sorted by score, descending; ties keep row order (stable).
    @inline(__always) static func order(_ p: UnsafePointer<Float>, _ n: Int) -> [Int] {
        (0..<n).sorted { p[$0] > p[$1] || (p[$0] == p[$1] && $0 < $1) }
    }

    static func gradients(preds: UnsafePointer<Float>, labels: [Float], gptr: [Int],
                          groupScale: [Double], cfg: RankConfig,
                          grad: UnsafeMutablePointer<Float>, hess: UnsafeMutablePointer<Float>) {
        let nGroups = gptr.count - 1
        labels.withUnsafeBufferPointer { lp in
            let chunk = max(1, nGroups / (ProcessInfo.processInfo.activeProcessorCount * 4))
            DispatchQueue.concurrentPerform(iterations: (nGroups + chunk - 1) / chunk) { c in
                for g in (c * chunk)..<min(nGroups, (c + 1) * chunk) {
                    group(g, preds: preds, labels: lp.baseAddress!, gptr: gptr,
                          scale: groupScale[g], cfg: cfg, grad: grad, hess: hess)
                }
            }
        }
    }

    private static func group(_ g: Int, preds: UnsafePointer<Float>, labels: UnsafePointer<Float>,
                              gptr: [Int], scale: Double, cfg: RankConfig,
                              grad: UnsafeMutablePointer<Float>, hess: UnsafeMutablePointer<Float>) {
        let s = gptr[g], n = gptr[g + 1] - s
        let p = preds + s, y = labels + s
        let gOut = grad + s, hOut = hess + s
        for i in 0..<n { gOut[i] = 0; hOut[i] = 0 }
        guard n > 1 else { return }
        let ord = order(p, n)
        var invIDCG = 0.0
        var nRel = [Double](), acc = [Double]()
        switch cfg.kind {
        case .ndcg:
            let ys = (0..<n).map { y[$0] }.sorted(by: >)
            var idcg = 0.0
            for i in 0..<min(n, cfg.topK) { idcg += discount(i) * gain(ys[i], cfg.expGain) }
            invIDCG = idcg == 0 ? 0 : 1 / idcg
        case .map:
            nRel = [Double](repeating: 0, count: n); acc = nRel
            var r = 0.0, a = 0.0
            for k in 0..<n {
                let l = Double(y[ord[k]])
                r += l; a += l / Double(k + 1)
                nRel[k] = r; acc[k] = a
            }
        case .pairwise:
            break
        }
        let best = p[ord[0]], worst = p[ord[n - 1]]
        var sumLambda = 0.0
        for i in 0..<min(n, cfg.topK) {
            for j in (i + 1)..<n {
                var hi = i, lo = j
                let yi = y[ord[i]], yj = y[ord[j]]
                if yi == yj { continue }
                if yi < yj { swap(&hi, &lo) }
                let yh = y[ord[hi]], yl = y[ord[lo]]
                let sh = Double(p[ord[hi]]), sl = Double(p[ord[lo]])
                var delta: Double
                switch cfg.kind {
                case .pairwise:
                    delta = 1
                case .ndcg:
                    let gh = gain(yh, cfg.expGain), gl = gain(yl, cfg.expGain)
                    let dh = discount(hi), dl = discount(lo)
                    delta = abs(((gh * dh + gl * dl) - (gl * dh + gh * dl)) * invIDCG)
                case .map:
                    // XGBoost's DeltaMAP takes the pair in rank order.
                    var a = hi, b = lo, ya = yh, yb = yl
                    if a > b { swap(&a, &b); swap(&ya, &yb) }
                    let rh = Double(a + 1), rl = Double(b + 1)
                    let total = nRel[n - 1], m = nRel[b], nn = nRel[a]
                    let accB = acc[b - 1] - acc[a]
                    delta = ya < yb
                        ? ((m / rl - (nn + 1) / rh) - accB) / total
                        : ((nn / rh - m / rl) + accB) / total
                    delta = abs(delta)
                }
                let sig = 1 / (1 + exp(-(sh - sl)))
                if cfg.scoreNormalization && best != worst { delta /= abs(sh - sl) + 0.01 }
                let lam = Float((sig - 1) * delta)
                let hs = Float(max(sig * (1 - sig), 1e-16) * delta * 2)
                let ih = ord[hi], il = ord[lo]
                gOut[ih] += lam; hOut[ih] += hs
                gOut[il] -= lam; hOut[il] += hs
                sumLambda += -2 * Double(lam)
            }
        }
        var norm = 1.0
        if cfg.normalization && sumLambda > 0 { norm = log2(1 + sumLambda) / sumLambda }
        if norm != 1 || scale != 1 {
            for i in 0..<n {
                gOut[i] = Float(Double(Float(Double(gOut[i]) * norm)) * scale)
                hOut[i] = Float(Double(Float(Double(hOut[i]) * norm)) * scale)
            }
        }
    }

    /// XGBoost ndcg@k / map@k: per-group score averaged with group weights,
    /// clamped at 1. A group with no relevant document scores 1.
    static func metric(_ kind: RankKind, preds: UnsafePointer<Float>, labels: UnsafePointer<Float>,
                       gptr: [Int], weights: [Float]?, topK: Int, expGain: Bool) -> Float {
        let nGroups = gptr.count - 1
        var total = 0.0, wsum = 0.0
        for g in 0..<nGroups {
            let s = gptr[g], n = gptr[g + 1] - s
            let p = preds + s, y = labels + s
            let ord = order(p, n)
            let k = min(n, topK)
            var v: Double
            if kind == .map {
                var hits = 0.0, ap = 0.0
                for i in 0..<k {
                    let l = Double(y[ord[i]])
                    hits += l; ap += hits / Double(i + 1) * l
                }
                for i in k..<n { hits += Double(y[ord[i]]) }
                v = hits > 0 ? ap / min(hits, Double(topK)) : 1
            } else {
                let ys = (0..<n).map { y[$0] }.sorted(by: >)
                var idcg = 0.0, dcg = 0.0
                for i in 0..<k {
                    idcg += discount(i) * gain(ys[i], expGain)
                    dcg += discount(i) * gain(y[ord[i]], expGain)
                }
                v = idcg > 0 ? dcg / idcg : 1
            }
            let w = Double(weights?[g] ?? 1)
            total += v * w; wsum += w
        }
        return Float(min(1.0, wsum > 0 ? total / wsum : 0))
    }
}
