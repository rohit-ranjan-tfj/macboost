// MSL compute kernels for MacBoost, compiled at runtime.
//
// Data layout notes:
//  - Binned feature matrix is TILED uint8: features are grouped 4 per
//    32-bit word, laid out bins[tile * numSamples * 4 + i * 4 + lane] with
//    tile = f / 4, lane = f % 4. One aligned uint32 load fetches 4 features
//    of one sample; the histogram kernel builds 4 feature histograms per
//    threadgroup pass so the per-sample order/gradient reads are amortised
//    over 4 features instead of re-read per feature.
//    Fork: 8 features per 8-byte word, or 16 at 4 bits; see bin_at below.
//  - Bin layout: bins 0..numBins-2 hold data (quantile bins for numeric
//    features, category ids for categorical ones); the LAST bin
//    (numBins - 1) is reserved for missing values (NaN).
//  - Gradients are quantised per tree: grad to signed 16-bit against the
//    tree's max |grad| (GPU-reduced), hess to 7-bit against the objective's
//    analytic hess bound. Packed per sample as (qg << 16) | qh. Threadgroup
//    histogram accumulation is then 2 native integer atomics per
//    (sample, feature): grad into atomic_int, (qh << 13 | 1) into
//    atomic_uint so hess and count share one word. Overflow bounds at
//    samplesPerGroup = 4096: count <= 4096 < 2^13, hess <= 4096*127 < 2^19,
//    grad <= 4096*32767 < 2^31. Device histograms stay float (dequantised
//    on flush), so split search and host code are precision-agnostic.
//  - Fork: 7-bit hessians are exact only when every row's hessian is the
//    same (L2/MAE/Huber/quantile, unweighted, no GOSS). Otherwise the host
//    selects the PRECISE variant: per sample uint2(qg, qh) with an 18-bit
//    grad (GQ_PRECISE) and a 20-bit hess, threadgroup hess and count in
//    separate words (3 atomics per sample-feature instead of 2). Bounds:
//    hess <= 4096 * (2^20 - 1) < 2^32.
//  - Histograms are [node][feature][bin][3] float32: (grad, hess, count).
//  - Tree nodes use implicit heap indexing: children of n are 2n+1 / 2n+2.
//  - NodeSplit.flags: bit0 = missing values go left, bit1 = categorical
//    split (left iff catMask bit for the sample's bin is set).

let mslSource = """
#include <metal_stdlib>
using namespace metal;

#define HIST_CH 3
#define TG_SIZE 256
#define TILE_F 8
#define FLAG_DEFAULT_LEFT 1u
#define FLAG_CATEGORICAL  2u

// Multi-group accumulator entry, 5 words, every add fire-and-forget (no
// returned value, so no carry handling): each per-group sum v is split as
// v = hi * 65536 + lo with lo = v & 0xFFFF, hi = v >> 16 (arithmetic).
//   [0] grad lo   [1] grad hi (signed)   [2] hess lo   [3] hess hi   [4] count
// A lo word gains < 2^16 per group, so it cannot wrap below 2^16 groups per
// node (= 2^28 rows, checked on the host); finalize recombines exactly.
#define ACC_WORDS 5

inline void acc_add(device atomic_uint *w, uint v) {
    if (v != 0u) atomic_fetch_add_explicit(w, v, memory_order_relaxed);
}

// A binned matrix is tiles of 8 bytes per row, tile-major. A tile holds 8
// features at 8 bits or, when their bins fit, 16 features at 4 bits (see
// BinLayout on the host). featPos[f] says where feature f is:
//   bits 13..: tile     bits 9..12: lane     bit 8: a 4-bit lane
//   bits 0..7: what a 4-bit code of 14 or 15 gains to become its bin
// With more than 16 bins a 4-bit lane holds a narrow feature, whose rows are
// only ever in bins 0..13, the top data bin (stored as 14) and the missing
// bin (stored as 15). With at most 16 bins the code is the bin.
inline uint lane_code(uint b, uint numBins) {
    return (b >= 14u && numBins > 16u) ? b + 16u - numBins : b;
}
inline uint bin_at(device const uchar *bins, uint pos, uint i, uint numSamples) {
    device const uchar *t = bins + ((ulong)(pos >> 13) * numSamples + i) * 8u;
    uint lane = (pos >> 9) & 15u;
    if ((pos & 256u) == 0u) return t[lane];
    uint c = (t[lane >> 1] >> ((lane & 1u) * 4u)) & 15u;
    return c < 14u ? c : c + (pos & 255u);
}

// The same matrix with every feature at 8 bits, in order: shadow_bins only.
inline ulong bin_index(uint f, uint i, uint numSamples) {
    return (ulong)(f >> 3) * numSamples * TILE_F + (ulong)i * TILE_F + (f & 7u);
}

struct BinParams {
    uint numSamples; uint numFeatures; uint numBins;
    uint rowStride; uint colStride;
    uint useRows;        // check_exact_bins: read rows through a row list
    // bin_data: the slice of the matrix this dispatch reads (X is bound at its
    // first value), and the layout of the bins it writes.
    uint row0; uint feat0; uint sliceFeatures;
    uint tile0;          // the grid's first tile
    uint stride;         // featMap entries per tile
    uint wideStart;      // tiles below it hold 16 features at 4 bits
};

// One thread per (row, tile) bins the tile's features and stores its 8
// bytes. Numeric features binary-search the quantile edges; categorical
// features map the (validated) category id straight to a bin; NaN goes to
// the reserved missing bin.
// A dispatch reads a slice of the matrix, rows from row0 or features from
// feat0, with X bound at the slice's first value: a large matrix is binned
// slice by slice, so that the whole input is never resident beside the bins.
// Its grid is the slice's rows by the tiles holding the slice's features. A
// thread adds those features to the tile's word (the bins start as zeros),
// so feature slices that share a tile can follow one another.
kernel void bin_data(
    device const float *X         [[buffer(0)]],
    device const float *edges     [[buffer(1)]],   // f * (numBins-2) upper edges
    device uint2       *bins      [[buffer(2)]],
    device const uchar *featFlags [[buffer(3)]],   // 1 = categorical
    device const uint  *featMap   [[buffer(4)]],   // tile * stride + lane -> feature
    constant BinParams &p         [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = p.row0 + gid.x, t = p.tile0 + gid.y;
    if (i >= p.numSamples) return;
    bool four = t < p.wideStart;
    uint lanes = four ? 16u : TILE_F;
    uint dataBins = p.numBins - 1;
    ulong at = (ulong)t * p.numSamples + i;
    uint2 word = bins[at];
    uint w[2] = {word.x, word.y};
    for (uint lane = 0; lane < lanes; ++lane) {
        uint f = featMap[t * p.stride + lane];
        uint k = f - p.feat0;                       // unsigned: wraps for features before the slice
        if (k >= p.sliceFeatures) continue;         // (and for an empty lane)
        float v = X[(ulong)gid.x * p.rowStride + (ulong)k * p.colStride];
        uint b;
        if (isnan(v)) {
            b = dataBins;                           // missing bin
        } else if (featFlags[f] == 1) {
            b = uint(clamp(int(rint(v)), 0, int(dataBins) - 1));
        } else {
            device const float *e = edges + (ulong)f * (dataBins - 1);
            uint lo = 0, hi = dataBins - 1;
            while (lo < hi) {
                uint mid = (lo + hi) >> 1;
                if (v > e[mid]) lo = mid + 1; else hi = mid;
            }
            b = lo;
        }
        if (four) w[lane >> 3] |= (lane_code(b, p.numBins) & 15u) << (4u * (lane & 7u));
        else      w[lane >> 2] |= b << (8u * (lane & 3u));
    }
    bins[at] = uint2(w[0], w[1]);
}

// Exact-bin check (fork): for features binned one value per bin from a
// subsample (tops[f] = largest sampled value, NaN otherwise), flag any row
// whose value is not exactly its bin's value (a level the sample missed).
// 8-bit integer codes -> bins through a per-feature 256-entry table (fork).
// Slices, tiles and feature map as in bin_data.
struct CodeBinParams { uint numSamples; uint numFeatures; uint numBins; uint rowStride; uint colStride;
                       uint row0; uint feat0; uint sliceFeatures; uint tile0; uint stride; uint wideStart; };
kernel void bin_codes(
    device const uchar *X       [[buffer(0)]],
    device const uchar *lut     [[buffer(1)]],   // f * 256 + code
    device uint2       *bins    [[buffer(2)]],
    device const uint  *featMap [[buffer(3)]],
    constant CodeBinParams &p   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = p.row0 + gid.x, t = p.tile0 + gid.y;
    if (i >= p.numSamples) return;
    bool four = t < p.wideStart;
    uint lanes = four ? 16u : TILE_F;
    ulong at = (ulong)t * p.numSamples + i;
    uint2 word = bins[at];
    uint w[2] = {word.x, word.y};
    for (uint lane = 0; lane < lanes; ++lane) {
        uint f = featMap[t * p.stride + lane];
        uint k = f - p.feat0;
        if (k >= p.sliceFeatures) continue;
        uint b = lut[f * 256u + X[(ulong)gid.x * p.rowStride + (ulong)k * p.colStride]];
        if (four) w[lane >> 3] |= (lane_code(b, p.numBins) & 15u) << (4u * (lane & 7u));
        else      w[lane >> 2] |= b << (8u * (lane & 3u));
    }
    bins[at] = uint2(w[0], w[1]);
}

// Row subset of a tiled bin matrix: one 8-byte tile word per (row, tile).
struct GatherParams { uint srcRows; uint dstRows; uint numTiles; };
kernel void gather_rows(
    device const uint2 *src [[buffer(0)]],
    device uint2       *dst [[buffer(1)]],
    device const uint  *idx [[buffer(2)]],
    constant GatherParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.dstRows || t >= p.numTiles) return;
    dst[(ulong)t * p.dstRows + j] = src[(ulong)t * p.srcRows + idx[j]];
}

// Columns (and optionally rows) of one or two binned matrices, written as
// tiles firstTile.. of a new one. colMap gives each destination feature its
// source column (bit 31: from srcB); lut, when used, relabels its bins (a
// change of bin count). The sources are read through their own layouts
// (posA, posB) and the tiles written in the destination's (featMap, stride,
// wideStart, numBins). Lanes past the last feature are zero.
struct TakeParams { uint srcRows; uint dstRows; uint firstTile; uint flags;
                    uint stride; uint wideStart; uint numBins; };
kernel void take_columns(
    device const uchar *srcA    [[buffer(0)]],
    device const uchar *srcB    [[buffer(1)]],
    device uint2       *dst     [[buffer(2)]],
    device const uint  *colMap  [[buffer(3)]],
    device const uint  *rowIdx  [[buffer(4)]],   // flags bit 0: gather these rows
    device const uchar *lut     [[buffer(5)]],   // flags bit 1: 256 entries per destination feature
    device const uint  *posA    [[buffer(6)]],
    device const uint  *posB    [[buffer(7)]],
    device const uint  *featMap [[buffer(8)]],
    constant TakeParams &p      [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, t = p.firstTile + gid.y;
    if (i >= p.dstRows) return;
    uint r = (p.flags & 1u) ? rowIdx[i] : i;
    bool four = t < p.wideStart;
    uint lanes = four ? 16u : TILE_F;
    uint w[2] = {0u, 0u};
    for (uint lane = 0; lane < lanes; ++lane) {
        uint f = featMap[t * p.stride + lane];
        if (f == 0xFFFFFFFFu) continue;
        uint m = colMap[f], c = m & 0x7FFFFFFFu;
        uint b = (m >> 31) ? bin_at(srcB, posB[c], r, p.srcRows) : bin_at(srcA, posA[c], r, p.srcRows);
        if (p.flags & 2u) b = lut[f * 256u + b];
        if (four) w[lane >> 3] |= (lane_code(b, p.numBins) & 15u) << (4u * (lane & 7u));
        else      w[lane >> 2] |= b << (8u * (lane & 3u));
    }
    dst[(ulong)t * p.dstRows + i] = uint2(w[0], w[1]);
}

kernel void check_exact_bins(
    device const float *X         [[buffer(0)]],
    device const float *edges     [[buffer(1)]],
    device const float *tops      [[buffer(2)]],
    device uchar       *inexact   [[buffer(3)]],
    device const uint  *rowList   [[buffer(4)]],   // p.useRows: the rows to check
    constant BinParams &p         [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, f = gid.y;
    if (i >= p.numSamples || f >= p.numFeatures) return;
    if (p.useRows) i = rowList[i];
    float top = tops[f];
    if (isnan(top)) return;
    float v = X[(ulong)i * p.rowStride + (ulong)f * p.colStride];
    if (isnan(v)) return;
    uint dataBins = p.numBins - 1;
    device const float *e = edges + (ulong)f * (dataBins - 1);
    uint lo = 0, hi = dataBins - 1;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (v > e[mid]) lo = mid + 1; else hi = mid;
    }
    bool ok = lo < dataBins - 1 ? e[lo] == v : v == top;
    if (!ok) inexact[f] = 1;
}

// Objectives: 0=l2 1=binary logistic (aux = scale_pos_weight) 2=mae
// 3=huber (alpha = delta) 4=quantile (alpha) 5=poisson 6=tweedie (aux =
// variance power). Emits per-sample (g, h) with optional sample weights
// applied, plus simdgroup-reduced device maxima of |g| and h that the
// quantisation and histogram kernels read in the same command buffer
// (dynamic hessian scaling is what lets Poisson/Tweedie/weighted hessians
// keep full 7-bit precision).
struct GradParams { uint numSamples; uint objective; float alpha; float aux; uint hasWeights;
                    uint offset; };   // offset: target k of a multi-target model at k * numSamples

inline void reduce_max_gh(float g, float h, device atomic_uint *maxGH) {
    float mg = simd_max(fabs(g));
    float mh = simd_max(h);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(&maxGH[0], as_type<uint>(mg), memory_order_relaxed);
        atomic_fetch_max_explicit(&maxGH[1], as_type<uint>(mh), memory_order_relaxed);
    }
}

kernel void compute_gradients(
    device const float *preds   [[buffer(0)]],
    device const float *labels  [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float2      *gh      [[buffer(3)]],
    device atomic_uint *maxGH   [[buffer(4)]],   // [0]=max|g|, [1]=max h (f32 bits)
    constant GradParams &p      [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    float g = 0.0f, h = 0.0f;
    if (i < p.numSamples) {
        float f = preds[p.offset + i], y = labels[p.offset + i];
        switch (p.objective) {
        case 1: {   // binary logistic
            float q = 1.0f / (1.0f + exp(-f));
            float w = y > 0.5f ? p.aux : 1.0f;    // scale_pos_weight
            g = (q - y) * w; h = max(q * (1.0f - q), 1e-6f) * w; break;
        }
        case 2:     // mae
            g = f > y ? 1.0f : -1.0f; h = 1.0f; break;
        case 3: {   // huber (delta = alpha)
            g = clamp(f - y, -p.alpha, p.alpha); h = 1.0f; break;
        }
        case 4:     // quantile (pinball)
            g = f > y ? (1.0f - p.alpha) : -p.alpha; h = 1.0f; break;
        case 5: {   // poisson, log link
            float mu = exp(clamp(f, -30.0f, 30.0f));
            g = mu - y; h = max(mu, 1e-6f); break;
        }
        case 6: {   // tweedie (variance power = aux), log link
            float fc = clamp(f, -30.0f, 30.0f);
            float e2 = exp((2.0f - p.aux) * fc), e1 = exp((1.0f - p.aux) * fc);
            g = e2 - y * e1;
            h = max((2.0f - p.aux) * e2 - (1.0f - p.aux) * y * e1, 1e-6f); break;
        }
        default:    // l2
            g = f - y; h = 1.0f; break;
        }
        if (p.hasWeights != 0) { float w = weights[i]; g *= w; h *= w; }
        gh[i] = float2(g, h);
    }
    reduce_max_gh(g, h, maxGH);
}

struct GradMCParams { uint numSamples; uint numClasses; uint classIndex; uint hasWeights; };

// Softmax multiclass gradients for one class's tree. preds is class-major
// (k * numSamples + i). Sequential within-round updates (class k sees the
// effect of classes < k's trees this round), like XGBoost's default.
kernel void compute_gradients_multiclass(
    device const float *preds   [[buffer(0)]],
    device const float *labels  [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float2      *gh      [[buffer(3)]],
    device atomic_uint *maxGH   [[buffer(4)]],
    constant GradMCParams &p    [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    float g = 0.0f, h = 0.0f;
    if (i < p.numSamples) {
        float m = -INFINITY;
        for (uint k = 0; k < p.numClasses; ++k)
            m = max(m, preds[k * p.numSamples + i]);
        float sum = 0.0f;
        for (uint k = 0; k < p.numClasses; ++k)
            sum += exp(preds[k * p.numSamples + i] - m);
        float pk = exp(preds[p.classIndex * p.numSamples + i] - m) / sum;
        float yk = uint(labels[i]) == p.classIndex ? 1.0f : 0.0f;
        g = pk - yk;
        h = max(2.0f * pk * (1.0f - pk), 1e-6f);
        if (p.hasWeights != 0) { float w = weights[i]; g *= w; h *= w; }
        gh[i] = float2(g, h);
    }
    reduce_max_gh(g, h, maxGH);
}

// ---- Learning to rank on the GPU (fork) ----------------------------------
// XGBoost LambdaMART "topk" gradients, same arithmetic as Ranking.swift
// (which stays the CPU reference and fallback). Groups are contiguous row
// ranges [gptr[g], gptr[g+1]); groupOf maps a row (or sorted position) to g.
struct RankParams { uint numSamples; uint numGroups; uint topK; uint kind;   // 0 pairwise 1 ndcg 2 map
                    uint expGain; uint scoreNorm; uint normalization; };

// Ranked order per group: score descending, ties in row order (stable),
// as Ranking.order. Outputs by ranked position t: the row (sorted), its
// score (sPred) and label (sLabel).
inline bool rank_before(float sa, uint ia, float sb, uint ib) {
    return sa > sb || (sa == sb && ia < ib);
}

// Small groups: rank = #(greater) + #(equal, earlier), O(group size) per row.
kernel void rank_order(
    device const float *preds   [[buffer(0)]],
    device const float *labels  [[buffer(1)]],
    device const uint  *groupOf [[buffer(2)]],
    device const uint  *gptr    [[buffer(3)]],
    device uint        *sorted  [[buffer(4)]],
    device float       *sPred   [[buffer(5)]],
    device float       *sLabel  [[buffer(6)]],
    constant RankParams &p      [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    uint g = groupOf[i], s = gptr[g], e = gptr[g + 1];
    float v = preds[i];
    uint r = 0;
    for (uint j = s; j < i; ++j) r += preds[j] >= v ? 1u : 0u;
    for (uint j = i + 1; j < e; ++j) r += preds[j] > v ? 1u : 0u;
    sorted[s + r] = i; sPred[s + r] = v; sLabel[s + r] = labels[i];
}

// Large groups, step 1: bitonic-sort each RANK_CHUNK-row chunk of a group
// (chunks start at the group start) in threadgroup memory. chunks[c] =
// (start, end) rows; the sorted chunk goes to cScore / cIdx at the same rows.
#define RANK_CHUNK 2048
kernel void rank_chunk_sort(
    device const float *preds  [[buffer(0)]],
    device const uint2 *chunks [[buffer(1)]],
    device float       *cScore [[buffer(2)]],
    device uint        *cIdx   [[buffer(3)]],
    constant RankParams &p     [[buffer(4)]],
    uint c   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgn [[threads_per_threadgroup]])
{
    threadgroup float ks[RANK_CHUNK];
    threadgroup uint  ki[RANK_CHUNK];
    uint2 ch = chunks[c];
    uint len = ch.y - ch.x, N = 1;
    while (N < len) N <<= 1;
    for (uint t = lid; t < N; t += tgn) {
        bool in = t < len;
        ks[t] = in ? preds[ch.x + t] : -INFINITY;
        ki[t] = in ? ch.x + t : 0xFFFFFFFFu;               // padding sorts last
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= N; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint t = lid; t < N; t += tgn) {
                uint o = t ^ j;
                if (o > t) {
                    bool up = (t & k) == 0;                     // this run ascends in rank
                    bool swapIt = up ? rank_before(ks[o], ki[o], ks[t], ki[t])
                                     : rank_before(ks[t], ki[t], ks[o], ki[o]);
                    if (swapIt) {
                        float fs = ks[t]; ks[t] = ks[o]; ks[o] = fs;
                        uint  fi = ki[t]; ki[t] = ki[o]; ki[o] = fi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint t = lid; t < len; t += tgn) { cScore[ch.x + t] = ks[t]; cIdx[ch.x + t] = ki[t]; }
}

// Large groups, step 2: a row's rank is the number of rows ranked before it
// in each sorted chunk of its group (binary search per chunk).
kernel void rank_from_chunks(
    device const float *preds   [[buffer(0)]],
    device const float *labels  [[buffer(1)]],
    device const uint  *groupOf [[buffer(2)]],
    device const uint  *gptr    [[buffer(3)]],
    device const float *cScore  [[buffer(4)]],
    device const uint  *cIdx    [[buffer(5)]],
    device uint        *sorted  [[buffer(6)]],
    device float       *sPred   [[buffer(7)]],
    device float       *sLabel  [[buffer(8)]],
    constant RankParams &p      [[buffer(9)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    uint g = groupOf[i], s = gptr[g], e = gptr[g + 1];
    float v = preds[i];
    uint r = 0;
    for (uint cs = s; cs < e; cs += RANK_CHUNK) {
        uint lo = cs, hi = min(cs + RANK_CHUNK, e);         // first not-before in [lo, hi)
        while (lo < hi) {
            uint m = (lo + hi) >> 1;
            if (rank_before(cScore[m], cIdx[m], v, i)) lo = m + 1; else hi = m;
        }
        r += lo - cs;
    }
    sorted[s + r] = i; sPred[s + r] = v; sLabel[s + r] = labels[i];
}

// MAP prefix sums along the ranked order, one thread per group.
kernel void rank_map_prefix(
    device const float *sLabel [[buffer(0)]],
    device const uint  *gptr   [[buffer(1)]],
    device float       *nRel   [[buffer(2)]],
    device float       *acc    [[buffer(3)]],
    constant RankParams &p     [[buffer(4)]],
    uint g [[thread_position_in_grid]])
{
    if (g >= p.numGroups) return;
    float r = 0, a = 0;
    for (uint t = gptr[g], k = 0; t < gptr[g + 1]; ++t, ++k) {
        float l = sLabel[t];
        r += l; a += l / float(k + 1);
        nRel[t] = r; acc[t] = a;
    }
}

inline float rank_gain(float y, bool expGain) { return expGain ? float((1u << uint(y)) - 1u) : y; }
inline float rank_discount(uint i) { return 1.0f / log2(float(i) + 2.0f); }

struct RankPairCtx { uint kind; bool expGain; bool snorm; float idcg; float total; uint s; };

// Pair of ranked positions i < j, labels differing: (lambda of the higher
// document, hessian), XGBoost's formulas.
inline float2 rank_pair(RankPairCtx c, uint i, uint j, float yi, float yj, float si, float sj,
                        device const float *nRel, device const float *acc)
{
    bool iHigh = yi > yj;
    float yh = iHigh ? yi : yj, yl = iHigh ? yj : yi;
    float delta;
    if (c.kind == 0) {
        delta = 1.0f;
    } else if (c.kind == 1) {
        float gH = rank_gain(yh, c.expGain), gL = rank_gain(yl, c.expGain);
        float dH = rank_discount(iHigh ? i : j), dL = rank_discount(iHigh ? j : i);
        delta = fabs(((gH * dH + gL * dL) - (gL * dH + gH * dL)) * c.idcg);
    } else {
        float rh = float(i + 1), rl = float(j + 1);
        float m = nRel[c.s + j], nn = nRel[c.s + i];
        float accB = acc[c.s + j - 1] - acc[c.s + i];
        delta = fabs(yi < yj ? ((m / rl - (nn + 1.0f) / rh) - accB) / c.total
                             : ((nn / rh - m / rl) + accB) / c.total);
    }
    // sigmoid(x) and 1 - sigmoid(x) from one exp(-|x|) <= 1: no overflow and
    // no cancellation when sigmoid ~ 1 (the CPU reference works in double).
    float x = iHigh ? si - sj : sj - si;
    float ex = precise::exp(-fabs(x)), inv = 1.0f / (1.0f + ex);
    float sig = x >= 0 ? inv : ex * inv, q = x >= 0 ? ex * inv : inv;
    if (c.snorm) delta /= fabs(x) + 0.01f;
    return float2(-q * delta, max(sig * q, 1e-16f) * delta * 2.0f);
}

// One thread per ranked position t: the sum of its pairs' lambdas in the
// CPU loop order (as the lower position of earlier pairs, then as the upper).
kernel void rank_lambdas(
    device const float *sPred   [[buffer(0)]],
    device const float *sLabel  [[buffer(1)]],
    device const uint  *groupOf [[buffer(2)]],
    device const uint  *gptr    [[buffer(3)]],
    device const uint  *sorted  [[buffer(4)]],
    device const float *invIDCG [[buffer(5)]],
    device const float *nRel    [[buffer(6)]],
    device const float *acc     [[buffer(7)]],
    device float2      *gh      [[buffer(8)]],
    device float       *absOut  [[buffer(9)]],
    constant RankParams &p      [[buffer(10)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= p.numSamples) return;
    uint g = groupOf[t], s = gptr[g], n = gptr[g + 1] - s, r = t - s;
    float ym = sLabel[t], sm = sPred[t];
    uint kk = min(n, p.topK);
    RankPairCtx c;
    c.kind = p.kind; c.expGain = p.expGain != 0; c.s = s;
    c.snorm = p.scoreNorm != 0 && sPred[s] != sPred[s + n - 1];
    c.idcg = p.kind == 1 ? invIDCG[g] : 0.0f;
    c.total = p.kind == 2 ? nRel[s + n - 1] : 0.0f;
    float gs = 0, hs = 0, ab = 0;
    for (uint a = 0; a < min(r, kk); ++a) {       // r is the lower position
        float yo = sLabel[s + a];
        if (yo == ym) continue;
        float2 l = rank_pair(c, a, r, yo, ym, sPred[s + a], sm, nRel, acc);
        gs += ym > yo ? l.x : -l.x; hs += l.y; ab -= l.x;
    }
    if (r < kk) {
        for (uint b = r + 1; b < n; ++b) {        // r is the upper position
            float yo = sLabel[s + b];
            if (yo == ym) continue;
            float2 l = rank_pair(c, r, b, ym, yo, sm, sPred[s + b], nRel, acc);
            gs += ym > yo ? l.x : -l.x; hs += l.y; ab -= l.x;
        }
    }
    gh[sorted[t]] = float2(gs, hs);
    absOut[t] = ab;
}

// Per group: normalization log2(1 + S) / S (S = sum of -2 lambda) times the
// group weight scale.
kernel void rank_group_factor(
    device const float *absOut [[buffer(0)]],
    device const uint  *gptr   [[buffer(1)]],
    device const float *scale  [[buffer(2)]],
    device float       *factor [[buffer(3)]],
    constant RankParams &p     [[buffer(4)]],
    uint g [[thread_position_in_grid]])
{
    if (g >= p.numGroups) return;
    float sum = 0;
    for (uint t = gptr[g]; t < gptr[g + 1]; ++t) sum += absOut[t];
    float norm = p.normalization != 0 && sum > 0 ? log2(1.0f + sum) / sum : 1.0f;
    factor[g] = norm * scale[g];
}

kernel void rank_apply(
    device float2      *gh      [[buffer(0)]],
    device const uint  *groupOf [[buffer(1)]],
    device const float *factor  [[buffer(2)]],
    device atomic_uint *maxGH   [[buffer(3)]],
    constant RankParams &p      [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    float g = 0, h = 0;
    if (i < p.numSamples) {
        float f = factor[groupOf[i]];
        float2 v = gh[i] * f;
        gh[i] = v; g = v.x; h = v.y;
    }
    reduce_max_gh(g, h, maxGH);
}

struct QuantParams { uint numSamples; uint precise; };
#define HQ_FAST 127.0f
#define HQ_PRECISE 1048575.0f
// Precise variant (fork): grad is 18-bit (+sign) in its own word. Bounds:
// threadgroup sum <= 4096 * (2^18 - 1) < 2^31; the accumulator hi word sums
// <= rows * 2^18 / 2^16 < 2^30 for rows < 2^28 (host limit).
#define GQ_PRECISE 262143.0f

// Pack per-sample gradients: signed 16-bit grad in the high half, 7-bit
// hess in the low half, both scaled against the GPU-reduced maxima.
kernel void quantize_gradients(
    device const float2 *gh    [[buffer(0)]],
    device const uint   *maxGH [[buffer(1)]],
    device uint         *ghq   [[buffer(2)]],
    constant QuantParams &p    [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    float mg = as_type<float>(maxGH[0]);
    float mh = as_type<float>(maxGH[1]);
    float gscale = mg > 0.0f ? (p.precise ? GQ_PRECISE : 32767.0f) / mg : 0.0f;
    float hscale = mh > 0.0f ? (p.precise ? HQ_PRECISE : HQ_FAST) / mh : 0.0f;
    float2 v = gh[i];
    int  qg = int(rint(v.x * gscale));
    uint qh = uint(rint(v.y * hscale));
    if (p.precise) {
        ((device uint2 *)ghq)[i] = uint2(uint(qg), min(qh, 1048575u));
    } else {
        ghq[i] = (uint(qg & 0xFFFF) << 16) | (qh & 0x7Fu);
    }
}

// One-time identity permutation: level 0's "order" is all samples.
kernel void iota(
    device uint   *order [[buffer(0)]],
    constant uint &n     [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) order[i] = i;
}

struct HistParams {
    uint numSamples; uint numFeatures; uint numBins;
    uint numNodes; uint samplesPerGroup;
    uint wideStart;      // mixed lanes: tiles from this index on hold 8-bit features
};

// One threadgroup per (sample-block, feature-tile, node). Reads each
// sample's order index, packed gradient and 4-feature bin word ONCE, then
// accumulates 4 feature histograms in threadgroup memory with native
// integer atomics. Flush dequantises into the float device histograms.
// MODE 1 (fork): every bin index fits in 4 bits (numBins <= 16), and the
// matrix holds 16 features per 8-byte row word, tile entries
// `tile | laneMask << 16`. The threadgroup table shrinks from 8 x 256 to
// 16 x 16 entries.
// MODE 2 (fork): numBins > 16 with both kinds in one matrix. Tiles
// below p.wideStart hold 16 narrow features, 4 bits each; the rest hold 8
// features, 8 bits each. A narrow feature uses bins 0..13 plus the top data
// bin and the missing bin, stored as 14 and 15 (lane_code), and
// written back to numBins - 2 and numBins - 1 here. Its other bins are never
// written and stay zero, which is what the 8-bit path writes there.
// BIN4: the tile holds 16 features of 4 bits. A compile-time constant, so the
// per-row loop has fixed bounds and shifts in every mode; the mode 2 kernels
// pick one of the two instantiations per threadgroup.
template <bool PRECISE, uint MODE, bool BIN4>
inline void build_hist_impl(
    device const uchar  *binsRaw, device const uint *ghq, device const uint *order,
    device const uint   *nodeStart, device const uint *nodeCount, device float *hist,
    device const uint   *maxGH, device const uint *nodeSlot, device atomic_uint *acc,
    device const uint   *tileList, device const uint *featMap, constant HistParams &p,
    uint3 tg, uint tid,
    threadgroup atomic_int *lg, threadgroup atomic_uint *lhc, threadgroup atomic_uint *lc)
{
    // Column sampling: the grid covers only tiles holding a feature this tree
    // builds, and lanes (features) outside laneMask are skipped entirely.
    uint node = tg.z;
    uint tileEntry = tileList[tg.y];
    constexpr uint STRIDE = MODE == 0u ? TILE_F : 16u;   // featMap entries per tile
    uint tile = MODE == 0u ? (tileEntry & 0xFFFFFFu) : (tileEntry & 0xFFFFu);
    uint laneMask = MODE == 0u ? (tileEntry >> 24) : (tileEntry >> 16);
    constexpr uint LANES = BIN4 ? 16u : TILE_F;
    constexpr uint LBITS = BIN4 ? 4u : 8u;            // bins per lane = 1 << LBITS
    constexpr uint TABLE = LANES << LBITS;
    uint slot = nodeSlot[node];
    uint count = nodeCount[node];
    uint blockStart = tg.x * p.samplesPerGroup;
    if (blockStart >= count) return;   // uniform per threadgroup: safe early-out

    // lg: grad sums. lhc: (hess << 13) | count, or (PRECISE) hess alone
    // with counts in lc.
    for (uint b = tid; b < TABLE; b += TG_SIZE) {
        atomic_store_explicit(&lg[b], 0, memory_order_relaxed);
        atomic_store_explicit(&lhc[b], 0u, memory_order_relaxed);
        if (PRECISE) atomic_store_explicit(&lc[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blockEnd = min(blockStart + p.samplesPerGroup, count);
    device const uint2 *tiles = (device const uint2 *)binsRaw + (ulong)tile * p.numSamples;
    device const uint *ord = order + nodeStart[node];
    for (uint s = blockStart + tid; s < blockEnd; s += TG_SIZE) {
        uint i = ord[s];
        int  qg;
        uint hc;
        if (PRECISE) {
            uint2 q = ((device const uint2 *)ghq)[i];
            qg = int(q.x);
            hc = q.y;
        } else {
            uint q = ghq[i];
            qg = int(short(ushort(q >> 16)));
            hc = ((q & 0x7Fu) << 13) | 1u;
        }
        uint2 bins8 = tiles[i];
        for (uint lane = 0; lane < LANES; ++lane) {
            if (!((laneMask >> lane) & 1u)) continue;   // uniform per threadgroup
            uint b;
            if (BIN4) {
                uint word = lane < 8 ? bins8.x : bins8.y;
                b = (word >> (4u * (lane & 7u))) & 0xFu;
            } else {
                uint word = lane < 4 ? bins8.x : bins8.y;
                b = (word >> (8u * (lane & 3u))) & 0xFFu;
            }
            uint e = (lane << LBITS) + b;
            atomic_fetch_add_explicit(&lg[e], qg, memory_order_relaxed);
            atomic_fetch_add_explicit(&lhc[e], hc, memory_order_relaxed);
            if (PRECISE) atomic_fetch_add_explicit(&lc[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gInvScale = as_type<float>(maxGH[0]) / (PRECISE ? GQ_PRECISE : 32767.0f);
    float hInvScale = as_type<float>(maxGH[1]) / (PRECISE ? HQ_PRECISE : HQ_FAST);
    // Occupancy-proportional path: when ONE threadgroup owns the node
    // (count <= samplesPerGroup — every node once rows-per-node is small),
    // write the slice densely. Multi-group nodes add EXACT integers into
    // `acc` ([node][feature][bin] x 5 words: grad lo/hi, hess lo/hi, count)
    // and finalize_histograms converts them once all groups are done.
    // Integer addition is associative, so the result no longer depends on
    // the order threadgroups finish in (float atomics did: fork fix for
    // run-to-run nondeterminism). Metal has no 64-bit atomic add, so the
    // 64-bit sums are two 32-bit atomics with carry propagation.
    bool single = count <= p.samplesPerGroup;
    for (uint idx = tid; idx < TABLE; idx += TG_SIZE) {
        uint lane = idx >> LBITS, b = idx & ((1u << LBITS) - 1u);
        if (MODE == 2u && BIN4 && b >= 14u) b += p.numBins - 16u;   // top and missing bins
        if (b >= p.numBins || !((laneMask >> lane) & 1u)) continue;
        uint f = featMap[tile * STRIDE + lane];
        if (f >= p.numFeatures) continue;
        int  gsum = atomic_load_explicit(&lg[idx], memory_order_relaxed);
        uint hc   = atomic_load_explicit(&lhc[idx], memory_order_relaxed);
        uint hs   = PRECISE ? hc : hc >> 13;
        uint cnt  = PRECISE ? atomic_load_explicit(&lc[idx], memory_order_relaxed)
                            : hc & 0x1FFFu;
        ulong off = (((ulong)slot * p.numFeatures + f) * p.numBins + b) * HIST_CH;
        if (single) {
            device float *hw = hist + off;
            hw[0] = float(gsum) * gInvScale;
            hw[1] = float(hs) * hInvScale;
            hw[2] = float(cnt);
        } else {
            if (gsum == 0 && cnt == 0u) continue;
            device atomic_uint *a = acc + (((ulong)node * p.numFeatures + f) * p.numBins + b) * ACC_WORDS;
            acc_add(a + 0, uint(gsum) & 0xFFFFu);
            acc_add(a + 1, uint(gsum >> 16));
            acc_add(a + 2, hs & 0xFFFFu);
            acc_add(a + 3, hs >> 16);
            acc_add(a + 4, cnt);
        }
    }
}

#define BUILD_HIST_ARGS \
    device const uchar  *binsRaw   [[buffer(0)]], \
    device const uint   *ghq       [[buffer(1)]], \
    device const uint   *order     [[buffer(2)]], \
    device const uint   *nodeStart [[buffer(3)]], \
    device const uint   *nodeCount [[buffer(4)]], \
    device float        *hist      [[buffer(5)]], \
    device const uint   *maxGH     [[buffer(6)]], \
    device const uint   *nodeSlot  [[buffer(7)]], \
    device atomic_uint  *acc       [[buffer(8)]], \
    device const uint   *tileList  [[buffer(9)]], \
    device const uint   *featMap   [[buffer(10)]], \
    constant HistParams &p         [[buffer(11)]], \
    uint3 tg  [[threadgroup_position_in_grid]], \
    uint  tid [[thread_index_in_threadgroup]]

kernel void build_histograms(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[TILE_F * 256];
    threadgroup atomic_uint lhc[TILE_F * 256];
    build_hist_impl<false, 0u, false>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH, nodeSlot,
                           acc, tileList, featMap, p, tg, tid, lg, lhc, lhc);
}

kernel void build_histograms_precise(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[TILE_F * 256];
    threadgroup atomic_uint lh[TILE_F * 256];
    threadgroup atomic_uint lc[TILE_F * 256];
    build_hist_impl<true, 0u, false>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH, nodeSlot,
                          acc, tileList, featMap, p, tg, tid, lg, lh, lc);
}

kernel void build_histograms4(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[256];
    threadgroup atomic_uint lhc[256];
    build_hist_impl<false, 1u, true>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH, nodeSlot,
                                 acc, tileList, featMap, p, tg, tid, lg, lhc, lhc);
}

kernel void build_histograms4_precise(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[256];
    threadgroup atomic_uint lh[256];
    threadgroup atomic_uint lc[256];
    build_hist_impl<true, 1u, true>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH, nodeSlot,
                                acc, tileList, featMap, p, tg, tid, lg, lh, lc);
}

kernel void build_histograms_mixed(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[TILE_F * 256];
    threadgroup atomic_uint lhc[TILE_F * 256];
    if ((tileList[tg.y] & 0xFFFFu) < p.wideStart)     // uniform per threadgroup
        build_hist_impl<false, 2u, true>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH,
                                         nodeSlot, acc, tileList, featMap, p, tg, tid, lg, lhc, lhc);
    else
        build_hist_impl<false, 2u, false>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH,
                                          nodeSlot, acc, tileList, featMap, p, tg, tid, lg, lhc, lhc);
}

kernel void build_histograms_mixed_precise(BUILD_HIST_ARGS)
{
    threadgroup atomic_int  lg[TILE_F * 256];
    threadgroup atomic_uint lh[TILE_F * 256];
    threadgroup atomic_uint lc[TILE_F * 256];
    if ((tileList[tg.y] & 0xFFFFu) < p.wideStart)
        build_hist_impl<true, 2u, true>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH,
                                        nodeSlot, acc, tileList, featMap, p, tg, tid, lg, lh, lc);
    else
        build_hist_impl<true, 2u, false>(binsRaw, ghq, order, nodeStart, nodeCount, hist, maxGH,
                                         nodeSlot, acc, tileList, featMap, p, tg, tid, lg, lh, lc);
}

struct CompactParams { uint numSamples; uint stride; uint wideStart; };

// Column sampling: copy this tree's selected features into a dense matrix of
// their own, so build_histograms reads ceil(selected / 16) (or / 8) tiles per
// row instead of every tile holding a selected feature. Rows in a node are
// scattered, so each tile read is a cache-line fetch: fewer tiles =
// proportionally fewer fetches. lanePos gives each lane of the copy
// (tile * stride + lane) the featPos of the feature it holds, 0xFFFFFFFF for
// an empty lane (zero). A feature keeps its width: tiles below p.wideStart
// take 4-bit lanes, the rest 8-bit ones, and the stored value moves as it is.
kernel void compact_lanes(
    device const uchar *src     [[buffer(0)]],
    device uint2       *dst     [[buffer(1)]],
    device const uint  *lanePos [[buffer(2)]],
    constant CompactParams &p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, ct = gid.y;
    if (i >= p.numSamples) return;
    uint w[2] = {0u, 0u};
    if (ct < p.wideStart) {
        for (uint lane = 0; lane < 16u; ++lane) {
            uint q = lanePos[ct * p.stride + lane];
            if (q == 0xFFFFFFFFu) continue;
            uint from = (q >> 9) & 15u;
            uint b = src[((ulong)(q >> 13) * p.numSamples + i) * 8u + (from >> 1)];
            w[lane >> 3] |= ((b >> ((from & 1u) * 4u)) & 15u) << (4u * (lane & 7u));
        }
    } else {
        for (uint lane = 0; lane < TILE_F; ++lane) {
            uint q = lanePos[ct * p.stride + lane];
            if (q == 0xFFFFFFFFu) continue;
            uint b = src[((ulong)(q >> 13) * p.numSamples + i) * 8u + ((q >> 9) & 15u)];
            w[lane >> 2] |= b << (8u * (lane & 3u));
        }
    }
    dst[(ulong)ct * p.numSamples + i] = uint2(w[0], w[1]);
}

// Mixed lanes: a narrow feature only ever uses bins 0..13, numBins - 2 and
// numBins - 1, so the kernels that visit every bin of a histogram slice visit
// a list instead: `liveBins` holds the numLive slots that can hold rows, each
// as feature * numBins + bin. numLive == 0 means every slot (no list).
inline uint live_len(uint numLive, uint sliceLen) {       // threads for a slice, one per channel
    return numLive != 0u ? numLive * HIST_CH : sliceLen;
}
inline uint live_slot(device const uint *liveBins, uint numLive, uint x) {
    return numLive != 0u ? liveBins[x / HIST_CH] * HIST_CH + x % HIST_CH : x;
}

struct FinParams { uint numFeatures; uint numBins; uint numNodes; uint samplesPerGroup;
                   uint precise; uint numLive; };

// Convert multi-group nodes' exact integer sums to the float histograms
// (same dequantisation as the single-group path) and reset the
// accumulators to zero for the next build. Writes every (feature, bin) of
// those slices, so they need no pre-zeroing.
kernel void finalize_histograms(
    device const uint   *nodeCount [[buffer(0)]],
    device const uint   *nodeSlot  [[buffer(1)]],
    device uint         *acc       [[buffer(2)]],
    device float        *hist      [[buffer(3)]],
    device const uint   *maxGH     [[buffer(4)]],
    device const uchar  *buildMask [[buffer(5)]],   // per feature: built this tree
    device const uint   *liveBins  [[buffer(6)]],
    constant FinParams  &p         [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint node = gid.y;
    if (gid.x >= (p.numLive != 0u ? p.numLive : p.numFeatures * p.numBins)
        || node >= p.numNodes) return;
    uint j = p.numLive != 0u ? liveBins[gid.x] : gid.x;   // j = feature * numBins + bin
    if (buildMask[j / p.numBins] == 0) return;
    if (nodeCount[node] <= p.samplesPerGroup) return;   // single-group or dead node
    device uint *a = acc + ((ulong)node * p.numFeatures * p.numBins + j) * ACC_WORDS;
    uint w0 = a[0], w1 = a[1], w2 = a[2], w3 = a[3], cnt = a[4];
    if ((w0 | w1 | w2 | w3 | cnt) != 0u) {   // untouched bins: no write-back
        a[0] = 0u; a[1] = 0u; a[2] = 0u; a[3] = 0u; a[4] = 0u;
    }
    long  g = long(int(w1)) * 65536l + long(w0);
    ulong h = ulong(w3) * 65536ul + ulong(w2);
    float gInvScale = as_type<float>(maxGH[0]) / (p.precise ? GQ_PRECISE : 32767.0f);
    float hInvScale = as_type<float>(maxGH[1]) / (p.precise ? HQ_PRECISE : HQ_FAST);
    device float *hw = hist + ((ulong)nodeSlot[node] * p.numFeatures * p.numBins + j) * HIST_CH;
    hw[0] = float(g) * gInvScale;
    hw[1] = float(h) * hInvScale;
    hw[2] = float(cnt);
}

struct SubParams { uint sliceLen; uint featStride; uint numLive; };   // sliceLen = F * bins * 3, featStride = bins * 3

// LightGBM's histogram-subtraction trick: the larger child's histogram is
// parent - smallerChild, computed bin-wise. `map` holds (derive, parent,
// sibling) local-node index triples; the live count is GPU-written by
// decide_splits, so the grid over-dispatches and early-outs.
kernel void subtract_histograms(
    device const float *prev      [[buffer(0)]],   // previous level's histograms
    device float       *cur       [[buffer(1)]],
    device const uint  *map       [[buffer(2)]],
    device const uint  *numDerive [[buffer(3)]],
    device const uchar *buildMask [[buffer(4)]],   // features not built this tree are skipped
    device const uint  *liveBins  [[buffer(5)]],
    constant SubParams &p         [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= live_len(p.numLive, p.sliceLen) || gid.y >= numDerive[0]) return;
    uint j = live_slot(liveBins, p.numLive, gid.x);
    if (buildMask[j / p.featStride] == 0) return;
    uint d = map[gid.y * 3], par = map[gid.y * 3 + 1], sib = map[gid.y * 3 + 2];
    cur[(ulong)d * p.sliceLen + j] =
        prev[(ulong)par * p.sliceLen + j] - cur[(ulong)sib * p.sliceLen + j];
}

struct NodeSplit { int feature; uint bin; uint flags; };  // feature < 0 => leaf

struct SplitParams {
    uint numFeatures; uint numBins; uint numNodes;
    float lambda; float minChildHess; float minSplitGain; float catSmooth;
    uint levelStart;
    float catL2; float minDataPerGroup; uint maxCatThreshold;
    float alpha; float maxDelta;   // reg_alpha (L1), max_delta_step (0 = off)
    // colsample_bylevel/bynode. colLevels = 0: per-tree featMask only.
    // nodeFromSpec: leaf-wise pair search, heap ids from the spec word.
    uint colLevels; uint treeSeed; float byNode; uint nodeFromSpec;
    uint icActive;                 // interaction constraints on
    uint ordered;                  // find_splits takes features in scanOrder (mixed lanes)
};

// LWSpec word holding the heap id of the child evaluated in row 0 (the
// smaller child); row 1 is its sibling. (LWSpec is declared further down.)
#define LWSPEC_FIND_NODE 11

inline uint col_hash(uint seed, uint node, uint f) {
    uint x = seed ^ (node * 0x9E3779B1u) ^ (f * 0x85EBCA77u);
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}

// Column sampling for one (node, feature). colsample_bytree is in featMask
// (per tree). With bylevel/bynode, levelMask[d] is the tree's features
// sampled for depth d (host, exact count) and levelList[d] = {n, ids...};
// bynode keeps the k = max(1, round(byNode * n)) features of the level
// with the lowest hash(tree, node, f): an exact-size random subset, as in
// XGBoost, without per-node memory.
inline bool col_allowed(uint f, uint absNode, device const uchar *featMask,
                        device const uchar *levelMask, device const uint *levelList,
                        constant SplitParams &p)
{
    if (p.colLevels == 0) return featMask[f] != 0;
    uint d = min(31u - clz(absNode + 1u), p.colLevels - 1u);
    if (levelMask[d * p.numFeatures + f] == 0) return false;
    if (p.byNode >= 1.0f) return true;
    device const uint *list = levelList + d * (p.numFeatures + 1u);
    uint n = list[0];
    uint k = max(1u, uint(floor(p.byNode * float(n) + 0.5f)));
    uint uf = col_hash(p.treeSeed, absNode, f);
    uint rank = 0;
    for (uint j = 0; j < n && rank < k; ++j) {
        uint g = list[1u + j];
        uint ug = col_hash(p.treeSeed, absNode, g);
        rank += (ug < uf || (ug == uf && g < f)) ? 1u : 0u;
    }
    return rank < k;
}

// Interaction constraints (XGBoost semantics, fork). icSets[f] has bit j
// set when feature f is in constraint set j (<= 64 sets). A node may split
// on f when some set holding f also holds every feature used on its path;
// a feature in no set acts as its own singleton set. The root may split on
// anything. The path is read from the tree's own splits (heap ids), which
// are written before any child is searched, so no per-node state.
inline bool ic_allowed(uint f, uint absNode, device const NodeSplit *splits,
                       device const uint2 *icSets, constant SplitParams &p)
{
    if (p.icActive == 0 || absNode == 0) return true;
    uint2 mask = uint2(0xFFFFFFFFu);
    int solo = -1;                              // path feature that is in no set
    for (uint n = absNode; n > 0; ) {
        n = (n - 1u) >> 1;
        int pf = splits[n].feature;
        uint2 s = icSets[pf];
        if (s.x == 0u && s.y == 0u) solo = pf; else mask &= s;
    }
    uint2 fs = icSets[f];
    if (fs.x == 0u && fs.y == 0u) return solo == int(f);
    if (solo >= 0) return false;
    return ((fs.x & mask.x) | (fs.y & mask.y)) != 0u;
}

inline uint split_abs_node(uint node, device const uint *spec, constant SplitParams &p) {
    if (p.nodeFromSpec == 0) return p.levelStart + node;
    uint s = spec[LWSPEC_FIND_NODE];
    return node == 0 ? s : ((s & 1u) ? s + 1u : s - 1u);
}

struct SplitResult { float gain; uint bin; float gl; float hl; uint flags; };

// XGBoost's leaf weight and split score (param.h CalcWeight / CalcGain).
// With alpha = 0 and maxDelta = 0 they reduce to -G/(H+lambda) and
// G^2/(H+lambda). (Under fast math the compiled rounding differs from the
// pre-helper inline code, so near-tie splits can flip at the last ulp.)
inline float thresh_l1(float g, float alpha) {
    return g > alpha ? g - alpha : (g < -alpha ? g + alpha : 0.0f);
}
inline float calc_weight(float G, float H, float lambda, float alpha, float maxDelta) {
    float w = -thresh_l1(G, alpha) / (H + lambda);
    if (maxDelta > 0.0f) w = clamp(w, -maxDelta, maxDelta);
    return w;
}
inline float calc_score(float G, float H, float lambda, float alpha, float maxDelta) {
    if (maxDelta <= 0.0f) {
        float t = thresh_l1(G, alpha);
        return t * t / (H + lambda);
    }
    // Capped weight: score is -2 x the regularised objective at w, L1 term
    // included (matches XGBoost 3.x; checked against its loss_chg).
    float w = calc_weight(G, H, lambda, alpha, maxDelta);
    return -(2.0f * (G * w + alpha * fabs(w)) + (H + lambda) * w * w);
}

inline SplitResult split_none() {
    SplitResult r;
    r.gain = -INFINITY; r.bin = 0; r.gl = 0; r.hl = 0; r.flags = 0;
    return r;
}

// Numeric split search over one (node, feature) histogram slice: prefix
// scan over data bins, trying the missing bin on each side. `cst` is the
// monotone constraint (-1/0/+1). gl/hl are the ACTUAL left-child totals.
// `scanBins` is the number of bins below the top data bin that can hold
// rows: numBins - 2, or 14 for a narrow feature of a mixed-lane fit. The
// bins skipped hold exact zeros, and the candidates skipped repeat the last
// one kept (which wins ties), so the result is the same.
inline SplitResult scan_numeric_split(device const float *h, uint numBins, uint scanBins,
                                      float lambda, float minChildHess, int cst,
                                      float alpha, float maxDelta)
{
    uint dataBins = numBins - 1;
    float G = 0.0f, H = 0.0f;
    for (uint b = 0; b < scanBins; ++b) { G += h[b*HIST_CH]; H += h[b*HIST_CH+1]; }
    for (uint b = numBins - 2; b < numBins; ++b) { G += h[b*HIST_CH]; H += h[b*HIST_CH+1]; }
    float parentScore = calc_score(G, H, lambda, alpha, maxDelta);
    SplitResult best = split_none();
    float Gm = h[dataBins*HIST_CH], Hm = h[dataBins*HIST_CH+1];
    float gl = 0.0f, hl = 0.0f;
    for (uint b = 0; b < scanBins; ++b) {
        gl += h[b*HIST_CH]; hl += h[b*HIST_CH+1];
        {   // missing goes right
            float rg = G - gl, rh = H - hl;
            if (hl >= minChildHess && rh >= minChildHess) {
                bool ok = true;
                if (cst != 0) {
                    float vl = calc_weight(gl, hl, lambda, alpha, maxDelta);
                    float vr = calc_weight(rg, rh, lambda, alpha, maxDelta);
                    ok = cst > 0 ? vl <= vr : vl >= vr;
                }
                float gain = calc_score(gl, hl, lambda, alpha, maxDelta)
                           + calc_score(rg, rh, lambda, alpha, maxDelta) - parentScore;
                if (ok && gain > best.gain) {
                    best.gain = gain; best.bin = b; best.gl = gl; best.hl = hl; best.flags = 0;
                }
            }
        }
        if (Hm > 0.0f) {   // missing goes left
            float lg = gl + Gm, lh = hl + Hm;
            float rg = G - lg, rh = H - lh;
            if (lh >= minChildHess && rh >= minChildHess) {
                bool ok = true;
                if (cst != 0) {
                    float vl = calc_weight(lg, lh, lambda, alpha, maxDelta);
                    float vr = calc_weight(rg, rh, lambda, alpha, maxDelta);
                    ok = cst > 0 ? vl <= vr : vl >= vr;
                }
                float gain = calc_score(lg, lh, lambda, alpha, maxDelta)
                           + calc_score(rg, rh, lambda, alpha, maxDelta) - parentScore;
                if (ok && gain > best.gain) {
                    best.gain = gain; best.bin = b; best.gl = lg; best.hl = lh;
                    best.flags = FLAG_DEFAULT_LEFT;
                }
            }
        }
    }
    return best;
}

// Categorical prefix scan over bins already sorted by g/(h + smooth):
// idx[i] is the i-th bin in that order, `limit` the longest prefix to try.
// `bin` in the result is the prefix length; catL2 adds to lambda in the
// child terms only (LightGBM cat_l2).
inline SplitResult scan_cat_prefixes(threadgroup const float *gArr,
                                     threadgroup const float *hArr,
                                     threadgroup const ushort *idx, int limit,
                                     float G, float H, float lambda, float catL2,
                                     float minChildHess, float alpha, float maxDelta)
{
    float parentScore = calc_score(G, H, lambda, alpha, maxDelta);
    SplitResult best = split_none();
    float gl = 0.0f, hl = 0.0f;
    for (int i = 0; i < limit; ++i) {
        uint b = idx[i];
        gl += gArr[b]; hl += hArr[b];
        float gr = G - gl, hr = H - hl;
        if (hl < minChildHess || hr < minChildHess) continue;
        float lam = lambda + catL2;
        float gain = calc_score(gl, hl, lam, alpha, maxDelta)
                   + calc_score(gr, hr, lam, alpha, maxDelta) - parentScore;
        if (gain > best.gain) {
            best.gain = gain; best.bin = uint(i + 1);
            best.gl = gl; best.hl = hl; best.flags = FLAG_CATEGORICAL;
        }
    }
    return best;
}

// One thread per (numeric feature, node); categorical features are handled
// by find_splits_cat. The scan itself lives in scan_numeric_split.
kernel void find_splits(
    device const float  *hist      [[buffer(0)]],
    device const uchar  *featFlags [[buffer(1)]],
    device const uchar  *featMask  [[buffer(2)]],   // 0 = excluded this tree
    device const char   *monotone  [[buffer(3)]],   // per feature: -1/0/+1
    device SplitResult  *results   [[buffer(4)]],
    device const float4 *stats     [[buffer(5)]],
    device const uint   *nodeSlot  [[buffer(6)]],
    device const uchar  *levelMask [[buffer(7)]],
    device const uint   *levelList [[buffer(8)]],
    device const uint   *lwSpec    [[buffer(9)]],
    device const NodeSplit *splits [[buffer(10)]],  // this tree's splits (heap ids)
    device const uint2  *icSets    [[buffer(11)]],
    device const uint   *scanOrder [[buffer(12)]],
    constant SplitParams &p        [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint node = gid.y;
    if (gid.x >= p.numFeatures || node >= p.numNodes) return;
    // Mixed lanes: threads take the features in scanOrder, narrow ones first. The 32
    // threads of a SIMD group run as long as the longest scan among them, so a
    // feature with 254 bins to scan would hold 31 neighbours with 14 to its length.
    uint f = p.ordered != 0u ? scanOrder[gid.x] : gid.x;
    if (featFlags[f] == 1) return;            // find_splits_cat owns these
    uint scanBins = featFlags[f] == 2 ? min(14u, p.numBins - 2u) : p.numBins - 2u;   // 2 = narrow
    // Liveness guard: dead nodes' histogram slices are never zeroed nor
    // written, so never read them. stats.z (sample count) is written by
    // decide_splits for both children of every real split; the root is
    // always live.
    uint absNode = split_abs_node(node, lwSpec, p);
    if ((p.levelStart > 0 && stats[p.levelStart + node].z < 1.0f)
        || !col_allowed(f, absNode, featMask, levelMask, levelList, p)
        || !ic_allowed(f, absNode, splits, icSets, p)) {
        results[node * p.numFeatures + f] = split_none();
        return;
    }
    device const float *h =
        hist + (((ulong)nodeSlot[node] * p.numFeatures + f) * p.numBins) * HIST_CH;
    results[node * p.numFeatures + f] =
        scan_numeric_split(h, p.numBins, scanBins, p.lambda, p.minChildHess, int(monotone[f]),
                           p.alpha, p.maxDelta);
}

// One candidate of the numeric scan, exactly as scan_numeric_split tests it.
inline void numeric_candidate(thread SplitResult &best, float gl, float hl, float G, float H,
                              float parentScore, uint b, uint flags, float lambda,
                              float minChildHess, int cst, float alpha, float maxDelta)
{
    float rg = G - gl, rh = H - hl;
    if (hl >= minChildHess && rh >= minChildHess) {
        bool ok = true;
        if (cst != 0) {
            float vl = calc_weight(gl, hl, lambda, alpha, maxDelta);
            float vr = calc_weight(rg, rh, lambda, alpha, maxDelta);
            ok = cst > 0 ? vl <= vr : vl >= vr;
        }
        float gain = calc_score(gl, hl, lambda, alpha, maxDelta)
                   + calc_score(rg, rh, lambda, alpha, maxDelta) - parentScore;
        if (ok && gain > best.gain) {
            best.gain = gain; best.bin = b; best.gl = gl; best.hl = hl; best.flags = flags;
        }
    }
}

// SIMD split search (fork, opt-in): one 32-lane simdgroup per (feature,
// node), each lane owning ceil(numBins / 32) consecutive bins; lane sums
// combine with a hardware prefix sum (float rounding differs from the serial
// scan in the last digit). Ties resolve to the lowest (bin, missing-right
// before missing-left), the candidate the serial scan's strict `>` keeps.
kernel void find_splits_simd(
    device const float  *hist      [[buffer(0)]],
    device const uchar  *featFlags [[buffer(1)]],
    device const uchar  *featMask  [[buffer(2)]],
    device const char   *monotone  [[buffer(3)]],
    device SplitResult  *results   [[buffer(4)]],
    device const float4 *stats     [[buffer(5)]],
    device const uint   *nodeSlot  [[buffer(6)]],
    device const uchar  *levelMask [[buffer(7)]],
    device const uint   *levelList [[buffer(8)]],
    device const uint   *lwSpec    [[buffer(9)]],
    device const NodeSplit *splits [[buffer(10)]],
    device const uint2  *icSets    [[buffer(11)]],
    constant SplitParams &p        [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint f = gid.x >> 5, node = gid.y;               // uniform per simdgroup
    if (f >= p.numFeatures || node >= p.numNodes) return;
    if (featFlags[f] == 1) return;
    uint absNode = split_abs_node(node, lwSpec, p);
    if ((p.levelStart > 0 && stats[p.levelStart + node].z < 1.0f)
        || !col_allowed(f, absNode, featMask, levelMask, levelList, p)
        || !ic_allowed(f, absNode, splits, icSets, p)) {
        if (lane == 0) results[node * p.numFeatures + f] = split_none();
        return;
    }
    device const float *h =
        hist + (((ulong)nodeSlot[node] * p.numFeatures + f) * p.numBins) * HIST_CH;
    uint numBins = p.numBins, dataBins = numBins - 1;
    uint per = (numBins + 31u) >> 5;                 // <= 8 (numBins <= 256)
    uint b0 = lane * per;
    float g[8], hh[8], pg[8], ph[8];
    for (uint k = 0; k < 8; ++k) {
        uint b = b0 + k;
        bool in = k < per && b < numBins;
        g[k] = in ? h[b * HIST_CH] : 0.0f;
        hh[k] = in ? h[b * HIST_CH + 1] : 0.0f;
    }
    float sg = 0.0f, sh = 0.0f;
    for (uint k = 0; k < per; ++k) { sg += g[k]; sh += hh[k]; }
    float eg = simd_prefix_exclusive_sum(sg), eh = simd_prefix_exclusive_sum(sh);
    for (uint k = 0; k < per; ++k) { eg += g[k]; eh += hh[k]; pg[k] = eg; ph[k] = eh; }
    float G = simd_sum(sg), H = simd_sum(sh);
    float parentScore = calc_score(G, H, p.lambda, p.alpha, p.maxDelta);
    float Gm = h[dataBins * HIST_CH], Hm = h[dataBins * HIST_CH + 1];
    int cst = int(monotone[f]);
    SplitResult best = split_none();
    for (uint k = 0; k < per; ++k) {
        uint b = b0 + k;
        if (b + 1 >= dataBins) break;
        numeric_candidate(best, pg[k], ph[k], G, H, parentScore, b, 0u,
                          p.lambda, p.minChildHess, cst, p.alpha, p.maxDelta);
        if (Hm > 0.0f)
            numeric_candidate(best, pg[k] + Gm, ph[k] + Hm, G, H, parentScore, b,
                              FLAG_DEFAULT_LEFT, p.lambda, p.minChildHess, cst,
                              p.alpha, p.maxDelta);
    }
    // Lane order is bin order: the max gain, lowest lane on ties.
    float bestGain = simd_max(best.gain);
    uint winner = simd_min(best.gain == bestGain ? lane : 32u);
    if (lane == winner) results[node * p.numFeatures + f] = best;
    else if (winner == 32u && lane == 0) results[node * p.numFeatures + f] = split_none();
}

// Categorical split search, one 256-thread threadgroup per (feature, node).
// LightGBM's Fisher method: eligible bins (h > 0, count >= minDataPerGroup)
// sort by g/(h + smooth) — a stable bitonic sort in threadgroup memory,
// ties by bin — then thread 0 scans prefixes of that order with the same
// arithmetic as before. The winning subset's bitmask is written here so no
// apply kernel ever sorts again. `bin` in the result is the prefix length.
kernel void find_splits_cat(
    device const float  *hist      [[buffer(0)]],
    device const uint   *catIndex  [[buffer(1)]],   // feature id per categorical column
    device const uchar  *featMask  [[buffer(2)]],
    device SplitResult  *results   [[buffer(3)]],
    device const float4 *stats     [[buffer(4)]],
    device const uint   *nodeSlot  [[buffer(5)]],
    device uint         *splitMask [[buffer(6)]],   // 8 words per (node, feature)
    device const uchar  *levelMask [[buffer(7)]],
    device const uint   *levelList [[buffer(8)]],
    device const uint   *lwSpec    [[buffer(9)]],
    device const NodeSplit *splits [[buffer(10)]],
    device const uint2  *icSets    [[buffer(11)]],
    constant SplitParams &p        [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint f = catIndex[tg.x], node = tg.y;
    if (node >= p.numNodes) return;
    uint absNode = split_abs_node(node, lwSpec, p);
    bool dead = (p.levelStart > 0 && stats[p.levelStart + node].z < 1.0f)
        || !col_allowed(f, absNode, featMask, levelMask, levelList, p)
        || !ic_allowed(f, absNode, splits, icSets, p);
    if (dead) {
        if (tid == 0) results[node * p.numFeatures + f] = split_none();
        return;
    }
    device const float *h =
        hist + (((ulong)nodeSlot[node] * p.numFeatures + f) * p.numBins) * HIST_CH;

    threadgroup float key[TG_SIZE];
    threadgroup ushort idx[TG_SIZE];
    threadgroup float gArr[TG_SIZE], hArr[TG_SIZE];
    threadgroup atomic_uint maskTG[8];
    threadgroup uint bestK;

    float g = 0.0f, hh = 0.0f, c = 0.0f;
    if (tid < p.numBins) { g = h[tid*HIST_CH]; hh = h[tid*HIST_CH+1]; c = h[tid*HIST_CH+2]; }
    gArr[tid] = g; hArr[tid] = hh;
    bool eligible = tid < p.numBins && hh > 0.0f && c >= p.minDataPerGroup;
    key[tid] = eligible ? g / (hh + p.catSmooth) : INFINITY;
    idx[tid] = ushort(tid);
    if (tid < 8) atomic_store_explicit(&maskTG[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= TG_SIZE; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint o = tid ^ j;
            if (o > tid) {
                float ka = key[tid], kb = key[o];
                ushort ia = idx[tid], ib = idx[o];
                bool asc = (tid & k) == 0;
                bool gt = ka > kb || (ka == kb && ia > ib);
                if (gt == asc) { key[tid] = kb; key[o] = ka; idx[tid] = ib; idx[o] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0) {
        float G = 0.0f, H = 0.0f;
        for (uint b = 0; b < p.numBins; ++b) { G += gArr[b]; H += hArr[b]; }
        int m = 0;
        while (m < int(TG_SIZE) && key[m] < INFINITY) ++m;
        // At most maxCatThreshold categories go left (LightGBM's
        // max_cat_threshold), curbing subset overfitting.
        int limit = min(m - 1, int(p.maxCatThreshold));
        SplitResult r = scan_cat_prefixes(gArr, hArr, idx, limit, G, H,
                                          p.lambda, p.catL2, p.minChildHess,
                                          p.alpha, p.maxDelta);
        results[node * p.numFeatures + f] = r;
        bestK = r.bin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < bestK) {
        uint b = idx[tid];
        atomic_fetch_or_explicit(&maskTG[b >> 5], 1u << (b & 31u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8)
        splitMask[((ulong)node * p.numFeatures + f) * 8 + tid] =
            atomic_load_explicit(&maskTG[tid], memory_order_relaxed);
}


inline float mask_count(device const float *h, device const uint *m, uint numBins) {
    float c = 0.0f;
    for (uint b = 0; b < numBins; ++b)
        if ((m[b >> 5] >> (b & 31u)) & 1u) c += h[b*HIST_CH+2];
    return c;
}

// Best split over a node's per-feature candidates; bestF stays -1 if none.
inline SplitResult best_feature(device const SplitResult *results, uint numFeatures,
                                thread int &bestF)
{
    bestF = -1;
    SplitResult best = split_none();
    for (uint f = 0; f < numFeatures; ++f) {
        SplitResult r = results[f];
        if (r.gain > best.gain) { best = r; bestF = int(f); }
    }
    return best;
}

// Rows going left under `s`, from the split feature's histogram slice.
// `mask` is the categorical subset (read only for categorical splits).
inline float left_count(device const float *h, SplitResult s, device const uint *mask,
                        uint numBins)
{
    if (s.flags & FLAG_CATEGORICAL) return mask_count(h, mask, numBins);
    float c = 0.0f;
    for (uint b = 0; b <= s.bin; ++b) c += h[b*HIST_CH+2];
    if (s.flags & FLAG_DEFAULT_LEFT) c += h[(numBins-1)*HIST_CH+2];
    return c;
}

// Monotone bounds propagation (LightGBM basic mode): children inherit the
// parent's bounds; a split on a constrained feature additionally caps both
// sides at the midpoint of the two child values. The midpoint is clamped
// into the parent's bounds FIRST: nested constrained splits can otherwise
// drift it past an inherited bound, crossing the child interval (lo > hi)
// and silently discarding the ancestor's constraint.
inline void child_bounds(float2 pb, int cst, float lG, float lH, float rG, float rH,
                         float lambda, float alpha, float maxDelta,
                         thread float2 &lb, thread float2 &rb)
{
    lb = pb; rb = pb;
    if (cst == 0) return;
    float vl = calc_weight(lG, lH, lambda, alpha, maxDelta);
    float vr = calc_weight(rG, rH, lambda, alpha, maxDelta);
    float mid = clamp(0.5f * (vl + vr), pb.x, pb.y);
    if (cst > 0) { lb.y = min(lb.y, mid); rb.x = max(rb.x, mid); }
    else         { lb.x = max(lb.x, mid); rb.y = min(rb.y, mid); }
}

inline float leaf_value(float G, float H, float lambda, float alpha, float maxDelta,
                        float learningRate, float2 bb) {
    return learningRate * clamp(calc_weight(G, H, lambda, alpha, maxDelta), bb.x, bb.y);
}

inline bool goes_left(uchar b, NodeSplit s, uint numBins,
                      device const uint *catMask, uint node)
{
    if (s.flags & FLAG_CATEGORICAL)
        return (catMask[node * 8u + b / 32u] >> (b % 32u)) & 1u;
    if (b == uchar(numBins - 1))
        return (s.flags & FLAG_DEFAULT_LEFT) != 0;
    return b <= uchar(s.bin);
}

// --- Leaf-wise growth ---------------------------------------------------
// Device-driven best-first control: leaf_pick_apply chooses the next leaf
// to split and writes a work descriptor (LWSpec); every worker kernel in
// the fixed per-split pipeline guards on spec.active, so the whole tree is
// one statically-encoded command buffer with zero host round-trips and no
// indirect dispatches. The host replays the same kernels one split at a
// time in oracle mode (leafWiseHostDriven) for testing.

struct LWParams {
    uint numLeaves; uint maxDepth; uint samplesPerGroup; uint sliceLen;
    uint numFeatures; uint numBins; uint numTiles; uint numSamples;
    float lambda; float learningRate; float minSplitGain; float catSmooth;
    float minDataPerGroup; uint numCat; float alpha; float maxDelta;
    uint numLive;
};

struct LWOpen {
    uint node; uint slot; uint segStart; uint count;
    float G; float H;
    uint depth; int bestF;          // -1 closed/leaf, -2 eval pending
    SplitResult best;
    uint mask[8];                   // categorical subset (valid when best is categorical)
};

struct LWState {
    uint openCount; uint leaves; uint nextSlot; uint done;
    uint smallIdx; uint bigIdx; uint pad0; uint pad1;
};

struct LWSpec {
    uint segStart; uint segCount; uint feature; uint bin; uint flags;
    uint active;                    // partition/build/find pipeline runs
    uint childSlot; uint parentSlot; uint needsZero;
    uint smallStart; uint smallCount;
    uint findNode;                  // heap id of the row-0 (smaller) child; LWSPEC_FIND_NODE
};

inline bool part_left(uchar b, device const uint *mask, device const LWSpec *s,
                      uint numBins) {
    if (s->flags & FLAG_CATEGORICAL)
        return (mask[b / 32u] >> (b % 32u)) & 1u;
    if (b == uchar(numBins - 1))
        return (s->flags & FLAG_DEFAULT_LEFT) != 0;
    return b <= uchar(s->bin);
}

kernel void partition_count(
    device const uchar *bins      [[buffer(0)]],
    device const uint  *order     [[buffer(1)]],
    device const uint  *mask      [[buffer(2)]],
    device uint        *groupLeft [[buffer(3)]],
    device const LWSpec *spec     [[buffer(4)]],
    device const uint  *featPos   [[buffer(5)]],
    constant LWParams  &p         [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (!spec->active) return;
    uint g = tg.x;
    uint gStart = g * p.samplesPerGroup;
    uint pos = featPos[spec->feature];
    threadgroup atomic_uint tot;
    if (tid == 0) atomic_store_explicit(&tot, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gStart < spec->segCount) {
        uint gEnd = min(gStart + p.samplesPerGroup, spec->segCount);
        uint cnt = 0;
        for (uint sIdx = gStart + tid; sIdx < gEnd; sIdx += TG_SIZE) {
            uint i = order[spec->segStart + sIdx];
            uchar b = bin_at(bins, pos, i, p.numSamples);
            if (part_left(b, mask, spec, p.numBins)) ++cnt;
        }
        atomic_fetch_add_explicit(&tot, cnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && gStart < spec->segCount)
        groupLeft[g] = atomic_load_explicit(&tot, memory_order_relaxed);
}

kernel void partition_scan(
    device uint         *groupLeft [[buffer(0)]],
    device uint         *totals    [[buffer(1)]],
    device const LWSpec *spec      [[buffer(2)]],
    constant LWParams   &p         [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i != 0 || !spec->active) return;
    uint numGroups = (spec->segCount + p.samplesPerGroup - 1) / p.samplesPerGroup;
    uint acc = 0;
    for (uint g = 0; g < numGroups; ++g) {
        uint c = groupLeft[g];
        groupLeft[g] = acc;
        acc += c;
    }
    totals[0] = acc;
}

kernel void partition_scatter(
    device const uchar *bins      [[buffer(0)]],
    device const uint  *order     [[buffer(1)]],
    device const uint  *mask      [[buffer(2)]],
    device const uint  *groupLeft [[buffer(3)]],
    device const uint  *totals    [[buffer(4)]],
    device uint        *outOrder  [[buffer(5)]],
    device const LWSpec *spec     [[buffer(6)]],
    device const uint  *featPos   [[buffer(7)]],
    constant LWParams  &p         [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (!spec->active) return;
    uint g = tg.x;
    uint gStart = g * p.samplesPerGroup;
    if (gStart >= spec->segCount) return;
    uint pos = featPos[spec->feature];
    uint gEnd = min(gStart + p.samplesPerGroup, spec->segCount);
    uint n = gEnd - gStart;
    uint per = (n + TG_SIZE - 1) / TG_SIZE;
    uint cStart = gStart + min(tid * per, n);
    uint cEnd = gStart + min((tid + 1) * per, n);

    uint myLeft = 0;
    for (uint sIdx = cStart; sIdx < cEnd; ++sIdx) {
        uint i = order[spec->segStart + sIdx];
        uchar b = bin_at(bins, pos, i, p.numSamples);
        if (part_left(b, mask, spec, p.numBins)) ++myLeft;
    }
    threadgroup uint lefts[TG_SIZE];
    threadgroup uint lbase[TG_SIZE], rbase[TG_SIZE];
    lefts[tid] = myLeft;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint la = 0, ra = 0;
        for (uint t = 0; t < TG_SIZE; ++t) {
            uint tn = min((t + 1) * per, n) - min(t * per, n);
            lbase[t] = la; rbase[t] = ra;
            la += lefts[t]; ra += tn - lefts[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint leftTotal = totals[0];
    uint lpos = spec->segStart + groupLeft[g] + lbase[tid];
    uint rpos = spec->segStart + leftTotal + (gStart - groupLeft[g]) + rbase[tid];
    for (uint sIdx = cStart; sIdx < cEnd; ++sIdx) {
        uint i = order[spec->segStart + sIdx];
        uchar b = bin_at(bins, pos, i, p.numSamples);
        if (part_left(b, mask, spec, p.numBins)) outOrder[lpos++] = i;
        else                                     outOrder[rpos++] = i;
    }
}

kernel void copy_region(
    device const uint   *src  [[buffer(0)]],
    device uint         *dst  [[buffer(1)]],
    device const LWSpec *spec [[buffer(2)]],
    uint j [[thread_position_in_grid]])
{
    if (!spec->active || j >= spec->segCount) return;
    dst[spec->segStart + j] = src[spec->segStart + j];
}

// sibling = parent - child, in place in the parent's histogram slot.
kernel void subtract_slot(
    device float        *hist [[buffer(0)]],
    device const LWSpec *spec [[buffer(1)]],
    device const uchar  *buildMask [[buffer(2)]],
    device const uint   *liveBins  [[buffer(3)]],
    constant LWParams   &p    [[buffer(4)]],
    uint x [[thread_position_in_grid]])
{
    if (!spec->active || x >= live_len(p.numLive, p.sliceLen)) return;
    uint j = live_slot(liveBins, p.numLive, x);
    if (buildMask[j / (p.numBins * HIST_CH)] == 0) return;
    hist[(ulong)spec->parentSlot * p.sliceLen + j] -=
        hist[(ulong)spec->childSlot * p.sliceLen + j];
}

// Reset per-tree device state: heap arrays to "leaf, value 0" and the
// control state to empty.
kernel void leaf_reset(
    device NodeSplit *splits     [[buffer(0)]],
    device float     *leafValues [[buffer(1)]],
    device uint      *catMask    [[buffer(2)]],
    device float     *gains      [[buffer(3)]],
    device float     *cover      [[buffer(4)]],
    device LWState   *state      [[buffer(5)]],
    device LWSpec    *spec       [[buffer(6)]],
    constant uint    &totalNodes [[buffer(7)]],
    uint n [[thread_position_in_grid]])
{
    if (n < totalNodes) {
        NodeSplit leaf; leaf.feature = -1; leaf.bin = 0; leaf.flags = 0;
        splits[n] = leaf;
        leafValues[n] = 0.0f;
        gains[n] = 0.0f;
        cover[n] = 0.0f;
        for (uint w = 0; w < 8; ++w) catMask[n * 8 + w] = 0u;
    }
    if (n == 0) {
        state->openCount = 0; state->leaves = 0; state->nextSlot = 1;
        state->done = 0; state->smallIdx = 0; state->bigIdx = 0;
        spec->active = 0;
    }
}

// Fold a find pass's results (row 0 or 1 of `results`) into pending leaf
// `oi`, capturing the categorical subset mask before the slot is reused.
inline void lw_fold(device LWOpen *open, uint oi, device const SplitResult *results,
                    device const uint *splitMask, uint row, uint numFeatures)
{
    int cf;
    SplitResult cbest = best_feature(results + row * numFeatures, numFeatures, cf);
    open[oi].bestF = cf;
    open[oi].best = cbest;
    if (cf >= 0 && (cbest.flags & FLAG_CATEGORICAL))
        for (uint w = 0; w < 8; ++w)
            open[oi].mask[w] = splitMask[(row * numFeatures + uint(cf)) * 8 + w];
}

// Index of the open leaf with the largest finite gain above minSplitGain,
// or -1 when nothing is worth splitting.
inline int lw_pick(device const LWOpen *open, uint openCount, float minSplitGain) {
    int bi = -1;
    float bg = minSplitGain;
    for (uint i = 0; i < openCount; ++i) {
        if (open[i].bestF >= 0 && isfinite(open[i].best.gain)
            && open[i].best.gain > bg) {
            bg = open[i].best.gain; bi = int(i);
        }
    }
    return bi;
}

// After the root's histogram + find: totals, root leaf value, open[0].
kernel void leaf_init(
    device const SplitResult *results [[buffer(0)]],
    device const float *hist          [[buffer(1)]],   // slot 0
    device LWOpen  *open              [[buffer(2)]],
    device LWState *state             [[buffer(3)]],
    device float   *leafValues        [[buffer(4)]],
    device float   *cover             [[buffer(5)]],
    device float2  *bounds            [[buffer(6)]],
    device const uint *rootCount      [[buffer(7)]],
    device const uint *splitMask      [[buffer(8)]],
    constant LWParams &p              [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    float G = 0.0f, H = 0.0f, C = 0.0f;
    for (uint b = 0; b < p.numBins; ++b) {
        G += hist[b*HIST_CH]; H += hist[b*HIST_CH+1]; C += hist[b*HIST_CH+2];
    }
    int bestF;
    SplitResult best = best_feature(results, p.numFeatures, bestF);
    bounds[0] = float2(-FLT_MAX, FLT_MAX);
    leafValues[0] = leaf_value(G, H, p.lambda, p.alpha, p.maxDelta, p.learningRate, bounds[0]);
    cover[0] = C;
    LWOpen root;
    root.node = 0; root.slot = 0; root.segStart = 0; root.count = rootCount[0];
    root.G = G; root.H = H; root.depth = 0; root.bestF = bestF; root.best = best;
    if (bestF >= 0 && (best.flags & FLAG_CATEGORICAL))
        for (uint w = 0; w < 8; ++w) root.mask[w] = splitMask[uint(bestF) * 8 + w];
    open[0] = root;
    state->openCount = 1;
    state->leaves = 1;
}

// Pick the best open leaf and apply its split; describe the next
// pipeline's work in spec (or deactivate everything when finished).
kernel void leaf_pick_apply(
    device LWOpen  *open        [[buffer(0)]],
    device LWState *state       [[buffer(1)]],
    device const float *hist    [[buffer(2)]],   // pool base
    device const SplitResult *results [[buffer(14)]],
    device NodeSplit *splits    [[buffer(3)]],
    device float   *leafValues  [[buffer(4)]],
    device uint    *catMask     [[buffer(5)]],
    device float   *gains       [[buffer(6)]],
    device float   *cover       [[buffer(7)]],
    device float2  *bounds      [[buffer(8)]],
    device const char *monotone [[buffer(9)]],
    device uint    *mask8       [[buffer(10)]],
    device LWSpec  *spec        [[buffer(11)]],
    device uint    *slotMap     [[buffer(12)]],  // [0]=child slot [1]=parent slot
    device uint    *segIO       [[buffer(13)]],  // [0]=build segStart [1]=build count
    device const uint *splitMask [[buffer(15)]],
    constant LWParams &p        [[buffer(16)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    // Fold the previous split's find results into its two pending leaves
    // (replaces a separate collect dispatch per split).
    if (spec->active) {
        uint idxs[2] = { state->smallIdx, state->bigIdx };
        for (uint row = 0; row < 2; ++row) {
            uint oi = idxs[row];
            if (open[oi].bestF == -2)
                lw_fold(open, oi, results, splitMask, row, p.numFeatures);
        }
    }
    spec->active = 0;
    segIO[1] = 0;                       // build_histograms sees count 0 when idle
    if (state->done != 0 || state->leaves >= p.numLeaves) { state->done = 1; return; }

    int bi = lw_pick(open, state->openCount, p.minSplitGain);
    if (bi < 0) { state->done = 1; return; }
    LWOpen L = open[bi];

    int bestF = L.bestF;
    SplitResult best = L.best;
    device const float *h =
        hist + (((ulong)L.slot * p.numFeatures + uint(bestF)) * p.numBins) * HIST_CH;

    uint m8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (best.flags & FLAG_CATEGORICAL)
        for (uint w = 0; w < 8; ++w) m8[w] = L.mask[w];
    float leftCount = left_count(h, best, &open[bi].mask[0], p.numBins);
    NodeSplit ns; ns.feature = bestF; ns.bin = best.bin; ns.flags = best.flags;
    splits[L.node] = ns;
    gains[L.node] = best.gain;
    for (uint w = 0; w < 8; ++w) {
        catMask[L.node * 8u + w] = m8[w];
        mask8[w] = m8[w];
    }

    uint lcNode = 2 * L.node + 1, rcNode = 2 * L.node + 2;
    float lG = best.gl, lH = best.hl;
    float rG = L.G - lG, rH = L.H - lH;
    uint lCount = uint(leftCount);
    uint rCount = L.count - lCount;
    int cst = (best.flags & FLAG_CATEGORICAL) ? 0 : int(monotone[bestF]);
    float2 lb, rb;
    child_bounds(bounds[L.node], cst, lG, lH, rG, rH, p.lambda, p.alpha, p.maxDelta, lb, rb);
    bounds[lcNode] = lb;
    bounds[rcNode] = rb;
    cover[lcNode] = leftCount;
    cover[rcNode] = float(rCount);
    leafValues[lcNode] = leaf_value(lG, lH, p.lambda, p.alpha, p.maxDelta, p.learningRate, lb);
    leafValues[rcNode] = leaf_value(rG, rH, p.lambda, p.alpha, p.maxDelta, p.learningRate, rb);

    uint childDepth = L.depth + 1;
    bool canEval = childDepth < p.maxDepth && state->leaves + 1 < p.numLeaves
        && lCount > 0 && rCount > 0;
    bool leftBuilds = lCount <= rCount;

    uint i0 = state->openCount;
    uint i1 = state->openCount + 1;
    state->openCount += 2;
    state->leaves += 1;
    open[bi].bestF = -1;
    open[bi].best.gain = -INFINITY;

    LWOpen cl;
    cl.node = lcNode; cl.segStart = L.segStart; cl.count = lCount;
    cl.G = lG; cl.H = lH; cl.depth = childDepth;
    cl.bestF = canEval ? -2 : -1;
    cl.best = split_none();
    LWOpen cr = cl;
    cr.node = rcNode; cr.segStart = L.segStart + lCount; cr.count = rCount;
    cr.G = rG; cr.H = rH;

    if (canEval) {
        uint newSlot = state->nextSlot;
        state->nextSlot += 1;
        if (leftBuilds) { cl.slot = newSlot; cr.slot = L.slot; }
        else            { cr.slot = newSlot; cl.slot = L.slot; }
        spec->segStart = L.segStart; spec->segCount = L.count;
        spec->feature = uint(bestF); spec->bin = best.bin;
        spec->flags = best.flags;
        spec->childSlot = newSlot;
        spec->parentSlot = L.slot;
        spec->smallStart = leftBuilds ? cl.segStart : cr.segStart;
        spec->smallCount = leftBuilds ? cl.count : cr.count;
        spec->findNode = leftBuilds ? lcNode : rcNode;
        spec->needsZero = spec->smallCount > p.samplesPerGroup ? 1u : 0u;
        spec->active = 1;
        slotMap[0] = newSlot;
        slotMap[1] = L.slot;
        segIO[0] = spec->smallStart;
        segIO[1] = spec->smallCount;
        state->smallIdx = leftBuilds ? i0 : i1;
        state->bigIdx = leftBuilds ? i1 : i0;
    } else {
        cl.slot = 0; cr.slot = 0;
    }
    open[i0] = cl;
    open[i1] = cr;
}

// Fused per-split step for single-threadgroup segments (rows small
// enough that every segment fits one group): thread 0 folds the previous
// find results, picks and applies the best split; then the whole group
// partitions the split leaf's order segment in place. Replaces four
// dispatches (pick, count, scan, scatter+copy) with one, eliminating the
// single-thread pipeline bubbles that dominate small-split cost.
kernel void leaf_step(
    device LWOpen  *open        [[buffer(0)]],
    device LWState *state       [[buffer(1)]],
    device float   *hist        [[buffer(2)]],
    device NodeSplit *splits    [[buffer(3)]],
    device float   *leafValues  [[buffer(4)]],
    device uint    *catMask     [[buffer(5)]],
    device float   *gains       [[buffer(6)]],
    device float   *cover       [[buffer(7)]],
    device float2  *bounds      [[buffer(8)]],
    device const char *monotone [[buffer(9)]],
    device uint    *mask8       [[buffer(10)]],
    device LWSpec  *spec        [[buffer(11)]],
    device uint    *slotMap     [[buffer(12)]],
    device uint    *segIO       [[buffer(13)]],
    device const SplitResult *results [[buffer(14)]],
    device const uchar *bins    [[buffer(15)]],
    device uint    *order       [[buffer(16)]],
    device uint    *scratch     [[buffer(17)]],
    device float4  *stats       [[buffer(18)]],
    device uint    *argsBuild   [[buffer(19)]],   // 3 uints each: tg counts
    device uint    *argsSub     [[buffer(20)]],
    device uint    *argsFind    [[buffer(21)]],
    device const uint *splitMask [[buffer(22)]],
    device uint    *argsFindCat [[buffer(23)]],
    device const uint *featPos  [[buffer(24)]],
    constant LWParams &p        [[buffer(25)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid == 0) {
        // --- pick + apply (same logic as leaf_pick_apply) ---
        if (spec->active) {
            uint idxs[2] = { state->smallIdx, state->bigIdx };
            for (uint row = 0; row < 2; ++row) {
                uint oi = idxs[row];
                if (open[oi].bestF == -2)
                    lw_fold(open, oi, results, splitMask, row, p.numFeatures);
            }
        }
        spec->active = 0;
        segIO[1] = 0;
        stats[1] = float4(0, 0, 0, 0);
        stats[2] = float4(0, 0, 0, 0);
        // Idle iterations dispatch ZERO threadgroups downstream.
        argsBuild[0] = 0; argsBuild[1] = 0; argsBuild[2] = 0;
        argsSub[0] = 0; argsSub[1] = 1; argsSub[2] = 1;
        argsFind[0] = 0; argsFind[1] = 1; argsFind[2] = 1;
        argsFindCat[0] = 0; argsFindCat[1] = 1; argsFindCat[2] = 1;
        if (state->done != 0 || state->leaves >= p.numLeaves) {
            state->done = 1;
        } else {
            int bi = lw_pick(open, state->openCount, p.minSplitGain);
            if (bi < 0) {
                state->done = 1;
            } else {
                LWOpen L = open[bi];
                int bestF = L.bestF;
                SplitResult best = L.best;
                device const float *h = hist
                    + (((ulong)L.slot * p.numFeatures + uint(bestF)) * p.numBins) * HIST_CH;
                uint m8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (best.flags & FLAG_CATEGORICAL)
                    for (uint w = 0; w < 8; ++w) m8[w] = L.mask[w];
                float leftCount = left_count(h, best, &open[bi].mask[0], p.numBins);
                NodeSplit ns; ns.feature = bestF; ns.bin = best.bin; ns.flags = best.flags;
                splits[L.node] = ns;
                gains[L.node] = best.gain;
                for (uint w = 0; w < 8; ++w) {
                    catMask[L.node * 8u + w] = m8[w];
                    mask8[w] = m8[w];
                }
                uint lcNode = 2 * L.node + 1, rcNode = 2 * L.node + 2;
                float lG = best.gl, lH = best.hl;
                float rG = L.G - lG, rH = L.H - lH;
                uint lCount = uint(leftCount);
                uint rCount = L.count - lCount;
                int cst = (best.flags & FLAG_CATEGORICAL) ? 0 : int(monotone[bestF]);
                float2 lb, rb;
                child_bounds(bounds[L.node], cst, lG, lH, rG, rH, p.lambda, p.alpha, p.maxDelta, lb, rb);
                bounds[lcNode] = lb;
                bounds[rcNode] = rb;
                cover[lcNode] = leftCount;
                cover[rcNode] = float(rCount);
                leafValues[lcNode] = leaf_value(lG, lH, p.lambda, p.alpha, p.maxDelta, p.learningRate, lb);
                leafValues[rcNode] = leaf_value(rG, rH, p.lambda, p.alpha, p.maxDelta, p.learningRate, rb);
                uint childDepth = L.depth + 1;
                bool canEval = childDepth < p.maxDepth
                    && state->leaves + 1 < p.numLeaves && lCount > 0 && rCount > 0;
                bool leftBuilds = lCount <= rCount;
                uint i0 = state->openCount;
                uint i1 = state->openCount + 1;
                state->openCount += 2;
                state->leaves += 1;
                open[bi].bestF = -1;
                open[bi].best.gain = -INFINITY;
                LWOpen cl;
                cl.node = lcNode; cl.segStart = L.segStart; cl.count = lCount;
                cl.G = lG; cl.H = lH; cl.depth = childDepth;
                cl.bestF = canEval ? -2 : -1;
                cl.best = split_none();
                cl.slot = 0;
                LWOpen cr = cl;
                cr.node = rcNode; cr.segStart = L.segStart + lCount; cr.count = rCount;
                cr.G = rG; cr.H = rH;
                if (canEval) {
                    uint newSlot = state->nextSlot;
                    state->nextSlot += 1;
                    if (leftBuilds) { cl.slot = newSlot; cr.slot = L.slot; }
                    else            { cr.slot = newSlot; cl.slot = L.slot; }
                    spec->segStart = L.segStart; spec->segCount = L.count;
                    spec->feature = uint(bestF); spec->bin = best.bin;
                    spec->flags = best.flags;
                    spec->childSlot = newSlot;
                    spec->parentSlot = L.slot;
                    spec->smallStart = leftBuilds ? cl.segStart : cr.segStart;
                    spec->smallCount = leftBuilds ? cl.count : cr.count;
                    spec->findNode = leftBuilds ? lcNode : rcNode;
                    spec->needsZero = spec->smallCount > p.samplesPerGroup ? 1u : 0u;
                    spec->active = 1;
                    slotMap[0] = newSlot;
                    slotMap[1] = L.slot;
                    segIO[0] = spec->smallStart;
                    segIO[1] = spec->smallCount;
                    state->smallIdx = leftBuilds ? i0 : i1;
                    state->bigIdx = leftBuilds ? i1 : i0;
                    stats[1] = float4(0, 0, 1, 0);
                    stats[2] = float4(0, 0, 1, 0);
                    argsBuild[0] = (spec->smallCount + p.samplesPerGroup - 1)
                        / p.samplesPerGroup;
                    argsBuild[1] = p.numTiles; argsBuild[2] = 1;
                    argsSub[0] = (live_len(p.numLive, p.sliceLen) + TG_SIZE - 1) / TG_SIZE;
                    argsSub[1] = 1; argsSub[2] = 1;
                    argsFind[0] = (p.numFeatures + TG_SIZE - 1) / TG_SIZE;
                    argsFind[1] = 2; argsFind[2] = 1;
                    argsFindCat[0] = p.numCat; argsFindCat[1] = 2; argsFindCat[2] = 1;
                }
                open[i0] = cl;
                open[i1] = cr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (!spec->active) return;
    // No slot clearing: build_histograms writes single-group slots densely
    // and finalize_histograms writes every bin of multi-group slots.

    // --- single-group stable partition of the split segment ---
    uint segStart = spec->segStart, n = spec->segCount;
    uint per = (n + TG_SIZE - 1) / TG_SIZE;
    uint cStart = min(tid * per, n);
    uint cEnd = min((tid + 1) * per, n);
    uint myLeft = 0;
    uint pos = featPos[spec->feature];
    for (uint sIdx = cStart; sIdx < cEnd; ++sIdx) {
        uint i = order[segStart + sIdx];
        uchar b = bin_at(bins, pos, i, p.numSamples);
        if (part_left(b, mask8, spec, p.numBins)) ++myLeft;
    }
    threadgroup uint lefts[TG_SIZE];
    threadgroup uint lbase[TG_SIZE], rbase[TG_SIZE];
    threadgroup uint totalLeft;
    lefts[tid] = myLeft;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint la = 0, ra = 0;
        for (uint t2 = 0; t2 < TG_SIZE; ++t2) {
            uint tn = min((t2 + 1) * per, n) - min(t2 * per, n);
            lbase[t2] = la; rbase[t2] = ra;
            la += lefts[t2]; ra += tn - lefts[t2];
        }
        totalLeft = la;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lpos = segStart + lbase[tid];
    uint rpos = segStart + totalLeft + rbase[tid];
    for (uint sIdx = cStart; sIdx < cEnd; ++sIdx) {
        uint i = order[segStart + sIdx];
        uchar b = bin_at(bins, pos, i, p.numSamples);
        if (part_left(b, mask8, spec, p.numBins)) scratch[lpos++] = i;
        else                                      scratch[rpos++] = i;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint sIdx = tid; sIdx < n; sIdx += TG_SIZE) {
        order[segStart + sIdx] = scratch[segStart + sIdx];
    }
}

// GOSS (gradient-based one-side sampling), LightGBM-style: keep the// GOSS (gradient-based one-side sampling), LightGBM-style: keep the
// top-rate fraction of samples by |gradient| plus a uniform sample of the
// rest, amplifying the latter's gradients by (1-a)/b. The threshold is the
// approximate top-rate quantile from a 1024-bucket |g| histogram; kept
// indices are compacted into the level-0 order buffer.

#define GOSS_BUCKETS 1024

kernel void goss_grad_hist(
    device const float2 *gh      [[buffer(0)]],
    device const uint   *maxAbsG [[buffer(1)]],
    device atomic_uint  *buckets [[buffer(2)]],
    constant uint       &n       [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float mg = as_type<float>(maxAbsG[0]);
    if (mg <= 0.0f) return;
    uint b = min(uint(GOSS_BUCKETS - 1),
                 uint(fabs(gh[i].x) / mg * float(GOSS_BUCKETS)));
    atomic_fetch_add_explicit(&buckets[b], 1u, memory_order_relaxed);
}

// Scan buckets from the top until topCount samples are covered; the bucket's
// lower edge becomes the keep-threshold (ties above it are all kept).
kernel void goss_threshold(
    device const uint *buckets   [[buffer(0)]],
    device const uint *maxAbsG   [[buffer(1)]],
    device uint       *threshold [[buffer(2)]],   // f32 bits
    constant uint     &topCount  [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    float mg = as_type<float>(maxAbsG[0]);
    uint cum = 0;
    uint b = GOSS_BUCKETS;
    while (b > 0 && cum < topCount) {
        b -= 1;
        cum += buckets[b];
    }
    float t = mg > 0.0f ? float(b) / float(GOSS_BUCKETS) * mg : 0.0f;
    threshold[0] = as_type<uint>(t);
}

struct GossParams {
    uint numSamples; uint treeSeed; float otherProb; float weight;
};

inline uint wang_hash(uint x) {
    x = (x ^ 61u) ^ (x >> 16); x *= 9u; x ^= x >> 4;
    x *= 0x27d4eb2du; x ^= x >> 15;
    return x;
}

// Keep top-gradient samples (weight 1) and a hashed uniform sample of the
// rest (weight (1-a)/b, applied to grad AND hess in place). Kept indices
// are appended to orderOut via threadgroup-aggregated reservation; the
// weighted max |grad| feeds quantisation.
kernel void goss_select(
    device float2      *gh        [[buffer(0)]],
    device const uint  *threshold [[buffer(1)]],
    device uint        *orderOut  [[buffer(2)]],
    device atomic_uint *cursor    [[buffer(3)]],
    device atomic_uint *maxWGH    [[buffer(4)]],   // weighted max |g|, max h (f32 bits)
    constant GossParams &p        [[buffer(5)]],
    uint i   [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint localCnt;
    threadgroup uint blockBase;
    if (tid == 0) atomic_store_explicit(&localCnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool keep = false;
    float w = 1.0f;
    uint rank = 0;
    float g = 0.0f, hh = 0.0f;
    if (i < p.numSamples) {
        float2 v = gh[i];
        g = fabs(v.x);
        float t = as_type<float>(threshold[0]);
        if (g >= t) {
            keep = true;
        } else {
            uint h = wang_hash(i ^ (p.treeSeed * 0x9E3779B9u));
            if (float(h >> 8) * (1.0f / 16777216.0f) < p.otherProb) {
                keep = true; w = p.weight;
            }
        }
        hh = v.y * w;
        if (keep && w != 1.0f) gh[i] = float2(v.x * w, hh);
    }
    if (keep) rank = atomic_fetch_add_explicit(&localCnt, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint cnt = atomic_load_explicit(&localCnt, memory_order_relaxed);
        blockBase = cnt > 0
            ? atomic_fetch_add_explicit(cursor, cnt, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (keep) {
        orderOut[blockBase + rank] = i;
        atomic_fetch_max_explicit(&maxWGH[0], as_type<uint>(g * w), memory_order_relaxed);
        atomic_fetch_max_explicit(&maxWGH[1], as_type<uint>(hh), memory_order_relaxed);
    }
}

struct GossFinalizeParams { uint samplesPerGroup; uint numTiles; };

kernel void goss_finalize(
    device const uint *cursor       [[buffer(0)]],
    device uint       *buildCount0  [[buffer(1)]],
    device uint       *activeTotal0 [[buffer(2)]],
    device uint       *histArgs0    [[buffer(3)]],
    device uint       *routeArgs0   [[buffer(4)]],
    constant GossFinalizeParams &p  [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    uint kept = cursor[0];
    buildCount0[0] = kept;
    activeTotal0[0] = kept;
    histArgs0[0] = (kept + p.samplesPerGroup - 1) / p.samplesPerGroup;
    histArgs0[1] = p.numTiles;
    histArgs0[2] = 1;
    routeArgs0[0] = (kept + TG_SIZE - 1) / TG_SIZE;
    routeArgs0[1] = 1;
    routeArgs0[2] = 1;
}

struct RouteParams {
    uint levelStart; uint numLevel; uint numSamples; uint numBins;
    uint terminal; uint apply; uint predOffset;
};

// The per-level sample pass: walks the CURRENT level's node-grouped order
// entries (work is proportional to LIVE samples, shrinking as nodes die).
// Samples in leaf nodes get the leaf value applied to their prediction here
// and leave the active set; samples in split nodes are routed into their
// child's segment of the next order buffer. With `terminal` set (deepest
// level) children are leaves, so their values apply immediately instead of
// forwarding.
// Forwarding uses three-phase threadgroup aggregation to avoid hammering a
// handful of device cursors with millions of atomics at shallow levels:
// rank within the threadgroup via fast local atomics, reserve one block per
// (threadgroup, child) with a single device atomic, then write base + rank.
#define ROUTE_MAX_LOCAL 1024

kernel void route_samples(
    device const uint      *orderIn     [[buffer(0)]],
    device uint            *orderOut    [[buffer(1)]],
    device const uint      *segStart    [[buffer(2)]],   // this level, monotone
    device atomic_uint     *cursorsNext [[buffer(3)]],
    device const uint      *activeTotal [[buffer(4)]],
    device const NodeSplit *splits      [[buffer(5)]],
    device const float     *leafValues  [[buffer(6)]],
    device const uint      *catMask     [[buffer(7)]],
    device const uchar     *bins        [[buffer(8)]],
    device float           *preds       [[buffer(9)]],
    device const uint      *featPos     [[buffer(10)]],
    constant RouteParams   &p           [[buffer(11)]],
    uint s   [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint localCnt[ROUTE_MAX_LOCAL];
    threadgroup uint blockBase[ROUTE_MAX_LOCAL];
    uint numNext = p.numLevel * 2;
    bool agg = p.terminal == 0 && numNext <= ROUTE_MAX_LOCAL;
    if (agg) {
        for (uint c = tid; c < numNext; c += TG_SIZE)
            atomic_store_explicit(&localCnt[c], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // No early returns: every thread reaches the barriers below.
    uint i = 0, cl = 0, rank = 0;
    bool forwards = false;
    if (s < activeTotal[0]) {
        // Owning node: largest local index with segStart <= s. Dead nodes
        // carry duplicated starts; the later (live) index wins.
        uint lo = 0, hi = p.numLevel - 1;
        while (lo < hi) {
            uint mid = (lo + hi + 1) >> 1;
            if (segStart[mid] <= s) lo = mid; else hi = mid - 1;
        }
        uint pAbs = p.levelStart + lo;
        i = orderIn[s];
        NodeSplit sp = splits[pAbs];
        if (sp.feature < 0) {                 // leaf: settle this sample now
            if (p.apply) preds[p.predOffset + i] += leafValues[pAbs];
        } else {
            uchar b = bin_at(bins, featPos[sp.feature], i, p.numSamples);
            uint child = 2 * pAbs + 1
                       + (goes_left(b, sp, p.numBins, catMask, pAbs) ? 0 : 1);
            if (p.terminal) {                 // children are final leaves
                if (p.apply) preds[p.predOffset + i] += leafValues[child];
            } else {
                forwards = true;
                cl = child - (2 * p.levelStart + 1);
            }
        }
    }

    if (agg) {
        if (forwards)
            rank = atomic_fetch_add_explicit(&localCnt[cl], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < numNext; c += TG_SIZE) {
            uint cnt = atomic_load_explicit(&localCnt[c], memory_order_relaxed);
            blockBase[c] = cnt > 0
                ? atomic_fetch_add_explicit(&cursorsNext[c], cnt, memory_order_relaxed)
                : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (forwards) orderOut[blockBase[cl] + rank] = i;
    } else if (forwards) {
        uint pos = atomic_fetch_add_explicit(&cursorsNext[cl], 1u, memory_order_relaxed);
        orderOut[pos] = i;
    }
}

struct InitParams { uint rows; uint samplesPerGroup; uint numTiles; };

// Per-tree GPU-side reset of level 0's metadata (one root segment holding
// every sample) and its dispatch arguments.
kernel void init_tree(
    device uint   *segStart0    [[buffer(0)]],
    device uint   *buildCount0  [[buffer(1)]],
    device uint   *activeTotal0 [[buffer(2)]],
    device uint   *numDerive    [[buffer(3)]],
    device uint   *histArgs0    [[buffer(4)]],
    device uint   *routeArgs0   [[buffer(5)]],
    device float2 *bounds       [[buffer(6)]],   // leaf-value bounds (monotone)
    constant InitParams &p      [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    bounds[0] = float2(-INFINITY, INFINITY);
    segStart0[0] = 0;
    buildCount0[0] = p.rows;
    activeTotal0[0] = p.rows;
    numDerive[0] = 0;
    histArgs0[0] = (p.rows + p.samplesPerGroup - 1) / p.samplesPerGroup;
    histArgs0[1] = p.numTiles;
    histArgs0[2] = 1;
    routeArgs0[0] = (p.rows + TG_SIZE - 1) / TG_SIZE;
    routeArgs0[1] = 1;
    routeArgs0[2] = 1;
}

struct DecideParams {
    uint levelStart; uint numLevel; uint numFeatures; uint numBins;
    uint numTiles; uint samplesPerGroup; uint isLastLevel;
    float lambda; float learningRate; float minSplitGain; float catSmooth;
    float minDataPerGroup; float alpha; float maxDelta;
};

// GPU-side split decisions: one threadgroup per level. Phase 1 (parallel
// over nodes) reduces the per-feature split candidates, writes NodeSplit /
// leaf values / categorical masks, and derives child stats. Phase 2 (thread
// 0, tiny serial scan over <= 2^11 nodes) lays out the NEXT level's
// segments (every live child gets one; the smaller sibling additionally
// gets a histogram build), the subtraction map and both indirect dispatches.
// This removes every per-level CPU sync: a whole tree is one command buffer.
kernel void decide_splits(
    device const SplitResult *results       [[buffer(0)]],
    device const float       *hist          [[buffer(1)]],
    device NodeSplit         *splits        [[buffer(2)]],
    device float             *leafValues    [[buffer(3)]],
    device uint              *catMask       [[buffer(4)]],
    device float4            *stats         [[buffer(5)]],  // abs node: (G,H,count)
    device uint              *segStartNext  [[buffer(6)]],
    device uint              *cursorsNext   [[buffer(7)]],
    device uint              *buildCountNext [[buffer(8)]],
    device uint              *deriveMap     [[buffer(9)]],
    device uint              *numDerive     [[buffer(10)]],
    device uint              *activeTotalNext [[buffer(11)]],
    device uint              *histArgsNext  [[buffer(12)]],
    device uint              *routeArgsNext [[buffer(13)]],
    device float             *nodeGains     [[buffer(14)]],
    device float2            *bounds        [[buffer(15)]],
    device const char        *monotone      [[buffer(16)]],
    device const uint        *splitMask     [[buffer(17)]],
    constant DecideParams    &p             [[buffer(18)]],
    uint tid [[thread_position_in_threadgroup]])
{
    // Root totals from feature 0's histogram (all bins, missing included).
    // The host always builds feature 0, even when column sampling drops it.
    if (p.levelStart == 0 && tid == 0) {
        float G = 0.0f, H = 0.0f, C = 0.0f;
        for (uint b = 0; b < p.numBins; ++b) {
            G += hist[b*HIST_CH]; H += hist[b*HIST_CH+1]; C += hist[b*HIST_CH+2];
        }
        stats[0] = float4(G, H, C, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint local = tid; local < p.numLevel; local += TG_SIZE) {
        uint a = p.levelStart + local;
        float4 st = stats[a];
        NodeSplit leaf; leaf.feature = -1; leaf.bin = 0; leaf.flags = 0;
        if (st.z < 1.0f) {                       // dead node
            splits[a] = leaf; leafValues[a] = 0.0f; nodeGains[a] = 0.0f;
            continue;
        }
        int bestF;
        SplitResult best = best_feature(results + local * p.numFeatures, p.numFeatures, bestF);
        if (bestF >= 0 && isfinite(best.gain) && best.gain > p.minSplitGain) {
            NodeSplit ns; ns.feature = bestF; ns.bin = best.bin; ns.flags = best.flags;
            splits[a] = ns; leafValues[a] = 0.0f; nodeGains[a] = best.gain;
            device const float *h =
                hist + (((ulong)local * p.numFeatures + uint(bestF)) * p.numBins) * HIST_CH;
            device const uint *m = splitMask + ((ulong)local * p.numFeatures + uint(bestF)) * 8;
            if (best.flags & FLAG_CATEGORICAL)
                for (uint w = 0; w < 8; ++w) catMask[a*8u + w] = m[w];
            float leftCount = left_count(h, best, m, p.numBins);
            float rG = st.x - best.gl, rH = st.y - best.hl;
            stats[2*a+1] = float4(best.gl, best.hl, leftCount, 0.0f);
            stats[2*a+2] = float4(rG, rH, st.z - leftCount, 0.0f);
            int cst = (best.flags & FLAG_CATEGORICAL) ? 0 : int(monotone[bestF]);
            float2 lb, rb;
            child_bounds(bounds[a], cst, best.gl, best.hl, rG, rH, p.lambda, p.alpha, p.maxDelta, lb, rb);
            bounds[2*a+1] = lb;
            bounds[2*a+2] = rb;
        } else {
            splits[a] = leaf;
            nodeGains[a] = 0.0f;
            leafValues[a] = leaf_value(st.x, st.y, p.lambda, p.alpha, p.maxDelta, p.learningRate, bounds[a]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid != 0 || p.isLastLevel != 0) return;
    uint nextStart = 2 * p.levelStart + 1;
    uint numNext = p.numLevel * 2;
    uint start = 0, maxBuild = 0, nd = 0;
    for (uint cl = 0; cl < numNext; ++cl) {
        uint cAbs = nextStart + cl;
        uint pAbs = (cAbs - 1) >> 1;
        bool live = splits[pAbs].feature >= 0;
        uint cnt = live ? uint(stats[cAbs].z) : 0u;
        segStartNext[cl] = start;                 // dead: duplicated start
        cursorsNext[cl] = start;
        start += cnt;
        // The smaller sibling builds its histogram; ties go left. The other
        // is derived by subtraction.
        uint sibAbs = (cAbs & 1u) == 1u ? cAbs + 1 : cAbs - 1;
        uint sibCnt = live ? uint(stats[sibAbs].z) : 0u;
        bool builds = live &&
            ((cAbs & 1u) == 1u ? cnt <= sibCnt : cnt < sibCnt);
        buildCountNext[cl] = builds ? cnt : 0u;
        if (builds) maxBuild = max(maxBuild, cnt);
        if (live && !builds) {
            deriveMap[nd*3] = cl;
            deriveMap[nd*3+1] = pAbs - p.levelStart;
            deriveMap[nd*3+2] = sibAbs - nextStart;
            ++nd;
        }
    }
    numDerive[0] = nd;
    activeTotalNext[0] = start;
    histArgsNext[0] = (maxBuild + p.samplesPerGroup - 1) / p.samplesPerGroup;
    histArgsNext[1] = p.numTiles;
    histArgsNext[2] = numNext;
    routeArgsNext[0] = (start + TG_SIZE - 1) / TG_SIZE;
    routeArgsNext[1] = 1;
    routeArgsNext[2] = 1;
}

struct FinalParams { uint lastStart; uint numLast; float lambda; float learningRate;
                     float alpha; float maxDelta; };

// Nodes at the deepest level are always leaves; their stats were written by
// the last decide_splits pass.
kernel void final_leaves(
    device NodeSplit    *splits     [[buffer(0)]],
    device float        *leafValues [[buffer(1)]],
    device const float4 *stats      [[buffer(2)]],
    device const float2 *bounds     [[buffer(3)]],
    constant FinalParams &p         [[buffer(4)]],
    uint local [[thread_position_in_grid]])
{
    if (local >= p.numLast) return;
    uint a = p.lastStart + local;
    NodeSplit ns; ns.feature = -1; ns.bin = 0; ns.flags = 0;
    splits[a] = ns;
    float4 st = stats[a];
    leafValues[a] = st.z >= 1.0f
        ? leaf_value(st.x, st.y, p.lambda, p.alpha, p.maxDelta, p.learningRate, bounds[a]) : 0.0f;
}

// Copy per-node sample counts out of the stats buffer so the host can
// attach cover to each finished tree (feature importance, SHAP weights).
kernel void copy_cover(
    device const float4 *stats [[buffer(0)]],
    device float        *cover [[buffer(1)]],
    constant uint       &n     [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) cover[i] = stats[i].z;
}

kernel void debug_bounds(
    device const float2 *bounds [[buffer(0)]],
    device float        *outHi  [[buffer(1)]],
    constant uint       &n      [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) outHi[i] = bounds[i].y;
}

struct ForestParams {
    uint numSamples; uint numFeatures; uint numTrees; uint nodesPerTree;
    uint dataBins; uint numClasses; uint transform;
};

// Batch inference over RAW feature values (no binning needed): walk every
// tree of the flattened forest per sample. Matches the CPU predict path's
// float semantics exactly (leaf sum accumulated first, base added last).
kernel void predict_forest(
    device const float *X          [[buffer(0)]],   // feature-major raw
    device const int   *feats      [[buffer(1)]],   // numTrees * nodesPerTree
    device const float *thresholds [[buffer(2)]],
    device const uchar *tflags     [[buffer(3)]],
    device const float *leaves     [[buffer(4)]],
    device const uint  *masks      [[buffer(5)]],   // per node 8 words (or 8 zeros)
    device const float *baseScores [[buffer(6)]],   // numClasses entries
    device float       *out        [[buffer(7)]],   // row-major i*numClasses+c
    constant ForestParams &p       [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    for (uint c = 0; c < p.numClasses; ++c)
        out[i * p.numClasses + c] = baseScores[c];
    for (uint t = 0; t < p.numTrees; ++t) {
        uint b = t * p.nodesPerTree;
        uint n = 0;
        while (feats[b + n] >= 0) {
            uint f = uint(feats[b + n]);
            float v = X[(ulong)f * p.numSamples + i];
            bool left;
            uchar fl = tflags[b + n];
            if (fl & FLAG_CATEGORICAL) {
                uint cat = p.dataBins;                       // unseen -> missing
                if (isfinite(v)) {
                    float r = rint(v);
                    if (r >= 0.0f && uint(r) < p.dataBins) cat = uint(r);
                }
                left = (masks[(ulong)(b + n) * 8u + cat / 32u] >> (cat % 32u)) & 1u;
            } else if (isnan(v)) {
                left = (fl & FLAG_DEFAULT_LEFT) != 0;
            } else {
                left = v <= thresholds[b + n];
            }
            n = 2 * n + 1 + (left ? 0 : 1);
        }
        out[i * p.numClasses + t % p.numClasses] += leaves[b + n];
    }
    if (p.transform != 0) {
        for (uint c = 0; c < p.numClasses; ++c)
            out[i * p.numClasses + c] = exp(out[i * p.numClasses + c]);
    }
}

kernel void copy_floats(
    device const float *src [[buffer(0)]],
    device float       *dst [[buffer(1)]],
    constant uint      &n   [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) dst[i] = src[i];
}

kernel void zero_buffer(
    device uint   *buf [[buffer(0)]],
    constant uint &n   [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) buf[i] = 0;
}

struct ShadowParams { uint numSamples; uint numFeatures; uint halfBits; uint seed; };

// Bijective pseudo-random permutation of [0, n): a 4-round Feistel network
// over the enclosing power-of-two domain with cycle-walking. Lets every
// thread compute its own permuted index — no sort, no stored index array.
inline uint shadow_perm(uint i, uint n, uint hb, uint seed) {
    uint mask = (1u << hb) - 1u;
    do {
        uint L = i >> hb, R = i & mask;
        for (uint r = 0; r < 4; ++r) {
            uint t = R;
            R = L ^ (wang_hash(R ^ (seed + r * 0x9E3779B9u)) & mask);
            L = t;
        }
        i = (L << hb) | R;
    } while (i >= n);
    return i;
}

// Boruta shadow features without materialising any data: copy the binned
// matrix into the first half of a double-width tiled matrix and fill the
// second half with row-permuted copies of each column (fresh permutation
// per column per round via the seed). Bin edges are permutation-invariant,
// so shadows never exist as raw values anywhere — GPU bin bytes only.
kernel void shadow_bins(
    device const uchar   *src [[buffer(0)]],   // tiled, numFeatures wide
    device uchar         *dst [[buffer(1)]],   // tiled, 2*numFeatures wide
    constant ShadowParams &p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, f = gid.y;
    if (i >= p.numSamples || f >= p.numFeatures) return;
    dst[bin_index(f, i, p.numSamples)] = src[bin_index(f, i, p.numSamples)];
    uint j = shadow_perm(i, p.numSamples, p.halfBits,
                         p.seed ^ wang_hash(f + 1u));
    dst[bin_index(p.numFeatures + f, i, p.numSamples)] =
        src[bin_index(f, j, p.numSamples)];
}

// One root-to-leaf path split, precomputed on the host (GPUTreeSHAP-style
// path decomposition: the recursive TreeSHAP sum distributes over leaves).
struct ShapElement {
    uint  feature;
    float zeroFraction;   // cover(child)/cover(parent) along the path
    float threshold;
    uint  flags;          // FLAG_* bits; bit 8 = path continues to LEFT child
    uint  nodeGlobal;     // tree*nodesPerTree + node, for catMask lookup
};
#define SHAP_CHILD_LEFT 0x100u

struct ShapParams {
    uint totalRows; uint rowCount; uint rowOffset;
    uint numPaths; uint numClasses; uint numFeatures; uint dataBins;
};

// Exact TreeSHAP, one thread per (row, leaf path). Duplicate features on a
// path are merged multiplicatively up front — EXTEND is commutative
// polynomial multiplication, so pre-merging equals the recursive
// algorithm's unwind/re-extend. Path length <= 12 (maxDepth cap), so the
// whole computation fits in registers; contributions land in the output
// via float atomics.
#define SHAP_MAX_PATH 13
kernel void gpu_treeshap(
    device const float       *X         [[buffer(0)]],   // feature-major raw
    device const ShapElement *elements  [[buffer(1)]],
    device const uint        *pathStart [[buffer(2)]],   // numPaths + 1
    device const float       *pathLeaf  [[buffer(3)]],
    device const uint        *pathClass [[buffer(4)]],
    device const uint        *masks     [[buffer(5)]],   // per node 8 words
    device atomic_float      *out       [[buffer(6)]],   // rows*K*(F+1)
    constant ShapParams      &p         [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.rowCount || gid.y >= p.numPaths) return;
    uint i = p.rowOffset + gid.x;

    uint  ufeat[SHAP_MAX_PATH];
    float uzero[SHAP_MAX_PATH];
    float uone[SHAP_MAX_PATH];
    uint U = 0;
    for (uint e = pathStart[gid.y]; e < pathStart[gid.y + 1]; ++e) {
        ShapElement el = elements[e];
        float v = X[(ulong)el.feature * p.totalRows + i];
        bool left;
        if (el.flags & FLAG_CATEGORICAL) {
            uint cat = p.dataBins;                       // unseen -> missing
            if (isfinite(v)) {
                float r = rint(v);
                if (r >= 0.0f && uint(r) < p.dataBins) cat = uint(r);
            }
            left = (masks[(ulong)el.nodeGlobal * 8u + cat / 32u] >> (cat % 32u)) & 1u;
        } else if (isnan(v)) {
            left = (el.flags & FLAG_DEFAULT_LEFT) != 0;
        } else {
            left = v <= el.threshold;
        }
        float one = (left == ((el.flags & SHAP_CHILD_LEFT) != 0)) ? 1.0f : 0.0f;
        int k = -1;
        for (uint j = 0; j < U; ++j)
            if (ufeat[j] == el.feature) { k = int(j); break; }
        if (k >= 0) { uzero[k] *= el.zeroFraction; uone[k] *= one; }
        else { ufeat[U] = el.feature; uzero[U] = el.zeroFraction; uone[U] = one; ++U; }
    }
    if (U == 0) return;

    // EXTEND: permutation-weight coefficients over the merged path, with
    // the standard dummy element (1, 1) at index 0.
    float pw[SHAP_MAX_PATH + 1];
    pw[0] = 1.0f;
    for (uint j = 1; j <= U; ++j) {
        float one = uone[j - 1], zero = uzero[j - 1];
        pw[j] = 0.0f;
        for (int q = int(j) - 1; q >= 0; --q) {
            pw[q + 1] += one * pw[q] * float(q + 1) / float(j + 1);
            pw[q]      = zero * pw[q] * float(int(j) - q) / float(j + 1);
        }
    }

    float leafV = pathLeaf[gid.y];
    ulong outBase = ((ulong)i * p.numClasses + pathClass[gid.y])
                    * (ulong)(p.numFeatures + 1);
    for (uint idx = 1; idx <= U; ++idx) {
        float one = uone[idx - 1], zero = uzero[idx - 1];
        float total = 0.0f;
        if (one != 0.0f) {
            float next = pw[U];
            for (int q = int(U) - 1; q >= 0; --q) {
                float tmp = next / (float(q + 1) * one);
                total += tmp;
                next = pw[q] - tmp * zero * float(int(U) - q);
            }
        } else if (zero != 0.0f) {
            for (int q = int(U) - 1; q >= 0; --q)
                total += pw[q] / (zero * float(int(U) - q));
        }
        float phi = total * float(U + 1) * (one - zero) * leafV;
        if (phi != 0.0f)
            atomic_fetch_add_explicit(&out[outBase + ufeat[idx - 1]], phi,
                                      memory_order_relaxed);
    }
}

struct PredictParams { uint numSamples; uint maxDepth; uint numBins; uint predOffset; };

// Assign each sample its leaf node id for the finished tree (leaf renewal
// for L1/quantile objectives reads these to compute per-leaf residual
// quantiles on the host).
kernel void assign_leaves(
    device const uchar     *bins       [[buffer(0)]],
    device const NodeSplit *splits     [[buffer(1)]],
    device const uint      *catMask    [[buffer(2)]],
    device int             *leafIdx    [[buffer(3)]],
    device const uint      *featPos    [[buffer(4)]],
    constant PredictParams &p          [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    uint n = 0;
    for (uint d = 0; d < p.maxDepth; ++d) {
        NodeSplit s = splits[n];
        if (s.feature < 0) break;
        uchar b = bin_at(bins, featPos[s.feature], i, p.numSamples);
        n = 2 * n + 1 + (goes_left(b, s, p.numBins, catMask, n) ? 0 : 1);
    }
    leafIdx[i] = int(n);
}

// Walk one finished tree (in the nodeSplits/leafValues buffers) for every
// sample of a pre-binned matrix and add the leaf value to its prediction.
// Used for per-iteration validation-set evaluation.
kernel void predict_tree_binned(
    device const uchar     *bins       [[buffer(0)]],
    device float           *preds      [[buffer(1)]],
    device const NodeSplit *splits     [[buffer(2)]],
    device const float     *leafValues [[buffer(3)]],
    device const uint      *catMask    [[buffer(4)]],
    device const uint      *featPos    [[buffer(5)]],
    constant PredictParams &p          [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.numSamples) return;
    uint n = 0;
    for (uint d = 0; d < p.maxDepth; ++d) {
        NodeSplit s = splits[n];
        if (s.feature < 0) break;
        uchar b = bin_at(bins, featPos[s.feature], i, p.numSamples);
        n = 2 * n + 1 + (goes_left(b, s, p.numBins, catMask, n) ? 0 : 1);
    }
    preds[p.predOffset + i] += leafValues[n];
}
"""
