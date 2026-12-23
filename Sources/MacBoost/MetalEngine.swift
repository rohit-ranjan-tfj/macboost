import Foundation
import Metal

public enum MacBoostError: Error, CustomStringConvertible {
    case noGPU
    case shaderCompile(String)
    case internalError(String)
    case invalidInput(String)
    case categoricalOutOfRange(feature: Int, value: Float, maxCategories: Int)
    /// The GPU did not complete a piece of work (e.g. out of memory).
    case gpu(String)

    public var description: String {
        switch self {
        case .noGPU: return "No Metal GPU available"
        case .shaderCompile(let m): return "Shader compilation failed: \(m)"
        case .internalError(let m): return "Internal error: \(m)"
        case .invalidInput(let m): return "Invalid input: \(m)"
        case .categoricalOutOfRange(let f, let v, let maxC):
            return "Categorical feature \(f) has value \(v); expected integer ids in 0..<\(maxC) or NaN"
        case .gpu(let m): return "GPU error: \(m)"
        }
    }
}

/// Owns the Metal device, command queue and compiled compute pipelines.
/// All buffers use .storageModeShared: on Apple silicon the CPU and GPU see
/// the same physical memory, so host-side orchestration reads GPU results
/// with zero copies.
final class MetalEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    private var pipelines: [String: MTLComputePipelineState] = [:]
    /// Non-nil when MACBOOST_PROFILE is set: per-kernel GPU timing.
    let profiler: KernelProfiler?

    static let kernelNames = [
        "bin_data", "bin_codes", "gather_rows", "take_columns", "compute_gradients", "compute_gradients_multiclass", "rank_order", "rank_chunk_sort", "rank_from_chunks", "rank_map_prefix", "rank_lambdas", "rank_group_factor", "rank_apply", "quantize_gradients", "iota",
        "check_exact_bins", "build_histograms", "build_histograms_precise", "build_histograms4",
        "build_histograms4_precise", "build_histograms_mixed", "build_histograms_mixed_precise",
        "finalize_histograms", "compact_bins", "compact_bins4", "compact_bins_mixed", "subtract_histograms", "find_splits", "find_splits_simd",
        "init_tree", "decide_splits", "final_leaves", "find_splits_cat",
        "route_samples", "predict_tree_binned", "predict_forest", "gpu_treeshap", "copy_cover", "assign_leaves", "debug_bounds",
        "goss_grad_hist", "goss_threshold", "goss_select", "goss_finalize",
        "shadow_bins", "zero_buffer", "copy_floats",
        "partition_count", "partition_scan", "partition_scatter", "subtract_slot",
        "copy_region", "leaf_reset", "leaf_init", "leaf_pick_apply", "leaf_step",
    ]

    init() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else { throw MacBoostError.noGPU }
        device = dev
        guard let q = dev.makeCommandQueue() else {
            throw MacBoostError.internalError("makeCommandQueue failed")
        }
        queue = q
        profiler = KernelProfiler.fromEnvironment(device: dev)

        let opts = MTLCompileOptions()
        opts.mathMode = .fast
        // Pin the MSL version: the default follows the host executable's SDK,
        // and SDK-11 hosts (conda-forge Python) default to 2.3, before atomic_float.
        opts.languageVersion = .version3_0
        let lib: MTLLibrary
        do {
            lib = try device.makeLibrary(source: mslSource, options: opts)
        } catch {
            throw MacBoostError.shaderCompile("\(error)")
        }
        for name in Self.kernelNames {
            guard let fn = lib.makeFunction(name: name) else {
                throw MacBoostError.shaderCompile("missing kernel \(name)")
            }
            pipelines[name] = try device.makeComputePipelineState(function: fn)
        }
    }

    func pipeline(_ name: String) -> MTLComputePipelineState { pipelines[name]! }

    /// Commit `cb` and wait for it; throws if the GPU did not complete it.
    func run(_ cb: MTLCommandBuffer) throws {
        cb.commit()
        try wait(cb)
    }

    /// Wait for a committed command buffer and throw if the GPU did not
    /// complete it. A failed command buffer leaves its outputs unwritten, so
    /// nothing may be built from them: binning that ran out of memory once
    /// left every row in bin 0, and the fit returned trees without a split.
    /// Call it with no compute encoder open: a throw past an open encoder
    /// releases it without endEncoding, which aborts the process.
    func wait(_ cb: MTLCommandBuffer) throws {
        cb.waitUntilCompleted()
        guard cb.status == .error else { return }
        let err = cb.error as NSError?
        var what = err?.localizedDescription ?? "a command buffer failed"
        if let err, err.domain == MTLCommandBufferErrorDomain,
           err.code == MTLCommandBufferError.outOfMemory.rawValue {
            what += String(format: " (the buffers one step uses must fit together in the GPU's "
                           + "working set, %.1f GB on this device)",
                           Double(device.recommendedMaxWorkingSetSize) / 1e9)
        }
        throw MacBoostError.gpu(what)
    }

    /// Throws when `bytes` is more than one buffer of this device can hold
    /// (makeBuffer would return nil).
    func checkBufferLength(_ bytes: Int, _ what: String) throws {
        guard bytes > device.maxBufferLength else { return }
        throw MacBoostError.gpu(String(format: "%@ needs %.2f GB in one buffer; this device allows %.2f GB",
                                       what, Double(bytes) / 1e9, Double(device.maxBufferLength) / 1e9))
    }

    func makeBuffer(length: Int) -> MTLBuffer {
        device.makeBuffer(length: max(length, 16), options: .storageModeShared)!
    }

    /// A zero-filled buffer of `length` bytes whose first `sharedBytes` (whole
    /// pages) are `source`'s own memory pages, mapped a second time: nothing
    /// is copied, and the pages live as long as either buffer does. Returns
    /// the bytes actually shared: 0 when the mapping could not be made (or
    /// MACBOOST_SHARE_PAGES=0), and the caller copies instead.
    func makeBuffer(sharing source: MTLBuffer, sharedBytes: Int, length: Int) -> (MTLBuffer, Int) {
        let page = Int(getpagesize())
        let total = (max(length, 16) + page - 1) / page * page
        guard sharedBytes > 0, sharedBytes % page == 0, sharedBytes <= source.length,
              ProcessInfo.processInfo.environment["MACBOOST_SHARE_PAGES"] != "0",
              let p = mmap(nil, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
              p != MAP_FAILED else {
            return (makeBuffer(length: length), 0)
        }
        var target = mach_vm_address_t(UInt(bitPattern: p))
        var cur = vm_prot_t(0), most = vm_prot_t(0)
        let kr = mach_vm_remap(mach_task_self_, &target, mach_vm_size_t(sharedBytes), 0,
                               VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self_,
                               mach_vm_address_t(UInt(bitPattern: source.contents())), 0,
                               &cur, &most, VM_INHERIT_NONE)
        if kr == KERN_SUCCESS,
           let b = device.makeBuffer(bytesNoCopy: p, length: total, options: .storageModeShared,
                                     deallocator: { q, n in munmap(q, n) }) {
            return (b, sharedBytes)
        }
        munmap(p, total)
        return (makeBuffer(length: length), 0)
    }

    func makeBuffer(bytes: UnsafeRawPointer, length: Int) -> MTLBuffer {
        device.makeBuffer(bytes: bytes, length: max(length, 16),
                          options: .storageModeShared)!
    }

    func makeBuffer<T>(_ array: [T]) -> MTLBuffer {
        array.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count,
                              options: .storageModeShared)!
        }
    }

    /// Encode one compute dispatch. `params` is passed via setBytes at the
    /// buffer index right after the last buffer.
    func dispatch<P>(_ cb: MTLCommandBuffer, _ name: String,
                     buffers: [MTLBuffer], params: P,
                     grid: MTLSize, threadgroup: MTLSize,
                     threadgroupGrid: Bool = false, offsets: [Int]? = nil) {
        let enc = computeEncoder(cb, name)
        enc.setComputePipelineState(pipeline(name))
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: offsets?[i] ?? 0, index: i) }
        var p = params
        enc.setBytes(&p, length: MemoryLayout<P>.stride, index: buffers.count)
        if threadgroupGrid {
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: threadgroup)
        } else {
            enc.dispatchThreads(grid, threadsPerThreadgroup: threadgroup)
        }
        enc.endEncoding()
    }

    /// Compute dispatch whose threadgroup count the GPU wrote earlier in the
    /// same command buffer (MTLDispatchThreadgroupsIndirectArguments).
    func dispatchIndirect<P>(_ cb: MTLCommandBuffer, _ name: String,
                             buffers: [MTLBuffer], params: P,
                             indirect: MTLBuffer, threadgroup: MTLSize,
                             offsets: [Int]? = nil) {
        let enc = computeEncoder(cb, name)
        enc.setComputePipelineState(pipeline(name))
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: offsets?[i] ?? 0, index: i) }
        var p = params
        enc.setBytes(&p, length: MemoryLayout<P>.stride, index: buffers.count)
        enc.dispatchThreadgroups(indirectBuffer: indirect, indirectBufferOffset: 0,
                                 threadsPerThreadgroup: threadgroup)
        enc.endEncoding()
    }

    /// Begin a shared compute encoder: consecutive dispatches reuse one
    /// encoder with a memory barrier between them instead of paying an
    /// encoder open/close per dispatch (which dominates small-data
    /// training). Indirect dispatch arguments must be written in an
    /// EARLIER encoder than the one consuming them — group accordingly.
    func beginCompute(_ cb: MTLCommandBuffer) -> ComputeEncoding {
        ComputeEncoding(engine: self, cb: cb)
    }

    func computeEncoder(_ cb: MTLCommandBuffer, _ name: String) -> MTLComputeCommandEncoder {
        profiler?.computeEncoder(cb, name) ?? cb.makeComputeCommandEncoder()!
    }

    func fillZero(_ cb: MTLCommandBuffer, _ buffer: MTLBuffer, length: Int) {
        let blit = profiler?.blitEncoder(cb, "blit_fill") ?? cb.makeBlitCommandEncoder()!
        blit.fill(buffer: buffer, range: 0..<length, value: 0)
        blit.endEncoding()
    }

    func copyBuffer(_ cb: MTLCommandBuffer, from src: MTLBuffer, srcOffset: Int,
                    to dst: MTLBuffer, dstOffset: Int, length: Int) {
        let blit = profiler?.blitEncoder(cb, "blit_copy") ?? cb.makeBlitCommandEncoder()!
        blit.copy(from: src, sourceOffset: srcOffset, to: dst,
                  destinationOffset: dstOffset, size: length)
        blit.endEncoding()
    }
}

/// One live compute encoder shared across a dependent chain of dispatches.
/// A buffer-scope memory barrier is inserted before every dispatch after
/// the first, so sequential semantics match the one-encoder-per-dispatch
/// encoding this replaces. In profile mode each dispatch gets its own
/// (timestamped) encoder instead.
final class ComputeEncoding {
    private let engine: MetalEngine
    private let cb: MTLCommandBuffer
    private var enc: MTLComputeCommandEncoder!
    private var first = true

    init(engine: MetalEngine, cb: MTLCommandBuffer) {
        self.engine = engine
        self.cb = cb
        if engine.profiler == nil { enc = cb.makeComputeCommandEncoder()! }
    }

    private func prepare(_ name: String, _ buffers: [MTLBuffer]) {
        if let profiler = engine.profiler {
            enc?.endEncoding()
            enc = profiler.computeEncoder(cb, name)
        } else if !first {
            enc.memoryBarrier(scope: .buffers)
        }
        first = false
        enc.setComputePipelineState(engine.pipeline(name))
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    }

    func dispatch<P>(_ name: String, buffers: [MTLBuffer], params: P,
                     grid: MTLSize, threadgroup: MTLSize,
                     threadgroupGrid: Bool = false, offsets: [Int]? = nil) {
        prepare(name, buffers)
        if let offsets {
            for (i, o) in offsets.enumerated() where o != 0 {
                enc.setBufferOffset(o, index: i)
            }
        }
        var p = params
        enc.setBytes(&p, length: MemoryLayout<P>.stride, index: buffers.count)
        if threadgroupGrid {
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: threadgroup)
        } else {
            enc.dispatchThreads(grid, threadsPerThreadgroup: threadgroup)
        }
    }

    func dispatchIndirect<P>(_ name: String, buffers: [MTLBuffer], params: P,
                             indirect: MTLBuffer, threadgroup: MTLSize) {
        prepare(name, buffers)
        var p = params
        enc.setBytes(&p, length: MemoryLayout<P>.stride, index: buffers.count)
        enc.dispatchThreadgroups(indirectBuffer: indirect, indirectBufferOffset: 0,
                                 threadsPerThreadgroup: threadgroup)
    }

    /// Zero `length` bytes (must be a multiple of 4) via a compute kernel,
    /// so zeroing joins the shared encoder instead of forcing a blit break.
    func zero(_ buffer: MTLBuffer, length: Int) {
        dispatch("zero_buffer", buffers: [buffer], params: UInt32(length / 4),
                 grid: MTLSize(width: length / 4, height: 1, depth: 1),
                 threadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func end() {
        if engine.profiler != nil {
            enc?.endEncoding()
            enc = nil
        } else {
            enc.endEncoding()
        }
    }
}
