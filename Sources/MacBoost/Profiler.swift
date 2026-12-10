import Foundation
import Metal

/// Opt-in per-kernel GPU timing, enabled by `MACBOOST_PROFILE=<path>`.
///
/// Apple GPUs take timestamps only at encoder boundaries (stage-boundary
/// sampling), so in profile mode every dispatch gets its own encoder with a
/// start and end sample. That adds encoder overhead to the fit's wall time,
/// but each kernel's time is still measured by the GPU itself. Each fit
/// appends one JSON line to `path`. With the variable unset nothing changes.
final class KernelProfiler {
    let path: String
    private let device: MTLDevice
    // Metal caps one sample buffer at 32 KB (4096 timestamps), so use a
    // pool: global sample index i lives in buffer i / perBuffer.
    private let sampleBuffers: [MTLCounterSampleBuffer]
    private let perBuffer = 4096
    private var capacity: Int { perBuffer * sampleBuffers.count }
    private var next = 0
    private let lock = NSLock()
    private var records: [ObjectIdentifier: [(name: String, index: Int)]] = [:]
    private var totals: [String: (ticks: UInt64, count: Int)] = [:]
    private var dropped = 0
    private var gpu0: MTLTimestamp = 0
    private var wall0: UInt64 = 0

    init?(device: MTLDevice, path: String) {
        guard device.supportsCounterSampling(.atStageBoundary),
              let set = device.counterSets?.first(where: {
                  $0.name == MTLCommonCounterSet.timestamp.rawValue })
        else {
            FileHandle.standardError.write("[MacBoost] MACBOOST_PROFILE: GPU has no stage-boundary timestamps\n".data(using: .utf8)!)
            return nil
        }
        let d = MTLCounterSampleBufferDescriptor()
        d.counterSet = set
        d.storageMode = .shared
        d.sampleCount = 4096
        var bufs: [MTLCounterSampleBuffer] = []
        do {
            for _ in 0..<16 { bufs.append(try device.makeCounterSampleBuffer(descriptor: d)) }
        } catch {
            FileHandle.standardError.write("[MacBoost] MACBOOST_PROFILE: \(error)\n".data(using: .utf8)!)
            return nil
        }
        self.device = device
        self.path = path
        self.sampleBuffers = bufs
    }

    private func attachment(_ idx: Int) -> (MTLCounterSampleBuffer, Int) {
        (sampleBuffers[idx / perBuffer], idx % perBuffer)
    }

    static func fromEnvironment(device: MTLDevice) -> KernelProfiler? {
        guard let path = ProcessInfo.processInfo.environment["MACBOOST_PROFILE"],
              !path.isEmpty else { return nil }
        return KernelProfiler(device: device, path: path)
    }

    /// Start a measurement window (call at the start of a fit).
    func reset() {
        lock.lock(); defer { lock.unlock() }
        totals = [:]
        dropped = 0
        gpu0 = device.sampleTimestamps().gpu
        wall0 = DispatchTime.now().uptimeNanoseconds
    }

    /// Reserve a start/end sample pair for one encoder in `cb` and register
    /// a completion handler (once per command buffer) that resolves them.
    private func reserve(_ cb: MTLCommandBuffer, _ name: String) -> Int {
        lock.lock(); defer { lock.unlock() }
        let idx = next
        next = (next + 2) % capacity
        let id = ObjectIdentifier(cb)
        if records[id] == nil {
            records[id] = []
            cb.addCompletedHandler { [weak self] _ in self?.resolve(id) }
        }
        records[id]!.append((name, idx))
        return idx
    }

    private func resolve(_ id: ObjectIdentifier) {
        lock.lock(); defer { lock.unlock() }
        guard let recs = records.removeValue(forKey: id) else { return }
        for r in recs {
            let (sb, local) = attachment(r.index)
            guard let data = try? sb.resolveCounterRange(local..<(local + 2)),
                  data.count >= 16 else { dropped += 1; continue }
            let (t0, t1) = data.withUnsafeBytes {
                ($0.load(fromByteOffset: 0, as: UInt64.self),
                 $0.load(fromByteOffset: 8, as: UInt64.self))
            }
            if t0 == 0 || t1 < t0 || t1 == MTLCounterErrorValue { dropped += 1; continue }
            let prev = totals[r.name] ?? (0, 0)
            totals[r.name] = (prev.ticks + (t1 - t0), prev.count + 1)
        }
    }

    func computeEncoder(_ cb: MTLCommandBuffer, _ name: String) -> MTLComputeCommandEncoder {
        let idx = reserve(cb, name)
        let pd = MTLComputePassDescriptor()
        let (sb, local) = attachment(idx)
        pd.sampleBufferAttachments[0].sampleBuffer = sb
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = local
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = local + 1
        return cb.makeComputeCommandEncoder(descriptor: pd)!
    }

    func blitEncoder(_ cb: MTLCommandBuffer, _ name: String) -> MTLBlitCommandEncoder {
        let idx = reserve(cb, name)
        let pd = MTLBlitPassDescriptor()
        let (sb, local) = attachment(idx)
        pd.sampleBufferAttachments[0].sampleBuffer = sb
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = local
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = local + 1
        return cb.makeBlitCommandEncoder(descriptor: pd)!
    }

    /// Append this fit's per-kernel totals as one JSON line.
    func write(extra: [String: Any]) {
        // Completion handlers can run just after waitUntilCompleted returns.
        for _ in 0..<200 {
            lock.lock(); let pending = records.count; lock.unlock()
            if pending == 0 { break }
            usleep(1000)
        }
        lock.lock(); defer { lock.unlock() }
        let gpu1 = device.sampleTimestamps().gpu
        let wall1 = DispatchTime.now().uptimeNanoseconds
        // GPU ticks -> ns, calibrated against the host clock over the fit.
        let nsPerTick = gpu1 > gpu0 ? Double(wall1 - wall0) / Double(gpu1 - gpu0) : 1.0
        var kernels: [String: Any] = [:]
        for (name, t) in totals {
            kernels[name] = ["ms": Double(t.ticks) * nsPerTick / 1e6, "count": t.count]
        }
        var obj = extra
        obj["kernels"] = kernels
        obj["ns_per_tick"] = nsPerTick
        obj["dropped_samples"] = dropped
        obj["pending_command_buffers"] = records.count
        guard let json = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
              let line = String(data: json, encoding: .utf8) else { return }
        if let h = FileHandle(forWritingAtPath: path) {
            h.seekToEndOfFile()
            h.write((line + "\n").data(using: .utf8)!)
            h.closeFile()
        } else {
            try? (line + "\n").write(toFile: path, atomically: false, encoding: .utf8)
        }
    }
}
