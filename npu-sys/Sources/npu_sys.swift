import CoreML
import Foundation

// ── MLTensor FFI for Rust — all ops go to ANE/GPU/CPU via Apple's dispatch ──

final class TensorBox {
    let tensor: MLTensor
    init(_ t: MLTensor) { self.tensor = t }
}

// Thread-safe handle table
private let lock = NSLock()
private var handles: [Int32: TensorBox] = [:]
private var nextId: Int32 = 1

private func store(_ t: MLTensor) -> Int32 {
    lock.lock()
    let id = nextId; nextId += 1
    handles[id] = TensorBox(t)
    lock.unlock()
    return id
}

private func get(_ id: Int32) -> MLTensor? {
    lock.lock()
    let t = handles[id]?.tensor
    lock.unlock()
    return t
}

// ── Create / Free / Query ──

@_cdecl("npu_create_tensor")
public func npuCreate(shapePtr: UnsafePointer<Int32>, shapeDims: Int32, dataPtr: UnsafePointer<Float>, dataLen: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let data = Array(UnsafeBufferPointer(start: dataPtr, count: Int(dataLen)))
    return store(MLTensor(shape: shape, scalars: data, scalarType: Float.self))
}

// ── Float16 ──
//
// The ANE's native format is fp16; feeding it fp32 costs bandwidth and
// throughput. f16 values cross the FFI as raw UInt16 bit patterns, which is
// what Rust's half::f16 stores, so no conversion happens at the boundary.

@_cdecl("npu_create_tensor_f16")
public func npuCreateF16(shapePtr: UnsafePointer<Int32>, shapeDims: Int32, dataPtr: UnsafePointer<UInt16>, dataLen: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let data = (0..<Int(dataLen)).map { Float16(bitPattern: dataPtr[$0]) }
    return store(MLTensor(shape: shape, scalars: data, scalarType: Float16.self))
}

/// Scalar type of a live tensor: 0 = f32, 1 = f16, 2 = i32, -1 = unknown.
///
/// MLTensor tracks its own scalar type, so the Rust side queries it here rather
/// than threading a dtype through all 61 tensor construction sites.
@_cdecl("npu_get_dtype")
public func npuGetDType(id: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    if t.scalarType == Float.self { return 0 }
    if t.scalarType == Float16.self { return 1 }
    if t.scalarType == Int32.self { return 2 }
    return -1
}

/// Cast between float scalar types. `code` matches npu_get_dtype.
@_cdecl("npu_cast_float")
public func npuCastFloat(id: Int32, code: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    switch code {
    case 0: return store(t.cast(to: Float.self))
    case 1: return store(t.cast(to: Float16.self))
    default: return -1
    }
}

@_cdecl("npu_create_int_tensor")
public func npuCreateInt(shapePtr: UnsafePointer<Int32>, shapeDims: Int32, dataPtr: UnsafePointer<Int32>, dataLen: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let data = Array(UnsafeBufferPointer(start: dataPtr, count: Int(dataLen)))
    return store(MLTensor(shape: shape, scalars: data, scalarType: Int32.self))
}

@_cdecl("npu_create_bool_tensor")
public func npuCreateBool(shapePtr: UnsafePointer<Int32>, shapeDims: Int32, dataPtr: UnsafePointer<UInt8>, dataLen: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let bools = (0..<Int(dataLen)).map { dataPtr[$0] != 0 }
    // Store as Int32 (0/1) since MLTensor doesn't have bool type
    let ints = bools.map { Int32($0 ? 1 : 0) }
    return store(MLTensor(shape: shape, scalars: ints, scalarType: Int32.self))
}

@_cdecl("npu_free_tensor")
public func npuFree(id: Int32) { lock.lock(); handles.removeValue(forKey: id); lock.unlock() }

@_cdecl("npu_get_shape")
public func npuGetShape(id: Int32, outPtr: UnsafeMutablePointer<Int32>, maxDims: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    let s = t.shape
    for i in 0..<min(s.count, Int(maxDims)) { outPtr[i] = Int32(s[i]) }
    return Int32(s.count)
}

// ── Async → sync bridge ──
//
// MLTensor materialises lazily and asynchronously, but the C ABI is
// synchronous. Callers always arrive on Rust-owned threads, never on Swift's
// cooperative pool, so blocking one of them here cannot starve the executor
// running the task.
//
// This previously spawned a fresh OS thread per readback and spun a RunLoop at
// 0.1 ms until the task finished. Every comparison op and every `into_data`
// pays this cost, so it is worth keeping cheap.
private func blockingRead(_ body: @escaping @Sendable () async -> Int32) -> Int32 {
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var result: Int32 = -1
    Task.detached(priority: .userInitiated) {
        result = await body()
        sem.signal()
    }
    sem.wait()
    return result
}

@_cdecl("npu_get_data")
public func npuGetData(id: Int32, outPtr: UnsafeMutablePointer<Float>, maxLen: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    let capturedMax = Int(maxLen)
    nonisolated(unsafe) let out = outPtr
    let tensor = t
    return blockingRead {
        // MLShapedArray.scalars is ~420x slower than reading the backing
        // buffer directly: 23.9 ms vs 0.06 ms for a 512x768 tensor, which was
        // dwarfing the matmul that produced it. shapedArray(of:) returns a
        // freshly materialised dense array, so the buffer is contiguous.
        let arr = await tensor.shapedArray(of: Float.self)
        var count: Int32 = 0
        arr.withUnsafeShapedBufferPointer { buf, _, _ in
            let n = min(buf.count, capturedMax)
            out.update(from: buf.baseAddress!, count: n)
            count = Int32(n)
        }
        return count
    }
}

@_cdecl("npu_get_data_f16")
public func npuGetDataF16(id: Int32, outPtr: UnsafeMutablePointer<UInt16>, maxLen: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    let capturedMax = Int(maxLen)
    nonisolated(unsafe) let out = outPtr
    let tensor = t
    return blockingRead {
        let arr = await tensor.shapedArray(of: Float16.self)
        var count: Int32 = 0
        arr.withUnsafeShapedBufferPointer { buf, _, _ in
            let n = min(buf.count, capturedMax)
            // Float16 and UInt16 share a layout, so this stays a bulk copy.
            buf.baseAddress!.withMemoryRebound(to: UInt16.self, capacity: n) {
                out.update(from: $0, count: n)
            }
            count = Int32(n)
        }
        return count
    }
}

@_cdecl("npu_get_int_data")
public func npuGetIntData(id: Int32, outPtr: UnsafeMutablePointer<Int32>, maxLen: Int32) -> Int32 {
    guard let t = get(id) else { return -1 }
    let capturedMax = Int(maxLen)
    nonisolated(unsafe) let out = outPtr
    let tensor = t
    return blockingRead {
        let arr = await tensor.shapedArray(of: Int32.self)
        var count: Int32 = 0
        arr.withUnsafeShapedBufferPointer { buf, _, _ in
            let n = min(buf.count, capturedMax)
            out.update(from: buf.baseAddress!, count: n)
            count = Int32(n)
        }
        return count
    }
}

@_cdecl("npu_scalar_tensor")
public func npuScalar(value: Float) -> Int32 {
    store(MLTensor(shape: [], scalars: [value], scalarType: Float.self))
}

@_cdecl("npu_zeros")
public func npuZeros(shapePtr: UnsafePointer<Int32>, shapeDims: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let n = shape.reduce(1, *)
    return store(MLTensor(shape: shape, scalars: [Float](repeating: 0, count: n), scalarType: Float.self))
}

@_cdecl("npu_ones")
public func npuOnes(shapePtr: UnsafePointer<Int32>, shapeDims: Int32) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let n = shape.reduce(1, *)
    return store(MLTensor(shape: shape, scalars: [Float](repeating: 1, count: n), scalarType: Float.self))
}

@_cdecl("npu_full")
public func npuFull(shapePtr: UnsafePointer<Int32>, shapeDims: Int32, value: Float) -> Int32 {
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    let n = shape.reduce(1, *)
    return store(MLTensor(shape: shape, scalars: [Float](repeating: value, count: n), scalarType: Float.self))
}

// ── Binary arithmetic ──

@_cdecl("npu_add")
public func npuAdd(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    return store(ta + tb)
}
@_cdecl("npu_sub")
public func npuSub(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    return store(ta - tb)
}
@_cdecl("npu_mul")
public func npuMul(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    return store(ta * tb)
}
@_cdecl("npu_div")
public func npuDiv(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    return store(ta / tb)
}

// ── Scalar arithmetic ──

@_cdecl("npu_add_scalar")
public func npuAddScalar(a: Int32, s: Float) -> Int32 {
    guard let ta = get(a) else { return -1 }
    return store(ta + s)
}
@_cdecl("npu_sub_scalar")
public func npuSubScalar(a: Int32, s: Float) -> Int32 {
    guard let ta = get(a) else { return -1 }
    return store(ta - s)
}
@_cdecl("npu_mul_scalar")
public func npuMulScalar(a: Int32, s: Float) -> Int32 {
    guard let ta = get(a) else { return -1 }
    return store(ta * s)
}
@_cdecl("npu_div_scalar")
public func npuDivScalar(a: Int32, s: Float) -> Int32 {
    guard let ta = get(a) else { return -1 }
    return store(ta / s)
}
@_cdecl("npu_neg")
public func npuNeg(a: Int32) -> Int32 {
    guard let ta = get(a) else { return -1 }
    return store(-ta)
}

// ── Matmul ──

@_cdecl("npu_matmul")
public func npuMatmul(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    return store(ta.matmul(tb))
}

// ── Unary math ──

@_cdecl("npu_exp")
public func npuExp(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.exp())
}
@_cdecl("npu_log")
public func npuLog(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.log())
}
@_cdecl("npu_sqrt")
public func npuSqrt(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.squareRoot())
}
@_cdecl("npu_abs")
public func npuAbs(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    // MLTensor abs: max(x, -x)
    return store((t * t).squareRoot())
}
@_cdecl("npu_tanh")
public func npuTanh(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.tanh())
}
@_cdecl("npu_sin")
public func npuSin(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.sin())
}
@_cdecl("npu_cos")
public func npuCos(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.cos())
}
@_cdecl("npu_floor")
public func npuFloor(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.floor())
}
@_cdecl("npu_ceil")
public func npuCeil(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.ceil())
}
@_cdecl("npu_round")
public func npuRound(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.floor() + Float(0.5))
}

// ── Power ──

@_cdecl("npu_pow")
public func npuPow(x: Int32, y: Int32) -> Int32 {
    guard let tx = get(x), let ty = get(y) else { return -1 }
    return store(tx.pow(ty))
}
@_cdecl("npu_pow_scalar")
public func npuPowScalar(x: Int32, p: Float) -> Int32 {
    guard let tx = get(x) else { return -1 }
    return store(tx.pow(p))
}

// ── Clamp ──

@_cdecl("npu_clamp_min")
public func npuClampMin(x: Int32, minVal: Float) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.clamped(to: minVal...))
}
@_cdecl("npu_clamp_max")
public func npuClampMax(x: Int32, maxVal: Float) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.clamped(to: ...maxVal))
}
@_cdecl("npu_clamp")
public func npuClamp(x: Int32, minVal: Float, maxVal: Float) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.clamped(to: minVal...maxVal))
}

// ── Reduction ──

@_cdecl("npu_sum")
public func npuSum(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.sum())
}
@_cdecl("npu_sum_dim")
public func npuSumDim(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.sum(alongAxes: Int(dim)).expandingShape(at: Int(dim)))
}
@_cdecl("npu_mean")
public func npuMean(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    // keepdim: expand shape back after reduce
    return store(t.mean(alongAxes: Int(dim)).expandingShape(at: Int(dim)))
}
@_cdecl("npu_mean_all")
public func npuMeanAll(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.mean())
}
@_cdecl("npu_max")
public func npuMax(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.max())
}
@_cdecl("npu_max_dim")
public func npuMaxDim(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.max(alongAxes: Int(dim)).expandingShape(at: Int(dim)))
}
@_cdecl("npu_min")
public func npuMin(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.min())
}
@_cdecl("npu_min_dim")
public func npuMinDim(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.min(alongAxes: Int(dim)).expandingShape(at: Int(dim)))
}
@_cdecl("npu_argmax")
public func npuArgmax(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.argmax(alongAxis: Int(dim)))
}
@_cdecl("npu_argmin")
public func npuArgmin(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.argmin(alongAxis: Int(dim)))
}

// ── Softmax ──

@_cdecl("npu_softmax")
public func npuSoftmax(x: Int32, dim: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.softmax(alongAxis: Int(dim)))
}

// ── Shape ops ──

@_cdecl("npu_reshape")
public func npuReshape(x: Int32, shapePtr: UnsafePointer<Int32>, shapeDims: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    return store(t.reshaped(to: shape))
}

@_cdecl("npu_transpose")
public func npuTranspose(x: Int32, dim0: Int32, dim1: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let ndim = t.shape.count
    var perm = Array(0..<ndim)
    var d0 = Int(dim0); if d0 < 0 { d0 += ndim }
    var d1 = Int(dim1); if d1 < 0 { d1 += ndim }
    perm[d0] = d1; perm[d1] = d0
    return store(t.transposed(permutation: perm))
}

@_cdecl("npu_permute")
public func npuPermute(x: Int32, permPtr: UnsafePointer<Int32>, permLen: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let perm = (0..<Int(permLen)).map { Int(permPtr[$0]) }
    return store(t.transposed(permutation: perm))
}

@_cdecl("npu_narrow")
public func npuNarrow(x: Int32, dim: Int32, start: Int32, length: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let s = Int(start), l = Int(length)
    if dim == -1 || dim == 1 {
        return store(t[0..., s..<(s+l)])
    } else if dim == 0 {
        return store(t[s..<(s+l)])
    }
    return -1
}

@_cdecl("npu_cat")
public func npuCat(idsPtr: UnsafePointer<Int32>, count: Int32, dim: Int32) -> Int32 {
    var tensors: [MLTensor] = []
    for i in 0..<Int(count) {
        guard let t = get(idsPtr[i]) else { return -1 }
        tensors.append(t)
    }
    return store(MLTensor(concatenating: tensors, alongAxis: Int(dim)))
}

@_cdecl("npu_expand")
public func npuExpand(x: Int32, shapePtr: UnsafePointer<Int32>, shapeDims: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let shape = (0..<Int(shapeDims)).map { Int(shapePtr[$0]) }
    // broadcast by multiplying with ones of target shape
    let n = shape.reduce(1, *)
    let ones = MLTensor(shape: shape, scalars: [Float](repeating: 1, count: n), scalarType: Float.self)
    return store(t * ones)
}

// ── Indexing ──

@_cdecl("npu_index_select")
public func npuIndexSelect(x: Int32, indicesPtr: UnsafePointer<Int32>, indicesLen: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    let indices = Array(UnsafeBufferPointer(start: indicesPtr, count: Int(indicesLen)))
    let idxTensor = MLTensor(shape: [Int(indicesLen)], scalars: indices, scalarType: Int32.self)
    return store(t.gathering(atIndices: idxTensor, alongAxis: 0))
}

@_cdecl("npu_gather")
public func npuGather(x: Int32, dim: Int32, indices: Int32) -> Int32 {
    guard let t = get(x), let idx = get(indices) else { return -1 }
    return store(t.gathering(atIndices: idx, alongAxis: Int(dim)))
}

// ── Comparison (return Int32 tensor: 1=true, 0=false) ──

@_cdecl("npu_equal")
public func npuEqual(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    let zeros = MLTensor(shape: ta.shape, scalars: [Float](repeating: 0, count: ta.shape.reduce(1, *)), scalarType: Float.self)
    return store(zeros.replacing(with: Float(1), where: ta .== tb))
}

@_cdecl("npu_greater")
public func npuGreater(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    let zeros = MLTensor(shape: ta.shape, scalars: [Float](repeating: 0, count: ta.shape.reduce(1, *)), scalarType: Float.self)
    return store(zeros.replacing(with: Float(1), where: ta .> tb))
}

@_cdecl("npu_less")
public func npuLess(a: Int32, b: Int32) -> Int32 {
    guard let ta = get(a), let tb = get(b) else { return -1 }
    let zeros = MLTensor(shape: ta.shape, scalars: [Float](repeating: 0, count: ta.shape.reduce(1, *)), scalarType: Float.self)
    return store(zeros.replacing(with: Float(1), where: ta .< tb))
}

// ── Mask ──

@_cdecl("npu_mask_fill")
public func npuMaskFill(x: Int32, mask: Int32, value: Float) -> Int32 {
    guard let t = get(x), let m = get(mask) else { return -1 }
    let cond = m .> Float(0.5)
    return store(t.replacing(with: value, where: cond))
}

@_cdecl("npu_mask_where")
public func npuMaskWhere(x: Int32, mask: Int32, source: Int32) -> Int32 {
    guard let t = get(x), let m = get(mask), let s = get(source) else { return -1 }
    let cond = m .> Float(0.5)
    return store(t.replacing(with: s, where: cond))
}

// ── Slice (multi-range) ──

@_cdecl("npu_slice")
public func npuSlice(x: Int32, rangesPtr: UnsafePointer<Int32>, numRanges: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    // ranges: [start0, end0, start1, end1, ...]
    let n = Int(numRanges)
    // For 2D: t[s0..<e0, s1..<e1]
    if n == 1 {
        let s = Int(rangesPtr[0]), e = Int(rangesPtr[1])
        return store(t[s..<e])
    } else if n == 2 {
        let s0 = Int(rangesPtr[0]), e0 = Int(rangesPtr[1])
        let s1 = Int(rangesPtr[2]), e1 = Int(rangesPtr[3])
        return store(t[s0..<e0, s1..<e1])
    } else if n == 3 {
        let s0 = Int(rangesPtr[0]), e0 = Int(rangesPtr[1])
        let s1 = Int(rangesPtr[2]), e1 = Int(rangesPtr[3])
        let s2 = Int(rangesPtr[4]), e2 = Int(rangesPtr[5])
        return store(t[s0..<e0, s1..<e1, s2..<e2])
    }
    return -1
}

// ── Copy (clone handle) ──

@_cdecl("npu_clone")
public func npuClone(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    // MLTensor is value-type under the hood, storing creates a new reference
    return store(t)
}

// ── Cast ──

@_cdecl("npu_cast_to_int")
public func npuCastToInt(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.cast(to: Int32.self))
}

@_cdecl("npu_cast_to_float")
public func npuCastToFloat(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    return store(t.cast(to: Float.self))
}

// ── Erf (using Horner approximation) ──

@_cdecl("npu_erf")
public func npuErf(x: Int32) -> Int32 {
    guard let t = get(x) else { return -1 }
    // Abramowitz & Stegun approximation: erf(x) = sign(x) * (1 - y)
    let a1: Float = 0.254829592
    let a2: Float = -0.284496736
    let a3: Float = 1.421413741
    let a4: Float = -1.453152027
    let a5: Float = 1.061405429
    let p: Float = 0.3275911
    // sign: +1 where >= 0, -1 where < 0
    let ones = t * Float(0) + Float(1)  // all ones with same shape
    let sign = ones.replacing(with: Float(-1), where: t .< Float(0))
    // abs via sqrt(x*x)
    let absX = (t * t).squareRoot()
    let tt = Float(1) / (Float(1) + p * absX)
    let y = Float(1) - (((((a5 * tt + a4) * tt) + a3) * tt + a2) * tt + a1) * tt * (-absX * absX).exp()
    return store(sign * y)
}

// ── Compiled Core ML programs (graph mode) ──
//
// Graph mode records burn ops in Rust, writes them as an fp16 ML Program and
// runs the compiled model here. Compiled `.mlmodelc` directories live in a
// persistent cache so the Neural Engine compile (seconds for a full model) is
// paid once per machine, not once per process.

final class ModelBox: @unchecked Sendable {
    let model: MLModel
    let inputs: Int
    init(_ m: MLModel, _ n: Int) { self.model = m; self.inputs = n }
}

private let modelLock = NSLock()
private var models: [Int32: ModelBox] = [:]
private var nextModelId: Int32 = 1

private func computeUnits(_ code: Int32) -> MLComputeUnits {
    switch code {
    case 0: return .cpuOnly
    case 1: return .cpuAndGPU
    case 2: return .cpuAndNeuralEngine
    default: return .all
    }
}

/// Load a compiled model, compiling `pkgPath` into `compiledPath` first when
/// the compiled directory does not exist yet. Returns a model id, or -1.
///
/// `placement` receives the number of ops MLComputePlan assigns to the CPU,
/// GPU and Neural Engine (three Int32s), or -1s when no plan is available.
@_cdecl("npu_model_load")
public func npuModelLoad(
    pkgPath: UnsafePointer<CChar>, compiledPath: UnsafePointer<CChar>,
    units: Int32, numInputs: Int32, wantPlan: Int32,
    placement: UnsafeMutablePointer<Int32>
) -> Int32 {
    let pkg = URL(fileURLWithPath: String(cString: pkgPath))
    let dst = URL(fileURLWithPath: String(cString: compiledPath))
    let n = Int(numInputs)
    let plan = wantPlan != 0
    nonisolated(unsafe) let out = placement
    out[0] = -1; out[1] = -1; out[2] = -1
    return blockingRead {
        do {
            let fm = FileManager.default
            if !fm.fileExists(atPath: dst.path) {
                let tmp = try await MLModel.compileModel(at: pkg)
                try? fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                do {
                    try fm.moveItem(at: tmp, to: dst)
                } catch {
                    // Another process may have won the race; use its copy.
                    try? fm.removeItem(at: tmp)
                    if !fm.fileExists(atPath: dst.path) { throw error }
                }
            }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = computeUnits(units)
            if plan {
                if let p = try? await MLComputePlan.load(contentsOf: dst, configuration: cfg),
                   case .program(let prog) = p.modelStructure,
                   let main = prog.functions["main"] {
                    var c: Int32 = 0, g: Int32 = 0, a: Int32 = 0
                    for op in main.block.operations {
                        guard let u = p.deviceUsage(for: op) else { continue }
                        switch u.preferred {
                        case .neuralEngine: a += 1
                        case .gpu: g += 1
                        default: c += 1
                        }
                    }
                    out[0] = c; out[1] = g; out[2] = a
                }
            }
            let m = try await MLModel.load(contentsOf: dst, configuration: cfg)
            return modelLock.withLock {
                let id = nextModelId; nextModelId += 1
                models[id] = ModelBox(m, n)
                return id
            }
        } catch {
            return -1
        }
    }
}

@_cdecl("npu_model_free")
public func npuModelFree(id: Int32) {
    modelLock.lock()
    models.removeValue(forKey: id)
    modelLock.unlock()
}

/// Run a loaded model. Inputs are bound as `x0..xN` (cast to fp16), the
/// single output `y` is returned as a new tensor handle, cast to f32 when
/// `outF32` is non-zero. Returns -1 on failure.
@_cdecl("npu_model_predict")
public func npuModelPredict(
    id: Int32, inputIds: UnsafePointer<Int32>, numInputs: Int32, outF32: Int32
) -> Int32 {
    modelLock.lock()
    let box = models[id]
    modelLock.unlock()
    guard let box = box, Int(numInputs) == box.inputs else { return -1 }
    var feed: [String: MLTensor] = [:]
    for i in 0..<Int(numInputs) {
        guard let t = get(inputIds[i]) else { return -1 }
        feed["x\(i)"] = t.scalarType == Float16.self ? t : t.cast(to: Float16.self)
    }
    let inputs = feed
    let wantF32 = outF32 != 0
    return blockingRead {
        do {
            let out = try await box.model.prediction(from: inputs)
            guard let y = out["y"] else { return -1 }
            return store(wantF32 ? y.cast(to: Float.self) : y)
        } catch {
            return -1
        }
    }
}
