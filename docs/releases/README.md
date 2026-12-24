# Release notes

[Documentation index](../README.md)

- [v0.9.5](v0.9.5.md) — wrong integer divisions, empty copies, and the two
  dynamic-parallelism samples
- [v0.9.4](v0.9.4.md) — fixes for kernels that returned wrong data without an
  error, a differential fuzzer, and faster lowering of large kernels
- [v0.9.3](v0.9.3.md) — AMReX 25.09 CUB look-back scan, operators/iterators,
  and 4-argument `cudaMallocAsync` pool overload
- [v0.9.2](v0.9.2.md) — cross-stream concurrency in device-address mode, bounded
  stack-loop proofs, lower launch overhead, and outlined bit-op MSL helpers
- [v0.9.1](v0.9.1.md) — installed `cumetalc` finds its own headers (Homebrew fix)
- [v0.9.0](v0.9.0.md) — Cuport-Matrix conformance fixes, shared memory past 32 KB,
  `cudaErrorAssert`, silent wrong answers fixed in runtime, driver and compiler
- [v0.8.0](v0.8.0.md) — wide48 hypot, faster exact division, FP64 independent of
  float math flags, and native builds with several kernel units
- [v0.7.1](v0.7.1.md) — GPU-timed CUDA events, a grid-sync fence, system
  atomics and `roundf` on both backends, and nvcc options from real CMake builds
- [v0.7.0](v0.7.0.md) — cumetal-ir default everywhere, tensor cores from raw
  PTX, warp hardware reductions, single-pass driver, and CuPy/LAMMPS workloads
- [v0.6.0](v0.6.0.md) — typed PTX import stack, AMReX and PhysX PBD on the Apple GPU,
  smaller generated source for bit-heavy kernels, and five silent wrong answers fixed
- [v0.5.0](v0.5.0.md) — NVIDIA Warp's CUDA sources compile end to end, an
  NVRTC surface, dynamic driver resolution, and three silent miscompilations
  fixed
- [v0.4.0](v0.4.0.md) — source-first compiler closure, runtime and library
  robustness, AIR tooling, and strict negative-path validation
- [v0.3.0](v0.3.0.md) — CUDA-samples closure, virtual FP64 integration,
  compiler/runtime hardening, and modular documentation
- [v0.2.1](https://github.com/Lulzx/cuda-metal/releases/tag/v0.2.1)
- [v0.2.0](https://github.com/Lulzx/cuda-metal/releases/tag/v0.2.0)

Release notes describe bounded verified changes. They do not supersede the
[specification](../../spec.md), [status](../status.md), or
[known gaps](../known-gaps.md).
