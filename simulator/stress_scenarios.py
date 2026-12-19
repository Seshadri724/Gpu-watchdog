#!/usr/bin/env python3
"""GPU Workload Simulator for GPU-Watchdog.

Deliberately triggers production GPU failure & FinOps anomaly patterns:
  - compute:    Saturates CUDA cores with tight matrix/FMA loops (thermal & util spike).
  - bottleneck: Allocates >=1 GB VRAM and sleeps CPU between tiny ops (triggers GPUIdleCostWaste).
  - leak:       Gradually leaks VRAM allocations past 85% capacity without crashing (triggers GPUHighVRAMUsage).

Supports PyTorch CUDA as the primary backend (e.g. inside the Docker container) and
automatically falls back to the native NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`)
when running in a lightweight local `.venv` without CUDA-enabled PyTorch.
"""

from __future__ import annotations

import argparse
import ctypes
import signal
import sys
import time
from typing import Protocol

try:
    import torch
except ImportError:  # pragma: no cover - lightweight .venv without torch
    torch = None  # type: ignore[assignment]


_STOP_REQUESTED = False

_STRESS_PTX = b"""
.version 7.0
.target sm_75
.address_size 64
.visible .entry stress_fma(.param .u64 out_ptr, .param .u32 iters) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r1, [iters];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r2, %r3, 256, %r2;
    cvt.u64.u32 %rd2, %r2;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd1, %rd2;
    mov.f32 %f1, 0f3F800001;
    mov.f32 %f2, 0f3F7FFFFF;
    mov.f32 %f3, 0f3DCCCCCD;
    mov.u32 %r3, 0;
LOOP:
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra DONE;
    fma.rn.f32 %f1, %f1, %f2, %f3;
    fma.rn.f32 %f2, %f2, %f1, %f3;
    add.u32 %r3, %r3, 1;
    bra LOOP;
DONE:
    st.global.f32 [%rd3], %f1;
    ret;
}
"""


def _handle_signal(signum: int, _frame) -> None:
    global _STOP_REQUESTED
    print(f"\n[simulator] Received signal {signum}; cleaning up GPU allocations...", flush=True)
    _STOP_REQUESTED = True


class _SimulatorBackend(Protocol):
    name: str

    def device_name(self) -> str: ...
    def vram_stats_mb(self) -> tuple[float, float, float]: ...
    def run_compute(self, duration: int, matrix_size: int) -> None: ...
    def run_bottleneck(self, duration: int, alloc_gb: float, sleep_sec: float) -> None: ...
    def run_leak(self, duration: int, target_pct: float, chunk_mb: int, interval_sec: float) -> None: ...
    def cleanup(self) -> None: ...


class PyTorchCUDABackend:
    """PyTorch CUDA workload backend."""

    name = "pytorch-cuda"

    def __init__(self, device_str: str) -> None:
        self.device = torch.device(device_str)
        torch.cuda.set_device(self.device)

    def device_name(self) -> str:
        return str(torch.cuda.get_device_name(self.device))

    def vram_stats_mb(self) -> tuple[float, float, float]:
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        used_bytes = total_bytes - free_bytes
        return used_bytes / (1024**2), total_bytes / (1024**2), (used_bytes / total_bytes) * 100.0

    def run_compute(self, duration: int, matrix_size: int) -> None:
        a = torch.randn((matrix_size, matrix_size), device=self.device, dtype=torch.float16)
        b = torch.randn((matrix_size, matrix_size), device=self.device, dtype=torch.float16)
        print(
            f"[compute] Starting {matrix_size}x{matrix_size} FP16 matmul loop for {duration}s on {self.device_name()}",
            flush=True,
        )
        start = time.monotonic()
        last_log = start
        iters = 0
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            _ = torch.matmul(a, b)
            iters += 1
            if iters % 10 == 0:
                torch.cuda.synchronize(self.device)
            now = time.monotonic()
            if now - last_log >= 5.0:
                used_mb, total_mb, used_pct = self.vram_stats_mb()
                print(
                    f"[compute] t={now - start:5.1f}s | iters={iters} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                    flush=True,
                )
                last_log = now
        torch.cuda.synchronize(self.device)
        del a, b

    def run_bottleneck(self, duration: int, alloc_gb: float, sleep_sec: float) -> None:
        num_floats = int((alloc_gb * (1024**3)) // 4)
        held_tensor = torch.empty(num_floats, dtype=torch.float32, device=self.device)
        held_tensor.fill_(1.0)
        tiny_a = torch.randn((64, 64), device=self.device, dtype=torch.float32)
        tiny_b = torch.randn((64, 64), device=self.device, dtype=torch.float32)

        used_mb, total_mb, used_pct = self.vram_stats_mb()
        print(
            f"[bottleneck] Holding {alloc_gb:.2f} GiB VRAM ({used_mb:.0f}/{total_mb:.0f} MiB, {used_pct:.1f}%) "
            f"with {sleep_sec:.1f}s CPU sleep between tiny ops for {duration}s",
            flush=True,
        )
        start = time.monotonic()
        last_log = start
        step = 0
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            _ = torch.matmul(tiny_a, tiny_b)
            torch.cuda.synchronize(self.device)
            step += 1
            time.sleep(sleep_sec)
            now = time.monotonic()
            if now - last_log >= 10.0:
                used_mb, total_mb, used_pct = self.vram_stats_mb()
                print(
                    f"[bottleneck] t={now - start:5.1f}s | steps={step} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                    flush=True,
                )
                last_log = now
        del held_tensor, tiny_a, tiny_b

    def run_leak(self, duration: int, target_pct: float, chunk_mb: int, interval_sec: float) -> None:
        leaked_chunks: list[torch.Tensor] = []
        floats_per_chunk = (chunk_mb * (1024**2)) // 4
        used_mb, total_mb, used_pct = self.vram_stats_mb()
        print(
            f"[leak] Starting VRAM leak simulation for {duration}s | initial VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%) | "
            f"target={target_pct:.1f}% | chunk={chunk_mb} MiB",
            flush=True,
        )
        start = time.monotonic()
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            used_mb, total_mb, used_pct = self.vram_stats_mb()
            elapsed = time.monotonic() - start
            if used_pct < target_pct:
                if (total_mb - used_mb) > chunk_mb + 128:
                    try:
                        tensor = torch.empty(floats_per_chunk, dtype=torch.float32, device=self.device)
                        tensor.fill_(0.5)
                        leaked_chunks.append(tensor)
                    except torch.cuda.OutOfMemoryError:
                        print("[leak] Hit CUDA OOM boundary; holding current allocations.", flush=True)
                else:
                    print(f"[leak] t={elapsed:5.1f}s | Approaching physical VRAM limit ({used_pct:.1f}%); holding.", flush=True)
            used_mb, total_mb, used_pct = self.vram_stats_mb()
            print(
                f"[leak] t={elapsed:5.1f}s | chunks={len(leaked_chunks)} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                flush=True,
            )
            time.sleep(interval_sec)
        leaked_chunks.clear()

    def cleanup(self) -> None:
        torch.cuda.empty_cache()


class NativeDriverCUDABackend:
    """Zero-dependency native NVIDIA CUDA Driver API backend (`nvcuda.dll` / `libcuda.so.1`)."""

    name = "native-cuda-driver"

    def __init__(self, device_index: int = 0) -> None:
        lib_name = "nvcuda.dll" if sys.platform.startswith("win") else "libcuda.so.1"
        self.cuda = ctypes.WinDLL(lib_name) if sys.platform.startswith("win") else ctypes.CDLL(lib_name)
        self._check(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        self.dev = dev
        self.ctx = ctypes.c_void_p()
        self._check(self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")

        name_buf = ctypes.create_string_buffer(256)
        self._check(self.cuda.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        self._name = name_buf.value.decode("utf-8", errors="replace")

        self.module = ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(self.module), _STRESS_PTX), "cuModuleLoadData")
        self.kernel_fn = ctypes.c_void_p()
        self._check(
            self.cuda.cuModuleGetFunction(ctypes.byref(self.kernel_fn), self.module, b"stress_fma"),
            "cuModuleGetFunction",
        )
        self._allocations: list[int] = []

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver call {op} failed with error code {rc}")

    def device_name(self) -> str:
        return self._name

    def vram_stats_mb(self) -> tuple[float, float, float]:
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        self._check(self.cuda.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo_v2")
        used_b = total_b.value - free_b.value
        return used_b / (1024**2), total_b.value / (1024**2), (used_b / total_b.value) * 100.0

    def _alloc_mb(self, size_mb: float, fill_word: int = 0x3F000000) -> int:
        size_bytes = int(size_mb * (1024**2))
        ptr = ctypes.c_uint64()
        self._check(self.cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(size_bytes)), "cuMemAlloc_v2")
        self._check(
            self.cuda.cuMemsetD32_v2(ptr, ctypes.c_uint32(fill_word), ctypes.c_size_t(size_bytes // 4)),
            "cuMemsetD32_v2",
        )
        self._allocations.append(ptr.value)
        return ptr.value

    def _free_ptr(self, ptr_val: int) -> None:
        self.cuda.cuMemFree_v2(ctypes.c_uint64(ptr_val))
        if ptr_val in self._allocations:
            self._allocations.remove(ptr_val)

    def _launch_fma(self, ptr_val: int, grid_x: int = 2048, kernel_iters: int = 250000) -> None:
        d_out = ctypes.c_uint64(ptr_val)
        iters_c = ctypes.c_uint32(kernel_iters)
        params = (ctypes.c_void_p * 2)(
            ctypes.cast(ctypes.byref(d_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(iters_c), ctypes.c_void_p),
        )
        self._check(
            self.cuda.cuLaunchKernel(self.kernel_fn, grid_x, 1, 1, 256, 1, 1, 0, None, params, None),
            "cuLaunchKernel",
        )

    def run_compute(self, duration: int, matrix_size: int) -> None:
        buf_mb = max(4.0, (2048 * 256 * 4) / (1024**2))
        ptr = self._alloc_mb(buf_mb)
        print(
            f"[compute] Starting native CUDA PTX FMA saturation loop for {duration}s on {self._name}",
            flush=True,
        )
        start = time.monotonic()
        last_log = start
        launches = 0
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            self._launch_fma(ptr, grid_x=2048, kernel_iters=250000)
            launches += 1
            if launches % 4 == 0:
                self.cuda.cuCtxSynchronize()
            now = time.monotonic()
            if now - last_log >= 5.0:
                used_mb, total_mb, used_pct = self.vram_stats_mb()
                print(
                    f"[compute] t={now - start:5.1f}s | launches={launches} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                    flush=True,
                )
                last_log = now
        self.cuda.cuCtxSynchronize()
        self._free_ptr(ptr)

    def run_bottleneck(self, duration: int, alloc_gb: float, sleep_sec: float) -> None:
        held_ptr = self._alloc_mb(alloc_gb * 1024.0)
        tiny_ptr = self._alloc_mb(1.0)
        used_mb, total_mb, used_pct = self.vram_stats_mb()
        print(
            f"[bottleneck] Holding {alloc_gb:.2f} GiB VRAM ({used_mb:.0f}/{total_mb:.0f} MiB, {used_pct:.1f}%) "
            f"with {sleep_sec:.1f}s CPU sleep between tiny ops for {duration}s",
            flush=True,
        )
        start = time.monotonic()
        last_log = start
        step = 0
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            self._launch_fma(tiny_ptr, grid_x=1, kernel_iters=100)
            self.cuda.cuCtxSynchronize()
            step += 1
            time.sleep(sleep_sec)
            now = time.monotonic()
            if now - last_log >= 10.0:
                used_mb, total_mb, used_pct = self.vram_stats_mb()
                print(
                    f"[bottleneck] t={now - start:5.1f}s | steps={step} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                    flush=True,
                )
                last_log = now
        self._free_ptr(tiny_ptr)
        self._free_ptr(held_ptr)

    def run_leak(self, duration: int, target_pct: float, chunk_mb: int, interval_sec: float) -> None:
        leaked_ptrs: list[int] = []
        used_mb, total_mb, used_pct = self.vram_stats_mb()
        print(
            f"[leak] Starting VRAM leak simulation for {duration}s | initial VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%) | "
            f"target={target_pct:.1f}% | chunk={chunk_mb} MiB",
            flush=True,
        )
        start = time.monotonic()
        while not _STOP_REQUESTED and (time.monotonic() - start) < duration:
            used_mb, total_mb, used_pct = self.vram_stats_mb()
            elapsed = time.monotonic() - start
            if used_pct < target_pct:
                free_mb = total_mb - used_mb
                alloc_size = chunk_mb if free_mb > chunk_mb + 160 else (64 if free_mb > 192 else 0)
                if alloc_size > 0:
                    try:
                        leaked_ptrs.append(self._alloc_mb(float(alloc_size)))
                    except RuntimeError:
                        print("[leak] Hit CUDA OOM boundary; holding current allocations.", flush=True)
                else:
                    print(
                        f"[leak] t={elapsed:5.1f}s | Approaching physical VRAM limit ({used_pct:.1f}%); holding.",
                        flush=True,
                    )
            used_mb, total_mb, used_pct = self.vram_stats_mb()
            print(
                f"[leak] t={elapsed:5.1f}s | chunks={len(leaked_ptrs)} | VRAM={used_mb:.0f}/{total_mb:.0f} MiB ({used_pct:.1f}%)",
                flush=True,
            )
            time.sleep(interval_sec)
        for ptr_val in leaked_ptrs:
            self._free_ptr(ptr_val)

    def cleanup(self) -> None:
        for ptr_val in list(self._allocations):
            self.cuda.cuMemFree_v2(ctypes.c_uint64(ptr_val))
        self._allocations.clear()
        if getattr(self, "ctx", None):
            self.cuda.cuCtxDestroy_v2(self.ctx)


def _create_backend(device_str: str) -> _SimulatorBackend:
    if torch is not None and torch.cuda.is_available():
        return PyTorchCUDABackend(device_str)
    dev_idx = 0
    if ":" in device_str:
        try:
            dev_idx = int(device_str.split(":", 1)[1])
        except ValueError:
            dev_idx = 0
    return NativeDriverCUDABackend(device_index=dev_idx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU-Watchdog Workload Simulator")
    parser.add_argument(
        "--mode",
        choices=["compute", "bottleneck", "leak"],
        required=True,
        help="Stress scenario to run: compute, bottleneck, or leak",
    )
    parser.add_argument("--duration", type=int, default=180, help="Scenario duration in seconds (default: 180)")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device string (default: cuda:0)")
    parser.add_argument("--matrix-size", type=int, default=8192, help="Square matrix dimension for compute mode")
    parser.add_argument("--alloc-gb", type=float, default=1.0, help="VRAM in GiB to hold in bottleneck mode")
    parser.add_argument("--sleep-sec", type=float, default=2.0, help="CPU sleep interval in bottleneck mode")
    parser.add_argument("--target-vram-pct", type=float, default=90.0, help="Target VRAM percentage for leak mode")
    parser.add_argument("--chunk-mb", type=int, default=256, help="Allocation chunk size in MiB for leak mode")
    parser.add_argument("--leak-interval", type=float, default=4.0, help="Seconds between leak allocations")
    return parser.parse_args()


def main() -> int:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    args = parse_args()

    try:
        backend = _create_backend(args.device)
    except Exception as exc:
        print(
            f"[simulator] ERROR: No CUDA backend available ({exc}). "
            "Ensure NVIDIA drivers or PyTorch CUDA + NVIDIA Container Toolkit are installed.",
            file=sys.stderr,
        )
        return 1

    print(f"[simulator] Using backend={backend.name} on {backend.device_name()}", flush=True)
    try:
        if args.mode == "compute":
            backend.run_compute(args.duration, args.matrix_size)
        elif args.mode == "bottleneck":
            backend.run_bottleneck(args.duration, args.alloc_gb, args.sleep_sec)
        elif args.mode == "leak":
            backend.run_leak(args.duration, args.target_vram_pct, args.chunk_mb, args.leak_interval)
    finally:
        backend.cleanup()
        print("[simulator] Cleaned up CUDA allocations and exited.", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
