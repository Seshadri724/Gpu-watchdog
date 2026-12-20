"""GPU telemetry collection via NVML (pynvml) with per-PID attribution, nvidia-smi fallback, and mock support."""

from __future__ import annotations

import csv
import io
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class GPUProcessInfo:
    """Active process holding GPU VRAM (for on-call PID attribution)."""

    pid: int
    name: str
    used_vram_mib: float
    kind: str = "compute"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GPUMetricsSnapshot:
    """Point-in-time telemetry snapshot for a single NVIDIA GPU."""

    gpu_index: int
    uuid: str
    name: str
    hostname: str
    fb_used_mib: float
    fb_free_mib: float
    fb_total_mib: float
    vram_used_pct: float
    gpu_util_pct: float
    mem_copy_util_pct: float
    gpu_temp_c: float
    power_usage_w: float
    power_limit_w: float
    sm_clock_mhz: float
    mem_clock_mhz: float
    timestamp: float
    processes: tuple[GPUProcessInfo, ...] = field(default_factory=tuple)

    def to_dcgm_variables(self) -> dict[str, float]:
        """Return a mapping of DCGM metric names to current float values."""
        return {
            "DCGM_FI_DEV_FB_USED": self.fb_used_mib,
            "DCGM_FI_DEV_FB_FREE": self.fb_free_mib,
            "DCGM_FI_DEV_FB_TOTAL": self.fb_total_mib,
            "DCGM_FI_DEV_GPU_TEMP": self.gpu_temp_c,
            "DCGM_FI_DEV_GPU_UTIL": self.gpu_util_pct,
            "DCGM_FI_DEV_MEM_COPY_UTIL": self.mem_copy_util_pct,
            "DCGM_FI_DEV_POWER_USAGE": self.power_usage_w,
            "DCGM_FI_DEV_SM_CLOCK": self.sm_clock_mhz,
            "DCGM_FI_DEV_MEM_CLOCK": self.mem_clock_mhz,
            "up": 1.0,
        }

    def to_labels(self) -> dict[str, str]:
        """Return DCGM-compatible Prometheus label mapping."""
        return {
            "gpu": str(self.gpu_index),
            "UUID": self.uuid,
            "device": f"nvidia{self.gpu_index}",
            "modelName": self.name,
            "Hostname": self.hostname,
        }

    def top_processes(self, limit: int = 5) -> list[dict]:
        """Return top GPU memory-consuming processes sorted descending by VRAM."""
        ordered = sorted(self.processes, key=lambda p: p.used_vram_mib, reverse=True)
        return [p.to_dict() for p in ordered[:limit]]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["processes"] = [p.to_dict() for p in self.processes]
        return data


class TelemetryProvider(Protocol):
    """Protocol for GPU telemetry backends."""

    backend_name: str

    def collect(self) -> list[GPUMetricsSnapshot]:
        """Collect current snapshots for all visible GPUs."""
        ...

    def close(self) -> None:
        """Release any underlying handles."""
        ...


def _safe_float(raw: str | float | int | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        return float(raw)
    text = raw.strip()
    if not text or text.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED"}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _normalize_nvml_mem_mib(raw_bytes: int | None) -> float:
    """Convert NVML usedGpuMemory bytes safely (handling WDDM N/A sentinel values)."""
    if raw_bytes is None or raw_bytes <= 0 or raw_bytes > 10**14:
        return 0.0
    return round(raw_bytes / (1024**2), 2)


class NVMLTelemetryProvider:
    """Collects GPU metrics and per-PID process attribution directly via NVML (pynvml)."""

    backend_name = "nvml"

    def __init__(self, hostname: str | None = None) -> None:
        import pynvml

        self._nvml = pynvml
        self._nvml.nvmlInit()
        self._hostname = hostname or socket.gethostname()
        self._count = self._nvml.nvmlDeviceGetCount()

    def _safe_call(self, fn, *args, default=0.0):
        try:
            return fn(*args)
        except self._nvml.NVMLError:
            return default

    def _process_name(self, pid: int) -> str:
        raw = self._safe_call(self._nvml.nvmlSystemGetProcessName, pid, default="")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        text = str(raw).strip()
        if not text:
            return f"pid-{pid}"
        return text.replace("\\", "/").split("/")[-1]

    def _collect_processes(self, handle) -> tuple[GPUProcessInfo, ...]:
        seen: dict[int, GPUProcessInfo] = {}
        queries = [
            ("compute", getattr(self._nvml, "nvmlDeviceGetComputeRunningProcesses", None)),
            ("graphics", getattr(self._nvml, "nvmlDeviceGetGraphicsRunningProcesses", None)),
        ]
        for kind, fn in queries:
            if fn is None:
                continue
            procs = self._safe_call(fn, handle, default=[]) or []
            for p in procs:
                pid = int(getattr(p, "pid", 0))
                if pid <= 0:
                    continue
                mem_mib = _normalize_nvml_mem_mib(getattr(p, "usedGpuMemory", None))
                existing = seen.get(pid)
                if existing is None or mem_mib > existing.used_vram_mib:
                    seen[pid] = GPUProcessInfo(
                        pid=pid,
                        name=self._process_name(pid),
                        used_vram_mib=mem_mib,
                        kind=kind if existing is None else existing.kind,
                    )
        return tuple(sorted(seen.values(), key=lambda x: x.used_vram_mib, reverse=True))

    def collect(self) -> list[GPUMetricsSnapshot]:
        now = time.time()
        snapshots: list[GPUMetricsSnapshot] = []
        for idx in range(self._count):
            handle = self._nvml.nvmlDeviceGetHandleByIndex(idx)
            raw_name = self._safe_call(self._nvml.nvmlDeviceGetName, handle, default="NVIDIA GPU")
            name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            raw_uuid = self._safe_call(self._nvml.nvmlDeviceGetUUID, handle, default=f"GPU-{idx}")
            uuid = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)

            mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
            fb_used_mib = mem.used / (1024**2)
            fb_free_mib = mem.free / (1024**2)
            fb_total_mib = mem.total / (1024**2)
            vram_used_pct = (mem.used / mem.total * 100.0) if mem.total > 0 else 0.0

            util = self._safe_call(self._nvml.nvmlDeviceGetUtilizationRates, handle, default=None)
            gpu_util_pct = float(util.gpu) if util is not None else 0.0
            mem_copy_util_pct = float(util.memory) if util is not None else 0.0

            temp_c = float(
                self._safe_call(
                    self._nvml.nvmlDeviceGetTemperature,
                    handle,
                    self._nvml.NVML_TEMPERATURE_GPU,
                    default=0.0,
                )
            )
            power_mw = self._safe_call(self._nvml.nvmlDeviceGetPowerUsage, handle, default=0.0)
            power_limit_mw = self._safe_call(
                self._nvml.nvmlDeviceGetPowerManagementLimit, handle, default=0.0
            )
            if not power_limit_mw:
                power_limit_mw = self._safe_call(
                    self._nvml.nvmlDeviceGetEnforcedPowerLimit, handle, default=0.0
                )
            sm_clock = float(
                self._safe_call(
                    self._nvml.nvmlDeviceGetClockInfo, handle, self._nvml.NVML_CLOCK_SM, default=0.0
                )
            )
            mem_clock = float(
                self._safe_call(
                    self._nvml.nvmlDeviceGetClockInfo, handle, self._nvml.NVML_CLOCK_MEM, default=0.0
                )
            )
            processes = self._collect_processes(handle)

            snapshots.append(
                GPUMetricsSnapshot(
                    gpu_index=idx,
                    uuid=uuid,
                    name=name,
                    hostname=self._hostname,
                    fb_used_mib=round(fb_used_mib, 2),
                    fb_free_mib=round(fb_free_mib, 2),
                    fb_total_mib=round(fb_total_mib, 2),
                    vram_used_pct=round(vram_used_pct, 2),
                    gpu_util_pct=round(gpu_util_pct, 2),
                    mem_copy_util_pct=round(mem_copy_util_pct, 2),
                    gpu_temp_c=round(temp_c, 2),
                    power_usage_w=round(power_mw / 1000.0, 2),
                    power_limit_w=round(power_limit_mw / 1000.0, 2),
                    sm_clock_mhz=round(sm_clock, 1),
                    mem_clock_mhz=round(mem_clock, 1),
                    timestamp=now,
                    processes=processes,
                )
            )
        return snapshots

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


class NvidiaSmiTelemetryProvider:
    """Fallback GPU telemetry collector using `nvidia-smi` CSV output."""

    backend_name = "nvidia-smi"

    _QUERY_FIELDS = (
        "index,uuid,name,memory.used,memory.free,memory.total,"
        "utilization.gpu,utilization.memory,temperature.gpu,"
        "power.draw,power.limit,clocks.sm,clocks.mem"
    )

    def __init__(self, hostname: str | None = None) -> None:
        self._hostname = hostname or socket.gethostname()
        _ = self.collect()

    @classmethod
    def parse_processes_csv(cls, csv_text: str) -> dict[str, list[GPUProcessInfo]]:
        by_uuid: dict[str, list[GPUProcessInfo]] = {}
        reader = csv.reader(io.StringIO(csv_text.strip()))
        for row in reader:
            if not row or len(row) < 4:
                continue
            uuid = row[0].strip()
            pid = int(_safe_float(row[1], 0))
            if pid <= 0:
                continue
            raw_name = row[2].strip().replace("\\", "/").split("/")[-1]
            used_mib = _safe_float(row[3], 0.0)
            by_uuid.setdefault(uuid, []).append(
                GPUProcessInfo(pid=pid, name=raw_name or f"pid-{pid}", used_vram_mib=round(used_mib, 2))
            )
        for procs in by_uuid.values():
            procs.sort(key=lambda x: x.used_vram_mib, reverse=True)
        return by_uuid

    @classmethod
    def parse_csv(
        cls,
        csv_text: str,
        hostname: str,
        timestamp: float | None = None,
        processes_by_uuid: dict[str, list[GPUProcessInfo]] | None = None,
    ) -> list[GPUMetricsSnapshot]:
        now = timestamp if timestamp is not None else time.time()
        proc_map = processes_by_uuid or {}
        snapshots: list[GPUMetricsSnapshot] = []
        reader = csv.reader(io.StringIO(csv_text.strip()))
        for row in reader:
            if not row or len(row) < 13:
                continue
            idx = int(_safe_float(row[0], 0))
            uuid = row[1].strip()
            name = row[2].strip()
            fb_used = _safe_float(row[3])
            fb_free = _safe_float(row[4])
            fb_total = _safe_float(row[5])
            vram_pct = (fb_used / fb_total * 100.0) if fb_total > 0 else 0.0
            snapshots.append(
                GPUMetricsSnapshot(
                    gpu_index=idx,
                    uuid=uuid,
                    name=name,
                    hostname=hostname,
                    fb_used_mib=round(fb_used, 2),
                    fb_free_mib=round(fb_free, 2),
                    fb_total_mib=round(fb_total, 2),
                    vram_used_pct=round(vram_pct, 2),
                    gpu_util_pct=round(_safe_float(row[6]), 2),
                    mem_copy_util_pct=round(_safe_float(row[7]), 2),
                    gpu_temp_c=round(_safe_float(row[8]), 2),
                    power_usage_w=round(_safe_float(row[9]), 2),
                    power_limit_w=round(_safe_float(row[10]), 2),
                    sm_clock_mhz=round(_safe_float(row[11]), 1),
                    mem_clock_mhz=round(_safe_float(row[12]), 1),
                    timestamp=now,
                    processes=tuple(proc_map.get(uuid, [])),
                )
            )
        return snapshots

    def collect(self) -> list[GPUMetricsSnapshot]:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={self._QUERY_FIELDS}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        proc_map: dict[str, list[GPUProcessInfo]] = {}
        try:
            apps = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if apps.returncode == 0 and apps.stdout.strip():
                proc_map = self.parse_processes_csv(apps.stdout)
        except Exception:
            proc_map = {}
        return self.parse_csv(proc.stdout, hostname=self._hostname, processes_by_uuid=proc_map)

    def close(self) -> None:
        return None


class MockTelemetryProvider:
    """Synthetic telemetry provider for testing and CPU-only demonstrations."""

    backend_name = "mock"

    def __init__(self, hostname: str | None = None, total_vram_mib: float = 8192.0) -> None:
        self._hostname = hostname or socket.gethostname()
        self._total_vram_mib = total_vram_mib
        self._scenario = "idle"
        self._start = time.monotonic()

    def set_scenario(self, scenario: str) -> None:
        self._scenario = scenario
        self._start = time.monotonic()

    def collect(self) -> list[GPUMetricsSnapshot]:
        elapsed = time.monotonic() - self._start
        if self._scenario == "compute":
            used = 1024.0
            util = 96.0
            mem_util = 48.0
            temp = min(84.0, 56.0 + elapsed * 0.8)
            power = 48.5
            sm_clock = 2490.0
            procs = (GPUProcessInfo(pid=4242, name="stress_scenarios.py", used_vram_mib=960.0),)
        elif self._scenario == "bottleneck":
            used = 1120.0
            util = 4.0
            mem_util = 2.0
            temp = 47.0
            power = 15.2
            sm_clock = 1200.0
            procs = (GPUProcessInfo(pid=5150, name="dataloader_worker.py", used_vram_mib=1024.0),)
        elif self._scenario == "leak":
            used = min(self._total_vram_mib * 0.91, 512.0 + elapsed * 180.0)
            util = 8.0
            mem_util = 12.0
            temp = 52.0
            power = 19.0
            sm_clock = 1500.0
            procs = (GPUProcessInfo(pid=6600, name="train_leak.py", used_vram_mib=round(used - 128.0, 2)),)
        else:
            used = 240.0
            util = 1.0
            mem_util = 1.0
            temp = 44.0
            power = 12.0
            sm_clock = 420.0
            procs = ()

        free = max(0.0, self._total_vram_mib - used)
        pct = (used / self._total_vram_mib) * 100.0
        return [
            GPUMetricsSnapshot(
                gpu_index=0,
                uuid="GPU-MOCK-0000-0000-0000-000000000000",
                name="NVIDIA GeForce RTX 5060 Laptop GPU (Mock)",
                hostname=self._hostname,
                fb_used_mib=round(used, 2),
                fb_free_mib=round(free, 2),
                fb_total_mib=round(self._total_vram_mib, 2),
                vram_used_pct=round(pct, 2),
                gpu_util_pct=util,
                mem_copy_util_pct=mem_util,
                gpu_temp_c=round(temp, 2),
                power_usage_w=power,
                power_limit_w=50.0,
                sm_clock_mhz=sm_clock,
                mem_clock_mhz=7001.0,
                timestamp=time.time(),
                processes=procs,
            )
        ]

    def close(self) -> None:
        return None


def create_telemetry_provider(prefer_mock: bool = False) -> TelemetryProvider:
    """Create the best available GPU telemetry provider (NVML -> nvidia-smi -> mock)."""
    if prefer_mock:
        return MockTelemetryProvider()
    try:
        provider = NVMLTelemetryProvider()
        if provider.collect():
            return provider
        provider.close()
    except Exception:
        pass
    try:
        return NvidiaSmiTelemetryProvider()
    except Exception:
        return MockTelemetryProvider()
