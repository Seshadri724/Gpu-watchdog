#!/usr/bin/env python3
"""DCGM-Compatible Prometheus Exporter for Windows & Bare-Metal Environments.

Exposes NVIDIA GPU telemetry via NVML / nvidia-smi using the exact metric names
and label schema emitted by `nvidia/dcgm-exporter`, plus FinOps cost-waste gauges.
"""

from __future__ import annotations

import argparse
import threading
import time
from http.server import HTTPServer
from typing import Optional

from prometheus_client import CollectorRegistry, Counter, Gauge, MetricsHandler, generate_latest

from watchdog.telemetry import GPUMetricsSnapshot, TelemetryProvider, create_telemetry_provider

DCGM_LABELS = ["gpu", "UUID", "device", "modelName", "Hostname"]


class DCGMCompatCollector:
    """Maintains DCGM-compatible Prometheus metrics backed by a TelemetryProvider."""

    def __init__(
        self,
        provider: TelemetryProvider,
        hourly_rate_usd: float = 1.50,
        registry: Optional[CollectorRegistry] = None,
    ) -> None:
        self.provider = provider
        self.hourly_rate_usd = hourly_rate_usd
        self.registry = registry or CollectorRegistry(auto_describe=True)
        self._last_idle_check: dict[int, float] = {}

        self.fb_used = Gauge(
            "DCGM_FI_DEV_FB_USED",
            "Framebuffer memory used (in MiB).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.fb_free = Gauge(
            "DCGM_FI_DEV_FB_FREE",
            "Framebuffer memory free (in MiB).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.fb_total = Gauge(
            "DCGM_FI_DEV_FB_TOTAL",
            "Framebuffer memory total (in MiB).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.gpu_temp = Gauge(
            "DCGM_FI_DEV_GPU_TEMP",
            "GPU temperature (in C).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.gpu_util = Gauge(
            "DCGM_FI_DEV_GPU_UTIL",
            "GPU utilization (in %).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.mem_copy_util = Gauge(
            "DCGM_FI_DEV_MEM_COPY_UTIL",
            "Memory utilization (in %).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.power_usage = Gauge(
            "DCGM_FI_DEV_POWER_USAGE",
            "Power draw (in W).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.sm_clock = Gauge(
            "DCGM_FI_DEV_SM_CLOCK",
            "SM clock frequency (in MHz).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.mem_clock = Gauge(
            "DCGM_FI_DEV_MEM_CLOCK",
            "Memory clock frequency (in MHz).",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.xid_errors = Gauge(
            "DCGM_FI_DEV_XID_ERRORS",
            "Value of the last XID error encountered.",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.pcie_replay = Gauge(
            "DCGM_FI_DEV_PCIE_REPLAY_COUNTER",
            "Total number of PCIe retries.",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.vram_used_pct = Gauge(
            "gpu_watchdog_vram_used_pct",
            "Percentage of GPU framebuffer VRAM currently allocated.",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.hourly_rate = Gauge(
            "gpu_watchdog_hourly_rate_usd",
            "Configured hourly USD rate for FinOps GPU idle-waste calculation.",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.idle_waste_usd = Counter(
            "gpu_watchdog_idle_waste_usd",
            "Cumulative estimated USD wasted while GPU holds >500 MiB VRAM at <15% SM util.",
            DCGM_LABELS,
            registry=self.registry,
        )
        self.process_vram_mib = Gauge(
            "gpu_watchdog_process_vram_mib",
            "Dedicated GPU VRAM (in MiB) allocated by an individual OS process.",
            ["gpu", "pid", "process_name", "modelName", "Hostname"],
            registry=self.registry,
        )

    def update(self) -> list[GPUMetricsSnapshot]:
        """Poll the underlying telemetry provider and update all Prometheus metrics."""
        snapshots = self.provider.collect()
        for snap in snapshots:
            labels = snap.to_labels()
            self.fb_used.labels(**labels).set(snap.fb_used_mib)
            self.fb_free.labels(**labels).set(snap.fb_free_mib)
            self.fb_total.labels(**labels).set(snap.fb_total_mib)
            self.gpu_temp.labels(**labels).set(snap.gpu_temp_c)
            self.gpu_util.labels(**labels).set(snap.gpu_util_pct)
            self.mem_copy_util.labels(**labels).set(snap.mem_copy_util_pct)
            self.power_usage.labels(**labels).set(snap.power_usage_w)
            self.sm_clock.labels(**labels).set(snap.sm_clock_mhz)
            self.mem_clock.labels(**labels).set(snap.mem_clock_mhz)
            self.xid_errors.labels(**labels).set(0)
            self.pcie_replay.labels(**labels).set(0)
            self.vram_used_pct.labels(**labels).set(snap.vram_used_pct)
            self.hourly_rate.labels(**labels).set(self.hourly_rate_usd)

            prev = self._last_idle_check.get(snap.gpu_index)
            self._last_idle_check[snap.gpu_index] = snap.timestamp
            if prev is not None and snap.gpu_util_pct < 15.0 and snap.fb_used_mib > 500.0:
                dt = max(0.0, snap.timestamp - prev)
                waste = (dt / 3600.0) * self.hourly_rate_usd
                if waste > 0:
                    self.idle_waste_usd.labels(**labels).inc(waste)

        # Refresh per-PID VRAM attribution series so exited processes disappear cleanly.
        self.process_vram_mib.clear()
        for snap in snapshots:
            for proc in snap.processes:
                self.process_vram_mib.labels(
                    gpu=str(snap.gpu_index),
                    pid=str(proc.pid),
                    process_name=proc.name,
                    modelName=snap.name,
                    Hostname=snap.hostname,
                ).set(proc.used_vram_mib)
        return snapshots

    def render_prometheus_text(self) -> bytes:
        return generate_latest(self.registry)


class ExporterHTTPServer:
    """Non-blocking HTTP server serving DCGM-compatible `/metrics`."""

    def __init__(
        self,
        collector: DCGMCompatCollector,
        host: str = "0.0.0.0",
        port: int = 9400,
    ) -> None:
        self.collector = collector
        self.host = host
        self.port = port
        handler = MetricsHandler.factory(collector.registry)
        self._httpd = HTTPServer((host, port), handler)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="DCGM-Compatible GPU Prometheus Exporter")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9400, help="Metrics HTTP port (default: 9400)")
    parser.add_argument("--interval", type=float, default=2.0, help="Poll interval seconds (default: 2.0)")
    parser.add_argument("--hourly-rate", type=float, default=1.50, help="GPU hourly cost USD (default: 1.50)")
    parser.add_argument("--mock", action="store_true", help="Use synthetic mock telemetry")
    args = parser.parse_args()

    provider = create_telemetry_provider(prefer_mock=args.mock)
    collector = DCGMCompatCollector(provider=provider, hourly_rate_usd=args.hourly_rate)
    collector.update()
    server = ExporterHTTPServer(collector=collector, host=args.host, port=args.port)
    server.start()
    print(
        f"[exporter] Serving DCGM-compatible /metrics on http://{args.host}:{args.port}/metrics "
        f"(backend={provider.backend_name})",
        flush=True,
    )
    try:
        while True:
            time.sleep(args.interval)
            collector.update()
    except KeyboardInterrupt:
        print("\n[exporter] Shutting down...", flush=True)
    finally:
        server.stop()
        provider.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
